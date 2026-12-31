"""Bounded numeric declarer training with immutable, resumable checkpoints."""
from __future__ import annotations

import argparse
import csv
import copy
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
import numpy as np
import torch

from training.plot_metrics import plot_declarer_cardplay, plot_general_cardplay
from training.general_scenarios import SCENARIOS, make_general_scenario, numeric_team_objective, scenario_outcome, suitability
from training.holdout import deal_ranges
from training.scenarios import declarer_team_tricks, make_scenario
from training.train import update_cardplay_vectorized, update_policy
from whist_ai.model import (ACTION_SPACE_VERSION, OBSERVATION_SIZE,
                            OBSERVATION_VERSION, RULES_VERSION, LearnedPolicy,
                            PolicyNetwork, encode_observation, load_training_checkpoint)
from whist_ai.policies import RulePolicy, TacticalPolicy
from whist_ai.resources import _gpu_status
from whist_ai.simulator import GameController

POLICY_ROLE = "declarer_card_play"
DEFAULT_CONTRACTS = (7, 8, 9)


class DemonstrationPolicy(TacticalPolicy):
    """Record only legal information and actions from the acting player's view."""
    def __init__(self):
        super().__init__()
        self.records = []

    def choose_card(self, observation, legal_cards):
        action = super().choose_card(observation, legal_cards)
        if action not in legal_cards:
            raise RuntimeError("teacher selected an illegal card")
        legal = tuple(suit * 13 + rank for suit, rank in legal_cards)
        self.records.append((encode_observation(observation), legal, action[0] * 13 + action[1]))
        return action


class MixedCoachingPolicy:
    """Label visited states with the teacher while mixing teacher and learner actions."""
    def __init__(self, learner, teacher):
        self.learner = learner
        self.teacher = teacher

    def choose_card(self, observation, legal_cards):
        teacher_action = self.teacher.choose_card(observation, legal_cards)
        if torch.rand(()).item() < 0.5:
            return teacher_action
        return self.learner.choose_card(observation, legal_cards)


def update_from_demonstrations(network, optimizer, records, epochs, device):
    if not records:
        raise ValueError("episode contains no teacher decisions")
    states = torch.as_tensor(np.stack([r[0] for r in records]), dtype=torch.float32, device=device)
    targets = torch.tensor([r[2] for r in records], dtype=torch.long, device=device)
    mask = torch.full((len(records), 52), float('-inf'), device=device)
    for i, (_, legal, action) in enumerate(records):
        if action not in legal:
            raise ValueError("demonstration contains an illegal action")
        mask[i, list(legal)] = 0
    losses = []
    for _ in range(epochs):
        logits, _ = network(states, "play")
        loss = torch.nn.functional.cross_entropy(logits + mask, targets)
        optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return sum(losses) / len(losses)


def update_ppo_batch(network, optimizer, episodes, epochs, minibatch_size, device):
    """Clipped policy update over complete on-policy episodes with fixed advantages."""
    transitions = [(t, episode["reward"]) for episode in episodes for t in episode["transitions"]]
    if not transitions:
        raise ValueError("PPO batch contains no card decisions")
    states = torch.stack([t[0].cpu() for t, _ in transitions]).to(device)
    actions = torch.tensor([t[2] for t, _ in transitions], dtype=torch.long, device=device)
    old_log = torch.tensor([t[3] for t, _ in transitions], dtype=torch.float32, device=device)
    old_values = torch.tensor([t[4] for t, _ in transitions], dtype=torch.float32, device=device)
    targets = torch.tensor([r for _, r in transitions], dtype=torch.float32, device=device)
    mask = torch.full((len(transitions), 52), float("-inf"))
    for i, (t, _) in enumerate(transitions):
        if t[2] not in t[1]:
            raise ValueError("batch contains an illegal action")
        mask[i, list(t[1])] = 0
    mask = mask.to(device)
    advantages = targets - old_values
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
    losses = []
    for _ in range(epochs):
        for indices in torch.randperm(len(transitions), device=device).split(minibatch_size):
            logits, values = network(states[indices], "play")
            dist = torch.distributions.Categorical(logits=logits + mask[indices])
            ratio = torch.exp(dist.log_prob(actions[indices]) - old_log[indices])
            adv = advantages[indices]
            actor_loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            value_loss = 0.5 * (values - targets[indices]).square().mean()
            loss = actor_loss + value_loss - 0.01 * dist.entropy().mean()
            if not torch.isfinite(loss):
                raise ValueError("non-finite PPO loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
    return sum(losses) / len(losses)


def parse_contracts(value):
    contracts = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not contracts or len(set(contracts)) != len(contracts) or any(c not in range(7, 14) for c in contracts):
        raise ValueError("contracts must be distinct integers from 7 through 13")
    return contracts


def resource_status(memory_limit, gpu_temperature_limit, gpu_memory_limit):
    ram = psutil.virtual_memory()
    temperature, vram = _gpu_status()
    reason = None
    if ram.percent >= memory_limit:
        reason = "RAM limit"
    elif temperature >= gpu_temperature_limit:
        reason = "GPU temperature limit"
    elif vram >= gpu_memory_limit:
        reason = "GPU memory limit"
    return ram.percent, temperature, vram, reason


def save_snapshot(directory, network, optimizer, episode, config, reason, pending=None):
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = directory / f"episode_{episode:09d}_{reason}_{stamp}.pt"
    data = dict(model=network.state_dict(), optimizer=optimizer.state_dict(),
                episode=episode, policy_role=config.get("policy_role", POLICY_ROLE), config=config,
                observation_size=OBSERVATION_SIZE, observation_version=OBSERVATION_VERSION,
                action_space_version=ACTION_SPACE_VERSION, rules_version=RULES_VERSION,
                torch_version=str(torch.__version__), torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if config.get("device", "cpu").startswith("cuda") else [],
                saved_at=stamp, reason=reason)
    if pending is not None:
        data["pending_episodes"] = pending
    # Publish only a fully written file, without replacing an existing snapshot.
    # The temporary file is on the same filesystem so linking is atomic.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".snapshot-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(data, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"checkpoint={path} episode={episode} reason={reason}", flush=True)
    return path


def train(args):
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    config = {"seed": args.seed, "contracts": list(args.contracts),
              "update_epochs": args.update_epochs, "learning_rate": 0.0003,
              "device": args.device, "scenario_version": 1}
    general = getattr(args, "curriculum", "declarer") == "general"
    objective = getattr(args, "objective", "reward")
    rollout_device = getattr(args, "rollout_device", "same")
    if rollout_device != "same":
        if rollout_device != "cpu" or objective != "ppo-batch" or not args.device.startswith("cuda"):
            raise ValueError("CPU rollouts require CUDA and ppo-batch")
        config["rollout_device"] = "cpu"
    batch_episodes = getattr(args, "batch_episodes", 32)
    minibatch_size = getattr(args, "minibatch_size", 256)
    if objective == "ppo-batch":
        if not general or not 2 <= batch_episodes <= 256 or not 1 <= minibatch_size <= 2048:
            raise ValueError("ppo-batch requires general curriculum and valid batch sizes")
        config.update(batch_episodes=batch_episodes, minibatch_size=minibatch_size, ppo_batch_version=1)
    if objective in ("imitation", "coaching") and not general:
        raise ValueError("imitation and coaching require the general curriculum")
    if objective != "reward":
        config["objective"] = objective
    scenario_group = getattr(args, "scenario_group", "all")
    reward_target = getattr(args, "reward_target", "contract")
    if reward_target != "contract":
        if reward_target != "team-tricks" or not general or scenario_group != "numeric":
            raise ValueError("team-tricks reward requires the general numeric scenario group")
        config["reward_target"] = "team-tricks-v1"
    if scenario_group != "all" and not general:
        raise ValueError("scenario groups require the general curriculum")
    scenarios = tuple(item for item in SCENARIOS if scenario_group == "all" or
                      (scenario_group == "numeric" and isinstance(item[0], int)) or
                      (scenario_group == "nolo" and item[0] in ("sol", "ren sol", "bordlaegger", "paskrig")) or
                      (scenario_group == "nolo-declarer" and item[0] in ("sol", "ren sol", "bordlaegger") and item[1] == "declarer"))
    if not scenarios:
        raise ValueError("unknown scenario group")
    sampling = getattr(args, "deal_sampling", "uniform")
    if sampling != "uniform" and not general:
        raise ValueError("suitable sampling is supported only in the general curriculum")
    opponent_style = getattr(args, "opponents", "rule")
    league_paths = [Path(path).resolve() for path in getattr(args, "league_checkpoints", None) or []]
    if opponent_style == "league" and not 1 <= len(league_paths) <= 4:
        raise ValueError("league requires one to four frozen checkpoints")
    if len(set(league_paths)) != len(league_paths):
        raise ValueError("league checkpoint paths must be distinct")
    if opponent_style != "league" and league_paths:
        raise ValueError("league checkpoints require --opponents league")
    if opponent_style != "rule" and not general:
        raise ValueError("tactical opponents are supported only in the general curriculum")
    if general:
        config.update(curriculum="general", scenario_version=2, policy_role="general_card_play")
        if scenario_group != "numeric":
            config["bordlaegger_reveal"] = "after_opening_lead"
        if sampling != "uniform":
            config.update(deal_sampling=sampling, scenario_version=3)
        if scenario_group != "all":
            config.update(scenario_group=scenario_group, scenario_version=4)
    if opponent_style != "rule":
        config["opponents"] = opponent_style
    inherited = set()
    frozen_policies = []
    if league_paths:
        league_info = []
        for path in league_paths:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            frozen_network, frozen_data = load_training_checkpoint(path, device="cpu")
            if frozen_data.get("policy_role") != "general_card_play":
                raise ValueError("league checkpoints must be compatible general card-play models")
            inherited.update(deal_ranges(frozen_data))
            frozen_network.eval()
            frozen_policies.append(LearnedPolicy(frozen_network, device="cpu", deterministic=True))
            league_info.append({"path": str(path), "sha256": digest, "episode": frozen_data.get("episode")})
        config["league"] = league_info
    expected_role = config.get("policy_role", POLICY_ROLE)
    episode = 0
    initial_path = getattr(args, "init_from", None)
    if reward_target == "team-tricks" and initial_path:
        raise ValueError("team-tricks runs start from scratch or resume a matching team-tricks checkpoint")
    if args.resume and initial_path:
        raise ValueError("choose resume or initialization, not both")
    if args.resume:
        network, data = load_training_checkpoint(args.resume, device=args.device)
        stored_config = dict(data.get("config", {}))
        stored_config.pop("source_commit", None)
        stored_config.pop("initialization", None)
        inherited.update(stored_config.pop("inherited_deal_ranges", ()))
        if data.get("policy_role") != expected_role or stored_config != config:
            raise ValueError("checkpoint role or training configuration is incompatible")
        if "optimizer" not in data or "torch_rng" not in data:
            raise ValueError("checkpoint lacks optimizer or random state")
        episode = int(data["episode"])
        torch.set_rng_state(data["torch_rng"].cpu())
        if args.device.startswith("cuda"):
            torch.cuda.set_rng_state_all([state.cpu() for state in data["cuda_rng"]])
    elif initial_path:
        network, initial_data = load_training_checkpoint(initial_path, device=args.device)
        inherited.update(deal_ranges(initial_data))
        source_role = initial_data.get("policy_role")
        if source_role == POLICY_ROLE and "initialization" in initial_data:
            config["initialization"] = {"path": str(initial_path), **initial_data["initialization"]}
        elif general and source_role == "general_card_play":
            config["initialization"] = {"path": str(initial_path), "source_episode": initial_data.get("episode"),
                                        "source_role": source_role, "optimizer": "reset"}
            if "initialization" in initial_data:
                config["initialization"]["provenance"] = initial_data["initialization"]
        else:
            raise ValueError("expected a compatible migrated declarer or general card-play checkpoint")
    else:
        network = PolicyNetwork().to(args.device)
    if inherited:
        config["inherited_deal_ranges"] = sorted(inherited)
    start_episode = episode
    optimizer = torch.optim.Adam(network.parameters(), lr=config["learning_rate"])
    if args.resume:
        optimizer.load_state_dict(data["optimizer"])
    rollout_network = copy.deepcopy(network).cpu() if rollout_device == "cpu" else network
    policy = LearnedPolicy(rollout_network, device="cpu" if rollout_device == "cpu" else args.device)
    pending = []
    if objective == "ppo-batch" and args.resume:
        if "pending_episodes" not in data:
            raise ValueError("checkpoint lacks pending PPO episodes")
        pending = data["pending_episodes"]
        if len(pending) >= batch_episodes:
            raise ValueError("invalid pending PPO batch")
        for item in pending:
            item["transitions"] = [(t[0].cpu(), *t[1:]) for t in item["transitions"]]
    args.run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.run_dir / "metrics.csv"
    graph_path = args.run_dir / "progress.png"
    checkpoints = args.run_dir / "checkpoints"
    if metrics_path.exists() or graph_path.exists() or checkpoints.exists():
        raise FileExistsError("run directory already has results; use a new directory when resuming")
    manifest_path = args.run_dir / "run_manifest.json"
    with manifest_path.open("x", encoding="utf-8") as manifest:
        json.dump({"arguments": vars(args), "python": sys.version,
                   "torch": str(torch.__version__),
                   "started_utc": datetime.now(timezone.utc).isoformat()},
                  manifest, indent=2, default=str)
    stop_requested = False
    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print("Stop requested; finishing current episode and saving.", flush=True)
    signal.signal(signal.SIGINT, request_stop)
    started = time.monotonic()
    last_save = started
    last_graph = started
    last_episode = episode
    reason = "complete"
    safe_to_save = True
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
    config["source_commit"] = git.stdout.strip() if git.returncode == 0 else "unknown"
    # source_commit is provenance, not a resumption configuration parameter.
    if args.resume:
        old_source = data["config"].get("source_commit")
        config["source_commit"] = old_source
        if "initialization" in data["config"]:
            config["initialization"] = data["config"]["initialization"]
    with metrics_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("episode", "seed", "contract", "declarer", "learner_role", "hand_strength", "reward", "declarer_tricks", "team_tricks", "success", "decisions", "loss", "ram_percent", "gpu_c", "vram_percent", "seconds", "learner_seat", "scenario_index", "rules_version", "observation_version", "deal_sampling", "declarer_suitability", "behavior_policy", "game_reward", "own_team_tricks", "seven_trick_success"))
        stream.flush()
        try:
            for episode in range(last_episode + 1, last_episode + args.episodes + 1):
                now = time.monotonic()
                if stop_requested or (args.run_dir / "STOP").exists():
                    reason = "requested"; break
                if now - started >= args.max_seconds:
                    reason = "deadline"; break
                ram, temperature, vram, limit = resource_status(args.memory_limit, args.gpu_temperature_limit, args.gpu_memory_limit)
                if limit:
                    print(f"Paused: {limit}; RAM={ram:.1f}% GPU={temperature:.1f}C VRAM={vram:.1f}%", flush=True)
                    save_snapshot(checkpoints, network, optimizer, last_episode, config, "paused", pending if objective == "ppo-batch" else None)
                    last_save = time.monotonic()
                    while True:
                        now = time.monotonic()
                        if stop_requested or (args.run_dir / "STOP").exists():
                            reason = "requested"
                            break
                        if now - started >= args.max_seconds:
                            reason = "deadline"
                            break
                        if now - last_save >= args.checkpoint_seconds:
                            save_snapshot(checkpoints, network, optimizer, last_episode, config, "periodic_pause", pending if objective == "ppo-batch" else None)
                            last_save = time.monotonic()
                        time.sleep(min(getattr(args, "resource_poll_seconds", 15), max(0, args.max_seconds - (time.monotonic() - started))))
                        ram, temperature, vram, limit = resource_status(args.memory_limit, args.gpu_temperature_limit, args.gpu_memory_limit)
                        if (limit is None and ram < max(0, args.memory_limit - 5)
                                and temperature < max(0, args.gpu_temperature_limit - 10)
                                and vram < max(0, args.gpu_memory_limit - 5)):
                            print(f"Resuming: RAM={ram:.1f}% GPU={temperature:.1f}C VRAM={vram:.1f}%", flush=True)
                            break
                    if reason in ("requested", "deadline"):
                        break
                    # Check the wall clock and stop signal again before playing.
                    if stop_requested or (args.run_dir / "STOP").exists():
                        reason = "requested"; break
                    if time.monotonic() - started >= args.max_seconds:
                        reason = "deadline"; break
                safe_to_save = False
                if general:
                    game, learner, role, deal_seed = make_general_scenario(episode - 1, args.seed, sampling, scenarios)
                    declarer = game.declarer
                else:
                    game, declarer = make_scenario(episode - 1, args.seed, args.contracts)
                    learner, role, deal_seed = declarer, "declarer", args.seed + episode - 1
                hand = tuple(game.hands[learner])
                scenario_score = suitability(game.hands[declarer], game.current_bid) if general and declarer is not None else ""
                opponents = []
                for seat in range(4):
                    if opponent_style == "league":
                        selector = random.Random((args.seed << 32) + episode * 4 + seat)
                        opponent = TacticalPolicy() if selector.randrange(2) == 0 else selector.choice(frozen_policies)
                    elif opponent_style == "tactical" or (opponent_style == "mixed" and (episode + seat) % 2 == 0):
                        opponent = TacticalPolicy()
                    else:
                        opponent = RulePolicy(("conservative", "balanced", "aggressive")[seat % 3])
                    opponents.append(opponent)
                teacher = DemonstrationPolicy() if objective in ("imitation", "coaching") else None
                opponents[learner] = (MixedCoachingPolicy(policy, teacher) if objective == "coaching"
                                      else teacher if teacher is not None else policy)
                controller = GameController(game, opponents)
                game_reward = float(controller.run()[learner])
                reward = (numeric_team_objective(game, learner, role)[0]
                          if reward_target == "team-tricks" else game_reward)
                for frozen in frozen_policies:
                    frozen.clear_transitions()
                if objective == "ppo-batch":
                    records = [(t[0].cpu(), tuple(t[2]), int(t[3]), float(t[4]), float(t[5])) for t in policy.transitions]
                    if not records:
                        raise ValueError("episode contains no card decisions")
                    pending.append({"transitions": records, "reward": reward})
                    policy.clear_transitions()
                    if len(pending) == batch_episodes:
                        loss = update_ppo_batch(network, optimizer, pending, args.update_epochs, minibatch_size, args.device)
                        if rollout_device == "cpu":
                            rollout_network.load_state_dict(network.state_dict())
                        pending = []
                    else:
                        loss = ""
                else:
                    loss = (update_from_demonstrations(network, optimizer, teacher.records, args.update_epochs, args.device)
                        if teacher is not None else
                        update_cardplay_vectorized(policy, optimizer, reward, args.update_epochs)
                        if objective == "vectorized" else update_policy(policy, optimizer, reward, args.update_epochs))
                if objective == "coaching":
                    policy.clear_transitions()
                if general:
                    success, tricks = scenario_outcome(game, learner, role)
                else:
                    tricks = declarer_team_tricks(game)
                    success = int(tricks >= game.current_bid)
                _, seven_success, own_tricks = (numeric_team_objective(game, learner, role)
                                                if general and isinstance(game.current_bid, int) else (None, "", ""))
                writer.writerow((episode, deal_seed, game.current_bid, declarer, role, sum(max(0, r - 8) for _, r in hand), reward, game.tricks_won[declarer] if declarer is not None else "", tricks if tricks is not None else "", success, len(controller.decisions), loss, ram, temperature, vram, round(time.monotonic() - started, 3), learner, episode - 1, RULES_VERSION, OBSERVATION_VERSION, sampling, scenario_score, "mixed" if objective == "coaching" else "teacher" if teacher is not None else "learner", game_reward, own_tricks, seven_success))
                stream.flush()
                last_episode = episode
                safe_to_save = True
                now = time.monotonic()
                if episode % 50000 == 0 or now - last_save >= args.checkpoint_seconds:
                    save_snapshot(checkpoints, network, optimizer, episode, config, "periodic", pending if objective == "ppo-batch" else None)
                    last_save = time.monotonic()
                if episode % args.graph_every == 0 or now - last_graph >= args.graph_seconds:
                    (plot_general_cardplay(metrics_path, graph_path) if general else plot_declarer_cardplay(metrics_path, graph_path, window=100))
                    last_graph = time.monotonic()
                if episode % 100 == 0 or episode == 1:
                    print(f"episode={episode} reward={reward:+.1f} RAM={ram:.1f}% GPU={temperature:.1f}C VRAM={vram:.1f}%", flush=True)
        except BaseException:
            reason = "error"
            raise
        finally:
            if safe_to_save:
                save_snapshot(checkpoints, network, optimizer, last_episode, config, "final_" + reason, pending if objective == "ppo-batch" else None)
            else:
                print("Episode interrupted mid-update; use an earlier checkpoint.", flush=True)
            if last_episode > start_episode and limit is None:
                (plot_general_cardplay(metrics_path, graph_path) if general else plot_declarer_cardplay(metrics_path, graph_path, window=100))
    print(f"finished episode={last_episode} reason={reason} seconds={time.monotonic()-started:.1f} metrics={metrics_path} graph={graph_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init-from", type=Path, help="migrated v5 model; new optimizer and episode counter")
    parser.add_argument("--curriculum", choices=("declarer", "general"), default="declarer")
    parser.add_argument("--objective", choices=("reward", "vectorized", "ppo-batch", "imitation", "coaching"), default="reward")
    parser.add_argument("--batch-episodes", type=int, default=32)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--rollout-device", choices=("same", "cpu"), default="same")
    parser.add_argument("--scenario-group", choices=("all", "numeric", "nolo", "nolo-declarer"), default="all")
    parser.add_argument("--reward-target", choices=("contract", "team-tricks"), default="contract")
    parser.add_argument("--deal-sampling", choices=("uniform", "suitable"), default="uniform")
    parser.add_argument("--opponents", choices=("rule", "tactical", "mixed", "league"), default="rule")
    parser.add_argument("--league-checkpoints", type=Path, nargs="+", help="one to four frozen compatible general card-play snapshots")
    parser.add_argument("--episodes", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=150000)
    parser.add_argument("--contracts", type=parse_contracts, default=DEFAULT_CONTRACTS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--memory-limit", type=float, default=80)
    parser.add_argument("--gpu-temperature-limit", type=float, default=80)
    parser.add_argument("--gpu-memory-limit", type=float, default=90)
    parser.add_argument("--max-seconds", type=float, default=18900)
    parser.add_argument("--checkpoint-seconds", type=float, default=1700)
    parser.add_argument("--graph-seconds", type=float, default=300)
    parser.add_argument("--graph-every", type=int, default=1000)
    parser.add_argument("--resource-poll-seconds", type=float, default=15)
    args = parser.parse_args()
    if min(args.episodes, args.update_epochs, args.max_seconds, args.checkpoint_seconds, args.graph_seconds, args.graph_every, args.resource_poll_seconds) <= 0 or args.checkpoint_seconds > 1800:
        parser.error("durations and counts must be positive; checkpoint interval must be at most 1800 seconds")
    if not 5 < args.memory_limit <= 80 or not 10 < args.gpu_temperature_limit <= 80 or not 5 < args.gpu_memory_limit <= 90:
        parser.error("resource limits cannot exceed 80% RAM, 80 C, or 90% VRAM")
    train(args)


if __name__ == "__main__":
    main()
