"""Bounded numeric declarer training with immutable, resumable checkpoints."""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch

from training.plot_metrics import plot_declarer_cardplay, plot_general_cardplay
from training.general_scenarios import SCENARIOS, make_general_scenario, scenario_outcome, suitability
from training.scenarios import declarer_team_tricks, make_scenario
from training.train import update_policy
from whist_ai.model import (ACTION_SPACE_VERSION, OBSERVATION_SIZE,
                            OBSERVATION_VERSION, RULES_VERSION, LearnedPolicy,
                            PolicyNetwork, load_training_checkpoint)
from whist_ai.policies import RulePolicy, TacticalPolicy
from whist_ai.resources import _gpu_status
from whist_ai.simulator import GameController

POLICY_ROLE = "declarer_card_play"
DEFAULT_CONTRACTS = (7, 8, 9)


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


def save_snapshot(directory, network, optimizer, episode, config, reason):
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = directory / f"episode_{episode:09d}_{reason}_{stamp}.pt"
    data = dict(model=network.state_dict(), optimizer=optimizer.state_dict(),
                episode=episode, policy_role=config.get("policy_role", POLICY_ROLE), config=config,
                observation_size=OBSERVATION_SIZE, observation_version=OBSERVATION_VERSION,
                action_space_version=ACTION_SPACE_VERSION, rules_version=RULES_VERSION,
                torch_version=str(torch.__version__), torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                saved_at=stamp, reason=reason)
    # Each file is new: a failed write cannot damage an earlier snapshot.
    # A power loss can leave this file incomplete, so resume validates loading it.
    with path.open("xb") as stream:
        torch.save(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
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
    scenario_group = getattr(args, "scenario_group", "all")
    if scenario_group != "all" and not general:
        raise ValueError("scenario groups require the general curriculum")
    scenarios = tuple(item for item in SCENARIOS if scenario_group == "all" or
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
        if sampling != "uniform":
            config.update(deal_sampling=sampling, scenario_version=3)
        if scenario_group != "all":
            config.update(scenario_group=scenario_group, scenario_version=4)
    if opponent_style != "rule":
        config["opponents"] = opponent_style
    frozen_policies = []
    if league_paths:
        league_info = []
        for path in league_paths:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            frozen_network, frozen_data = load_training_checkpoint(path, device="cpu")
            if frozen_data.get("policy_role") != "general_card_play":
                raise ValueError("league checkpoints must be compatible general card-play models")
            frozen_network.eval()
            frozen_policies.append(LearnedPolicy(frozen_network, device="cpu", deterministic=True))
            league_info.append({"path": str(path), "sha256": digest, "episode": frozen_data.get("episode")})
        config["league"] = league_info
    expected_role = config.get("policy_role", POLICY_ROLE)
    episode = 0
    initial_path = getattr(args, "init_from", None)
    if args.resume and initial_path:
        raise ValueError("choose resume or initialization, not both")
    if args.resume:
        network, data = load_training_checkpoint(args.resume, device=args.device)
        stored_config = dict(data.get("config", {}))
        stored_config.pop("source_commit", None)
        stored_config.pop("initialization", None)
        if data.get("policy_role") != expected_role or stored_config != config:
            raise ValueError("checkpoint role or training configuration is incompatible")
        if "optimizer" not in data or "torch_rng" not in data:
            raise ValueError("checkpoint lacks optimizer or random state")
        episode = int(data["episode"])
        torch.set_rng_state(data["torch_rng"].cpu())
        if args.device.startswith("cuda"):
            torch.cuda.set_rng_state_all(data["cuda_rng"])
    elif initial_path:
        network, initial_data = load_training_checkpoint(initial_path, device=args.device)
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
    start_episode = episode
    optimizer = torch.optim.Adam(network.parameters(), lr=config["learning_rate"])
    if args.resume:
        optimizer.load_state_dict(data["optimizer"])
    policy = LearnedPolicy(network, device=args.device)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.run_dir / "metrics.csv"
    graph_path = args.run_dir / "progress.png"
    checkpoints = args.run_dir / "checkpoints"
    if metrics_path.exists():
        raise FileExistsError("run directory already has metrics; use a new directory when resuming")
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
        writer.writerow(("episode", "seed", "contract", "declarer", "learner_role", "hand_strength", "reward", "declarer_tricks", "team_tricks", "success", "decisions", "loss", "ram_percent", "gpu_c", "vram_percent", "seconds", "learner_seat", "scenario_index", "rules_version", "observation_version", "deal_sampling", "declarer_suitability"))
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
                    save_snapshot(checkpoints, network, optimizer, last_episode, config, "paused")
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
                            save_snapshot(checkpoints, network, optimizer, last_episode, config, "periodic_pause")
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
                opponents[learner] = policy
                controller = GameController(game, opponents)
                reward = float(controller.run()[learner])
                for frozen in frozen_policies:
                    frozen.clear_transitions()
                loss = update_policy(policy, optimizer, reward, args.update_epochs)
                if general:
                    success, tricks = scenario_outcome(game, learner, role)
                else:
                    tricks = declarer_team_tricks(game)
                    success = int(tricks >= game.current_bid)
                writer.writerow((episode, deal_seed, game.current_bid, declarer, role, sum(max(0, r - 8) for _, r in hand), reward, game.tricks_won[declarer] if declarer is not None else "", tricks if tricks is not None else "", success, len(controller.decisions), loss, ram, temperature, vram, round(time.monotonic() - started, 3), learner, episode - 1, RULES_VERSION, OBSERVATION_VERSION, sampling, scenario_score))
                stream.flush()
                last_episode = episode
                safe_to_save = True
                now = time.monotonic()
                if episode % 50000 == 0 or now - last_save >= args.checkpoint_seconds:
                    save_snapshot(checkpoints, network, optimizer, episode, config, "periodic")
                    last_save = time.monotonic()
                if episode % args.graph_every == 0 or now - last_graph >= args.graph_seconds:
                    (plot_general_cardplay(metrics_path, graph_path) if general else plot_declarer_cardplay(metrics_path, graph_path, window=100))
                    last_graph = time.monotonic()
                if episode % 100 == 0 or episode == 1:
                    print(f"episode={episode} reward={reward:+.1f} RAM={ram:.1f}% GPU={temperature:.1f}C VRAM={vram:.1f}%", flush=True)
        finally:
            if safe_to_save:
                save_snapshot(checkpoints, network, optimizer, last_episode, config, "final_" + reason)
            else:
                print("Episode interrupted mid-update; use an earlier checkpoint.", flush=True)
            if last_episode > start_episode:
                (plot_general_cardplay(metrics_path, graph_path) if general else plot_declarer_cardplay(metrics_path, graph_path, window=100))
    print(f"finished episode={last_episode} reason={reason} seconds={time.monotonic()-started:.1f} metrics={metrics_path} graph={graph_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init-from", type=Path, help="migrated v5 model; new optimizer and episode counter")
    parser.add_argument("--curriculum", choices=("declarer", "general"), default="declarer")
    parser.add_argument("--scenario-group", choices=("all", "nolo-declarer"), default="all")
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
