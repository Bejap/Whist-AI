"""Bounded PPO with interleaved CPU games and batched learner inference.

Only completed cohorts are committed; a cancelled cohort is replayed from its
saved RNG state. No optimizer update occurs while a cohort is in flight.
"""
from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager, nullcontext
import json
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch

from training.general_scenarios import make_general_scenario, numeric_team_objective, scenario_outcome, scenarios_for
from training.plot_training_timeline import Timeline, render_isolated
from training.run_guard import exclusive_training
from training.train_declarer_cardplay import resource_status, save_snapshot, update_ppo_batch
from whist_ai.model import PolicyNetwork, encode_observation, load_training_checkpoint
from whist_ai.policies import RulePolicy, TacticalPolicy
from whist_ai.simulator import GameController


class RolloutStopped(Exception):
    pass


class Timings:
    """Exclusive wall-time spans; synchronize CUDA only in profiling runs."""
    def __init__(self, device):
        self.device = device
        self.seconds = {}

    @contextmanager
    def span(self, name):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            yield
        finally:
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - start


class QueuedAction:
    def __init__(self):
        self.action = None

    def choose_card(self, observation, legal):
        if self.action not in legal:
            raise ValueError("batched policy produced an illegal card")
        action, self.action = self.action, None
        return action


def collect_cohort(network, device, indices, seed, scenarios, sampling, opponents, check, timings=None):
    """Interleave distinct controllers; only player observations enter network."""
    span = timings.span if timings else lambda name: nullcontext()
    games = []
    with span("simulation"):
        for index in indices:
            game, learner, role, deal_seed = make_general_scenario(index, seed, sampling, scenarios)
            hand = tuple(game.hands[learner])
            policies = [TacticalPolicy() if opponents == "tactical" or
                        (opponents == "mixed" and (index + 1 + seat) % 2 == 0)
                        else RulePolicy(("conservative", "balanced", "aggressive")[seat % 3])
                        for seat in range(4)]
            queued = QueuedAction()
            policies[learner] = queued
            games.append(dict(controller=GameController(game, policies), learner=learner,
                              role=role, seed=deal_seed, hand=hand, queued=queued, transitions=[]))
    while True:
        check()
        ready = []
        with span("simulation"):
            for item in games:
                ctl, learner = item["controller"], item["learner"]
                while ctl.game.phase != "complete" and ctl.game.current_player != learner:
                    ctl.step()
                if ctl.game.phase != "complete":
                    if ctl.game.phase != "play":
                        raise ValueError("batched trainer supports card play only")
                    ready.append(item)
        with span("preparation_transfer"):
            prepared = []
            for item in ready:
                ctl, learner = item["controller"], item["learner"]
                legal = tuple(s * 13 + r for s, r in ctl.game.legal_cards(learner))
                if not legal:
                    raise ValueError("empty legal card set")
                state = torch.from_numpy(encode_observation(ctl.observation(learner)))
                prepared.append((item, state, legal))
        if not prepared:
            return games
        with span("preparation_transfer"):
            states = torch.stack([state for _, state, _ in prepared]).to(device)
            # One transfer replaces one device-side indexing operation per game.
            mask_array = np.full((len(prepared), 52), -np.inf, dtype=np.float32)
            for row, (_, _, legal) in enumerate(prepared):
                mask_array[row, list(legal)] = 0
            mask = torch.from_numpy(mask_array).to(device)
        with span("model_action"):
            with torch.no_grad():
                logits, values = network(states, "play")
                dist = torch.distributions.Categorical(logits=logits + mask)
                actions = dist.sample()
                log_probs = dist.log_prob(actions)
        with span("preparation_transfer"):
            actions, log_probs, values = actions.cpu().tolist(), log_probs.cpu().tolist(), values.cpu().tolist()
        with span("simulation"):
            for (item, state, legal), action, log_prob, value in zip(prepared, actions, log_probs, values):
                if action not in legal:
                    raise ValueError("sampled illegal card")
                item["transitions"].append((state, legal, action, log_prob, value))
                item["queued"].action = divmod(action, 13)
                item["controller"].step()


@exclusive_training
def train(args):
    if not (1 <= args.cohort_size <= args.batch_episodes <= 256 and 1 <= args.minibatch_size <= 2048 and
            args.seed >= 0 and min(args.episodes, args.update_epochs, args.graph_window) > 0 and
            all(math.isfinite(value) and value > 0 for value in (args.max_seconds, args.graph_seconds)) and
            0 < args.checkpoint_seconds <= 1800 and 0 < args.memory_limit <= 80 and
            0 < args.gpu_temperature_limit <= 80 and 0 < args.gpu_memory_limit <= 90):
        raise ValueError("invalid counts, time, or resource limits")
    limits = (args.memory_limit, args.gpu_temperature_limit, args.gpu_memory_limit)
    if (reason := resource_status(*limits)[3]):
        raise RuntimeError(f"resource guard before model load: {reason}")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(1)
    config = dict(algorithm="interleaved-ppo-v1", policy_role="general_card_play", seed=args.seed,
                  device=args.device, scenario_group=args.scenario_group, sampling=args.sampling,
                  opponents=args.opponents, cohort_size=args.cohort_size, batch_episodes=args.batch_episodes,
                  minibatch_size=args.minibatch_size, update_epochs=args.update_epochs, learning_rate=0.0003)
    if args.scenario_group == "nolo":
        config["bordlaegger_reveal"] = "after_opening_lead"
    scenarios = scenarios_for(args.scenario_group)
    torch.manual_seed(args.seed)
    if args.resume:
        network, data = load_training_checkpoint(args.resume, args.device)
        if data.get("config") != config or "pending_episodes" not in data:
            raise ValueError("incompatible resume: use matching interleaved PPO configuration")
        episode = int(data["episode"])
        pending = data["pending_episodes"]
        if len(pending) >= args.batch_episodes:
            raise ValueError("invalid pending batch")
    else:
        network = PolicyNetwork().to(args.device)
        episode, pending = 0, []
    optimizer = torch.optim.Adam(network.parameters(), lr=config["learning_rate"])
    if args.resume:
        optimizer.load_state_dict(data["optimizer"])
        torch.set_rng_state(data["torch_rng"].cpu())
        if args.device.startswith("cuda"):
            torch.cuda.set_rng_state_all([x.cpu() for x in data["cuda_rng"]])
    if (reason := resource_status(*limits)[3]):
        raise RuntimeError(f"resource guard after model load: {reason}")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    (args.run_dir / "manifest.json").write_text(json.dumps({"config": config, "arguments": vars(args)}, indent=2, default=str), encoding="utf-8")
    checkpoint_dir = args.run_dir / "checkpoints"
    metrics = args.run_dir / "metrics.csv"
    graph_dir = args.run_dir / "graphs"
    graph = graph_dir / ("traening_egne_stik.png" if args.scenario_group == "numeric" else "traening_reward.png")
    timeline = Timeline(args.graph_window)
    stop = False
    def request_stop(signum, frame):
        nonlocal stop
        stop = True
    old_handler = signal.signal(signal.SIGINT, request_stop)
    started = last_save = last_graph = time.monotonic()
    last_monitor = 0.0
    status = (0, 0, 0, None)
    reason = "complete"
    safe = True
    target = episode + args.episodes
    timings = Timings(args.device) if getattr(args, "profile", False) else None
    span = timings.span if timings else lambda name: nullcontext()
    fields = ["episode", "seed", "contract", "learner_role", "reward", "success", "contract_success",
              "own_team_tricks", "seven_trick_success", "loss", "ram_percent", "gpu_c", "vram_percent", "seconds"]

    def refresh_graph():
        try:
            ram, temperature, vram, limit = resource_status(*limits)
            if limit or ram >= limits[0] - 5 or temperature >= limits[1] - 10 or vram >= limits[2] - 5:
                print("Graph deferred to preserve resource headroom.", flush=True)
                return
            with span("graph"):
                render_isolated(timeline, graph_dir)
        except Exception as exc:
            print(f"Graph deferred: {exc}; metrics remain available.", flush=True)

    def check():
        nonlocal last_monitor, status
        now = time.monotonic()
        if stop or (args.run_dir / "STOP").exists():
            raise RolloutStopped("requested")
        if now - started >= args.max_seconds:
            raise RolloutStopped("deadline")
        if now - last_monitor >= 1:
            status = resource_status(*limits)
            last_monitor = now
            if status[3]:
                raise RolloutStopped("resource_limit: " + status[3])
    try:
        with metrics.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader(); f.flush()
            while episode < target:
                # Never cross the PPO policy-update boundary or a 50k checkpoint boundary.
                count = min(args.cohort_size, target - episode, args.batch_episodes - len(pending), 50000 - episode % 50000)
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state_all() if args.device.startswith("cuda") else []
                safe = False
                try:
                    check()
                    if timings:
                        cohort = collect_cohort(network, args.device, range(episode, episode + count), args.seed,
                                                scenarios, args.sampling, args.opponents, check, timings)
                    else:
                        cohort = collect_cohort(network, args.device, range(episode, episode + count), args.seed,
                                                scenarios, args.sampling, args.opponents, check)
                    check()
                except RolloutStopped as exc:
                    torch.set_rng_state(cpu_rng)
                    if cuda_rng:
                        torch.cuda.set_rng_state_all(cuda_rng)
                    safe = True
                    reason = str(exc)
                    break
                # Treat all results and the optional update as one transaction.
                safe = False
                rows = []
                for item in cohort:
                    game = item["controller"].game
                    learner, role = item["learner"], item["role"]
                    reward = float(numeric_team_objective(game, learner, role)[0] if args.scenario_group == "numeric"
                                   else game.terminal_reward(learner))
                    pending.append(dict(transitions=item["transitions"], reward=reward))
                    success, _ = scenario_outcome(game, learner, role)
                    contract_success = None if role == "individual" else (1 - success if role == "defender" else success)
                    _, seven, own = numeric_team_objective(game, learner, role) if args.scenario_group == "numeric" else (None, "", "")
                    episode += 1
                    rows.append(dict(episode=episode, seed=item["seed"], contract=game.current_bid,
                                     learner_role=role, reward=reward, success=success, contract_success=contract_success,
                                     own_team_tricks=own,
                                     seven_trick_success=seven, loss="", ram_percent=status[0], gpu_c=status[1],
                                     vram_percent=status[2], seconds=round(time.monotonic()-started, 3)))
                if len(pending) == args.batch_episodes:
                    with span("ppo_update"):
                        rows[-1]["loss"] = update_ppo_batch(network, optimizer, pending, args.update_epochs, args.minibatch_size, args.device)
                    pending = []
                writer.writerows(rows); f.flush()
                for row in rows:
                    timeline.add(row)
                safe = True
                now = time.monotonic()
                if episode % 50000 == 0 or now - last_save >= args.checkpoint_seconds:
                    with span("checkpoint"):
                        save_snapshot(checkpoint_dir, network, optimizer, episode, config, "periodic", pending)
                    last_save = time.monotonic()
                if now - last_graph >= args.graph_seconds:
                    refresh_graph()
                    last_graph = time.monotonic()
    finally:
        signal.signal(signal.SIGINT, old_handler)
        if safe:
            with span("checkpoint"):
                save_snapshot(checkpoint_dir, network, optimizer, episode, config, "final", pending)
        else:
            print("Interrupted during commit/update: resume from an earlier checkpoint", flush=True)
        if episode > target - args.episodes and not reason.startswith("resource_limit"):
            refresh_graph()
        if timings:
            (args.run_dir / "profile.json").write_text(json.dumps({"seconds": timings.seconds, "wall_seconds": time.monotonic() - started, "episode": episode, "reason": reason}, indent=2), encoding="utf-8")
    print(f"episode={episode} pending={len(pending)} reason={reason} seconds={time.monotonic()-started:.3f} metrics={metrics} graph={graph}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--profile", action="store_true", help="measure synchronized wall-time spans (adds overhead)")
    p.add_argument("--scenario-group", choices=("numeric", "nolo"), required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--sampling", choices=("uniform", "suitable"), default="uniform")
    p.add_argument("--opponents", choices=("rule", "tactical", "mixed"), default="mixed")
    p.add_argument("--seed", type=int, default=150000)
    p.add_argument("--episodes", type=int, default=1000000)
    p.add_argument("--cohort-size", type=int, default=16)
    p.add_argument("--batch-episodes", type=int, default=32)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--update-epochs", type=int, default=2)
    p.add_argument("--max-seconds", type=float, default=18900)
    p.add_argument("--checkpoint-seconds", type=float, default=1700)
    p.add_argument("--graph-seconds", type=float, default=300)
    p.add_argument("--graph-window", type=int, default=50000, help="episodes per graph point")
    p.add_argument("--memory-limit", type=float, default=80)
    p.add_argument("--gpu-temperature-limit", type=float, default=80)
    p.add_argument("--gpu-memory-limit", type=float, default=90)
    train(p.parse_args())


if __name__ == "__main__":
    main()
