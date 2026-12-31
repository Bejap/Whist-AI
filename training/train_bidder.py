"""Bounded experimental bidder training using frozen numeric card play."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import torch

from training.bidder_game import play_bidder_game
from training.plot_bidder import plot_bidder
from training.train import update_policy
from training.train_declarer_cardplay import resource_status, save_snapshot
from whist_ai.model import LearnedPolicy, PolicyNetwork, load_training_checkpoint


def train(args):
    if (args.episodes <= 0 or args.update_epochs <= 0 or args.seed < 0 or
            not 0 < args.checkpoint_seconds <= 1800 or args.max_seconds <= 0 or
            args.graph_seconds <= 0 or args.resource_poll_seconds <= 0 or
            not 1 <= args.solo_multiplier <= 10 or not 5 < args.memory_limit <= 80 or
            not 10 < args.gpu_temperature_limit <= 80 or not 5 < args.gpu_memory_limit <= 90):
        raise ValueError("invalid training configuration or resource limits")
    torch.set_num_threads(1)
    source = Path(args.card_checkpoint).resolve(strict=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    card_network, card_data = load_training_checkpoint(source, device="cpu")
    if card_data.get("policy_role") != "general_card_play" or card_data.get("config", {}).get("scenario_group") != "numeric":
        raise ValueError("a compatible numeric card-play checkpoint is required")
    card_network.requires_grad_(False)
    card = LearnedPolicy(card_network.eval(), device="cpu", deterministic=True)
    root = Path(__file__).resolve().parents[1]
    files = ("training/bidder_game.py", "training/bidder_objective.py", "training/train_bidder.py",
             "training/train.py", "whist_ai/engine.py", "whist_ai/model.py", "whist_ai/policies.py",
             "whist_ai/simulator.py", "whist_ai/rewards.py")
    code_hash = hashlib.sha256()
    for name in files:
        code_hash.update(name.encode("utf-8") + b"\0" + (root / name).read_bytes())
    config = dict(policy_role="bidder_numeric_experiment", bidder_version=1,
                  reward_version="pairwise_illustrative_v1", solo_multiplier=args.solo_multiplier,
                  coverage="numeric", mixture="bidder_seat_70_30_blocks_v1",
                  seed=args.seed, device="cpu", update_epochs=args.update_epochs,
                  learning_rate=0.0003, card_checkpoint=str(source), card_sha256=digest,
                  code_sha256=code_hash.hexdigest())
    torch.manual_seed(args.seed)
    if args.resume:
        network, previous = load_training_checkpoint(args.resume, device="cpu")
        if previous.get("config") != config or previous.get("policy_role") != config["policy_role"]:
            raise ValueError("incompatible bidding checkpoint configuration")
        if "optimizer" not in previous or "torch_rng" not in previous:
            raise ValueError("incomplete bidding checkpoint")
        episode = int(previous["episode"])
        torch.set_rng_state(previous["torch_rng"].cpu())
    else:
        network, episode = PolicyNetwork(), 0
    optimizer = torch.optim.Adam(network.parameters(), lr=config["learning_rate"])
    if args.resume:
        optimizer.load_state_dict(previous["optimizer"])
    bidder = LearnedPolicy(network, device="cpu")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False).stdout.strip()
    (args.run_dir / "manifest.json").write_text(json.dumps({"config": config, "git_revision": revision, "arguments": vars(args),
        "started_utc": datetime.now(timezone.utc).isoformat()}, default=str, indent=2), encoding="utf-8")
    metrics = args.run_dir / "metrics.csv"
    graph = args.run_dir / "graphs" / "bidding.png"
    checkpoint_dir = args.run_dir / "checkpoints"
    fields = ["episode", "deal_seed", "dealer", "actor", "hand_hcp", "hand_aces", "hand_longest",
              "bids", "first_bid", "contract", "declarer", "actor_role", "trump", "called_card", "solo",
              "declarer_team_tricks", "contract_success", "paskrig_actor_success", "raw_reward", "utility",
              "card_model_seats", "model_numeric_play_used", "model_card_decisions", "loss", "ram_percent", "gpu_c", "vram_percent", "seconds"]
    start_episode = episode
    start = last_save = last_graph = time.monotonic()
    stopped = False
    reason = "complete"
    safe = True

    def request_stop(signum, frame):
        nonlocal stopped
        stopped = True
        print("Stop requested; saving after the current game.", flush=True)

    old_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        with metrics.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader(); file.flush()
            while episode < start_episode + args.episodes:
                now = time.monotonic()
                if stopped or (args.run_dir / "STOP").exists():
                    reason = "requested"; break
                if now - start >= args.max_seconds:
                    reason = "deadline"; break
                ram, temperature, vram, limit = resource_status(args.memory_limit, args.gpu_temperature_limit, args.gpu_memory_limit)
                if limit:
                    print(f"Paused: {limit}; RAM={ram:.1f}% GPU={temperature:.1f}C VRAM={vram:.1f}%", flush=True)
                    save_snapshot(checkpoint_dir, network, optimizer, episode, config, "paused")
                    last_save = time.monotonic()
                    while True:
                        now = time.monotonic()
                        if stopped or (args.run_dir / "STOP").exists():
                            reason = "requested"; break
                        if now - start >= args.max_seconds:
                            reason = "deadline"; break
                        if now - last_save >= args.checkpoint_seconds:
                            save_snapshot(checkpoint_dir, network, optimizer, episode, config, "periodic_pause")
                            last_save = time.monotonic()
                        time.sleep(min(args.resource_poll_seconds, max(0, args.max_seconds - (now - start))))
                        ram, temperature, vram, limit = resource_status(args.memory_limit, args.gpu_temperature_limit, args.gpu_memory_limit)
                        if (limit is None and ram < args.memory_limit - 5 and
                                temperature < args.gpu_temperature_limit - 10 and vram < args.gpu_memory_limit - 5):
                            break
                    if reason in ("requested", "deadline"):
                        break
                    continue
                safe = False
                row = play_bidder_game(bidder, card, args.seed, episode, "numeric", args.solo_multiplier)
                loss = update_policy(bidder, optimizer, row["utility"], args.update_epochs)
                episode += 1
                row.update(loss=loss, ram_percent=ram, gpu_c=temperature, vram_percent=vram,
                           seconds=round(time.monotonic() - start, 3))
                writer.writerow(row); file.flush()
                safe = True
                now = time.monotonic()
                if episode % 50000 == 0 or now - last_save >= args.checkpoint_seconds:
                    save_snapshot(checkpoint_dir, network, optimizer, episode, config, "periodic")
                    last_save = time.monotonic()
                if now - last_graph >= args.graph_seconds:
                    plot_bidder(metrics, graph); last_graph = time.monotonic()
                if episode == 1 or episode % 100 == 0:
                    print(f"episode={episode} bid={row['first_bid']} utility={row['utility']:+.1f} RAM={ram:.1f}% GPU={temperature:.1f}C", flush=True)
    except BaseException:
        reason = "error"
        raise
    finally:
        signal.signal(signal.SIGINT, old_handler)
        if safe:
            save_snapshot(checkpoint_dir, network, optimizer, episode, config, "final_" + reason)
        else:
            print("Interrupted during a game or update; use an earlier checkpoint.", flush=True)
        if episode > start_episode:
            plot_bidder(metrics, graph)
    print(f"finished episode={episode} reason={reason} seconds={time.monotonic()-start:.1f} metrics={metrics} graph={graph}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--card-checkpoint", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--episodes", type=int, default=1000000)
    p.add_argument("--update-epochs", type=int, default=2)
    p.add_argument("--solo-multiplier", type=float, default=1.0, help="optional extra solo stake after pairwise transfers")
    p.add_argument("--max-seconds", type=float, default=9000)
    p.add_argument("--checkpoint-seconds", type=float, default=1700)
    p.add_argument("--graph-seconds", type=float, default=300)
    p.add_argument("--resource-poll-seconds", type=float, default=15)
    p.add_argument("--memory-limit", type=float, default=80)
    p.add_argument("--gpu-temperature-limit", type=float, default=80)
    p.add_argument("--gpu-memory-limit", type=float, default=90)
    a = p.parse_args()
    if (min(a.episodes, a.update_epochs, a.max_seconds, a.checkpoint_seconds, a.graph_seconds, a.resource_poll_seconds) <= 0
        or a.checkpoint_seconds > 1800 or not 1 <= a.solo_multiplier <= 10
        or not 5 < a.memory_limit <= 80 or not 10 < a.gpu_temperature_limit <= 80 or not 5 < a.gpu_memory_limit <= 90):
        p.error("invalid duration, count, multiplier, or resource limit")
    train(a)


if __name__ == "__main__":
    main()
