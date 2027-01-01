"""Bounded numeric bidding PPO against a frozen opponent league."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import pickle
import platform
import random
import signal
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch

from training.bidder_candidates import ConservativeNumericTactical, PartnerAwareTactical
from training.bidder_game import BiddingAndCards, uses_model
from training.bidder_objective import bidding_utility
from training.bidder_resume import compatible_bidder_config
from training.holdout import deal_ranges
from training.plot_training_timeline import render_bidder_isolated
from training.run_guard import exclusive_training
from training.train import update_policy
from whist_ai.engine import BID_ORDER, WhistGame
from whist_ai.model import (ACTION_SPACE_VERSION, OBSERVATION_SIZE, OBSERVATION_VERSION,
                            RULES_VERSION, LearnedPolicy, PolicyNetwork, encode_observation, load_training_checkpoint)
from whist_ai.policies import TacticalPolicy
from whist_ai.resources import GPUStatusUnavailable, _gpu_status
from whist_ai.simulator import GameController

ROOT = Path(__file__).resolve().parents[1]
ROLE = "numeric_bidder_league_v2"
CARD_MODES = ("mixed", "tactical")
HISTORY_SCHEDULE = "balanced_per_seat_v1"
SOURCE_FILES = ("training/finetune_bidder.py", "training/bidder_game.py", "training/bidder_candidates.py",
                "training/bidder_objective.py", "training/train.py", "training/holdout.py", "training/general_scenarios.py",
                "whist_ai/engine.py", "whist_ai/model.py", "whist_ai/policies.py",
                "whist_ai/simulator.py", "whist_ai/rewards.py", "whist_ai/resources.py")
FIELDS = ("episode", "deal_seed", "dealer", "actor", "hcp", "first_bid", "p_pass", "contract",
          "actor_role", "declarer", "solo", "success", "standard_reward", "training_reward",
          "card_assigned", "card_actual", "model_card_decisions", "bid_policy", "trump_policy",
          "partner_policy", "bids", "auction_lineup", "declarer_tricks", "learner_wins",
          "auction", "forced_first_pass", "own_rebids", "trump", "called_card", "tricks_by_seat", "actor_success",
          "card_mode",
          "loss", "ram_percent", "gpu_c", "vram_percent", "seconds")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hash():
    h = hashlib.sha256()
    for name in SOURCE_FILES:
        # Git for Windows may check the same source out as LF or CRLF.
        content = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        h.update(name.encode("utf-8") + b"\0" + content)
    return h.hexdigest()


def set_background_priority():
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def resource_status(memory_limit, gpu_temperature_limit, gpu_memory_limit, *, gpu_status=None):
    ram = psutil.virtual_memory().percent
    temp, vram = (gpu_status or _gpu_status)()
    reason = ("RAM limit" if ram >= memory_limit else "GPU temperature limit" if temp >= gpu_temperature_limit
              else "GPU memory limit" if vram >= gpu_memory_limit else None)
    return ram, temp, vram, reason


def sampled_gpu_status():
    sampled_at = -math.inf
    sample = None

    def read():
        nonlocal sampled_at, sample
        if time.monotonic() - sampled_at >= 1:
            sample = _gpu_status()
            sampled_at = time.monotonic()
        return sample

    return read


def plotting_headroom(args):
    ram, temp, vram, limit = resource_status(args.memory_limit, args.gpu_temperature_limit, args.gpu_memory_limit)
    return (limit is None and ram < args.memory_limit - 5 and
            temp < args.gpu_temperature_limit - 10 and vram < args.gpu_memory_limit - 5)


def cooldown_ready(ram, temp, vram, args):
    limits = (args.memory_limit, args.gpu_temperature_limit, args.gpu_memory_limit)
    return all(value < limit - min(margin, limit / 2)
               for value, limit, margin in zip((ram, temp, vram), limits, (5, 10, 5), strict=True))


class TrainingProbe:
    """Record first masked probability and delegate legal decisions unchanged."""
    def __init__(self, auction):
        self.auction = auction
        self.declaration = PartnerAwareTactical()
        self.first = None
        self.p_pass = None
        self.forced_first_pass = False

    def choose_bid(self, observation, legal):
        if self.first is None and isinstance(self.auction, LearnedPolicy):
            indexes = {"pass": 0, **{b: i+1 for i, b in enumerate(BID_ORDER)}}
            with torch.no_grad():
                logits, _ = self.auction.network(torch.as_tensor(encode_observation(observation)), "bidding")
                mask = torch.full_like(logits, float("-inf")); mask[[indexes[a] for a in legal]] = 0
                self.p_pass = float(torch.softmax(logits + mask, dim=0)[0])
        bid = self.auction.choose_bid(observation, legal)
        if self.first is None:
            self.first = bid
            self.forced_first_pass = tuple(legal) == ("pass",)
        return bid

    def choose_trump(self, observation, legal):
        return self.declaration.choose_trump(observation, legal)

    def choose_partner(self, observation, legal):
        return self.declaration.choose_partner(observation, legal)


def lock_declaration_heads(network):
    for phase in ("choose_trump", "choose_partner", "play"):
        network.heads[phase].requires_grad_(False)


def bidder_source(path):
    network, data = load_training_checkpoint(path, device="cpu")
    if data["policy_role"] not in ("bidder_v4_weight_init", ROLE):
        raise ValueError(f"not a compatible bidder: {path}")
    return network, data


def frozen_card_player(path):
    network, data = load_training_checkpoint(path, device="cpu")
    if (data.get("policy_role") != "general_card_play" or
            data.get("config", {}).get("scenario_group") != "numeric" or
            data.get("migration", {}).get("source_episode", data.get("episode")) != 3046656):
        raise ValueError("the compatible 3,046,656-episode numeric card player is required")
    return LearnedPolicy(network.eval().requires_grad_(False), deterministic=True), data


def historical_index(seed, episode, versions):
    """Each learner seat meets every version once per 4 * versions games."""
    block, visit = divmod(episode // 4, versions)
    seat = (seed + episode) % 4
    order = list(range(versions))
    random.Random(f"history-v1:{seed}:{block}:{seat}").shuffle(order)
    return order[visit]


def validate_card_mode(mode, checkpoint):
    if mode not in CARD_MODES or (mode == "mixed") != (checkpoint is not None):
        raise ValueError("mixed requires --card-checkpoint; tactical must omit it")


def game_episode(bidder, card, seed, index, paskrig_scale, opponents, learner_wins=None):
    dealer = (seed + index // 4) % 4
    actor = (seed + index) % 4
    game = WhistGame(seed=seed + index, dealer=dealer)
    points = sum(max(0, r - 8) for _, r in game.hands[actor])
    if len(opponents) != 3:
        raise ValueError("exactly three auction opponents are required")
    probe = TrainingProbe(bidder)
    lineup = list(opponents)
    random.Random(seed ^ (index << 32)).shuffle(lineup)
    lineup.insert(actor, ("learner", probe))
    policies = [BiddingAndCards(auction if seat == actor else TrainingProbe(auction),
                                TacticalPolicy(), "numeric")
                for seat, (_, auction) in enumerate(lineup)]
    controller = GameController(game, policies)
    try:
        with torch.no_grad():
            while game.phase == "bidding":
                controller.step()
            won = game.declarer == actor
            # Training indexes the mix by wins, not all dealt hands.
            slot = index if learner_wins is None else learner_wins
            selected = card is not None and won and uses_model(seed, slot)
            if selected:
                policies[actor].card_policy = card
            controller.run()
    finally:
        if card is not None:
            card.clear_transitions()
        for _, opponent in opponents:
            if isinstance(opponent, LearnedPolicy):
                opponent.clear_transitions()
    numeric = isinstance(game.current_bid, int)
    team = {game.declarer, game.partner_player} - {None}
    tricks = sum(game.tricks_won[s] for s in team) if numeric else None
    standard = bidding_utility(game, actor, 1.0)
    training_reward = standard * paskrig_scale if game.current_bid == "paskrig" else standard
    used = selected and policies[actor].model_card_decisions > 0
    auction = [d for d in controller.decisions if d.phase == "bidding"]
    bids = [str(d.action) for d in auction if d.player == actor]
    actor_success = ((tricks >= game.current_bid) == (actor in team) if numeric
                     else game.tricks_won[actor] == min(game.tricks_won))
    return dict(episode=index + 1, deal_seed=seed + index, dealer=dealer, actor=actor, hcp=points,
                first_bid=probe.first, p_pass=probe.p_pass, contract=game.current_bid,
                actor_role=("individual" if not numeric else "declarer" if actor == game.declarer else
                            "partner" if actor == game.partner_player else "defender"),
                declarer=game.declarer, solo=int(numeric and game.declarer == game.partner_player),
                success=int(tricks >= game.current_bid) if numeric else "", actor_success=int(actor_success),
                auction="|".join(f"{d.player}:{d.action}" for d in auction),
                forced_first_pass=int(probe.forced_first_pass),
                own_rebids=max(0, sum(d.player == actor and isinstance(d.action, int) for d in auction) - 1),
                trump=game.trump_suit,
                called_card=game.partner_card, tricks_by_seat="|".join(map(str, game.tricks_won)),
                standard_reward=standard, training_reward=training_reward,
                card_mode="mixed" if card is not None else "tactical",
                card_assigned="numeric_model" if selected else "tactical", card_actual="numeric_model" if used else "tactical",
                model_card_decisions=policies[actor].model_card_decisions if selected else 0,
                bid_policy="learned" if isinstance(bidder, LearnedPolicy) else "tactical",
                trump_policy="partner_aware_tactical", partner_policy="partner_aware_tactical",
                bids="|".join(bids), auction_lineup="|".join(name for name, _ in lineup),
                declarer_tricks=tricks, learner_wins=None if learner_wins is None else learner_wins + int(won))


def save_checkpoint(directory, network, optimizer, episode, config, reason, league_state):
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = directory / f"episode_{episode:09d}_{reason}_{stamp}.pt"
    # Store NumPy's uint32 array as primitives for torch's restricted loader.
    algo, keys, position, has_gauss, cached = np.random.get_state()
    payload = dict(model=network.state_dict(), optimizer=optimizer.state_dict(), episode=episode,
                   config=config, policy_role=ROLE, observation_size=OBSERVATION_SIZE,
                   observation_version=OBSERVATION_VERSION, action_space_version=ACTION_SPACE_VERSION,
                   rules_version=RULES_VERSION, torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                   numpy_rng=(algo, keys.tolist(), position, has_gauss, cached), reason=reason, saved_at=stamp, league_state=league_state)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".snapshot-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(payload, stream); stream.flush(); os.fsync(stream.fileno())
        os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"checkpoint={target} episode={episode} reason={reason}", flush=True)
    return target


def plot_metrics(path, output):
    render_bidder_isolated(path, output)


def load_resume_candidate(path, config, network, optimizer, frozen_self, freeze_every):
    """Validate the entire resumable state without changing the live RNGs or models."""
    resumed, data = load_training_checkpoint(path, device="cpu")
    if data.get("policy_role") != ROLE or not compatible_bidder_config(data.get("config", {}), config):
        raise ValueError("incompatible resume configuration or source hashes")
    if any(k not in data for k in ("optimizer", "torch_rng", "python_rng", "numpy_rng", "league_state")):
        raise ValueError("incomplete resume checkpoint")
    episode = data["episode"]
    if not isinstance(episode, int) or isinstance(episode, bool) or episode < 0:
        raise ValueError("invalid checkpoint episode")
    state = data["league_state"]
    if not (0 <= state["learner_wins"] <= episode and
            state["frozen_episode"] == episode // freeze_every * freeze_every):
        raise ValueError("inconsistent league resume state")
    copy.deepcopy(network).load_state_dict(resumed.state_dict(), strict=True)
    copy.deepcopy(frozen_self.network).load_state_dict(state["frozen_model"], strict=True)
    copy.deepcopy(optimizer).load_state_dict(data["optimizer"])
    torch.Generator(device="cpu").set_state(data["torch_rng"].cpu())
    random.Random().setstate(data["python_rng"])
    np.random.RandomState().set_state(data["numpy_rng"])
    return resumed, data


def find_latest_resume(root, config, network, optimizer, frozen_self, freeze_every):
    """Select the highest actual episode, then the newest file, under root."""
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("automatic resume root must be a directory")
    selected = None
    for path in root.rglob("*.pt"):
        if path.parent.name != "checkpoints":
            continue
        try:
            resumed, data = load_resume_candidate(path, config, network, optimizer, frozen_self, freeze_every)
            key = (data["episode"], path.stat().st_mtime_ns, str(path))
            if selected is None or key > selected[0]:
                selected = (key, path, resumed, data)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, EOFError, IndexError, pickle.UnpicklingError) as exc:
            print(f"Skipping checkpoint {path}: {exc}", flush=True)
    if selected is None:
        raise ValueError(f"no compatible complete bidder checkpoint found under {root}")
    _, path, resumed, data = selected
    print(f"Automatic resume: episode={data['episode']} checkpoint={path}", flush=True)
    return path, resumed, data


@exclusive_training
def train(args):
    positive = (args.lr, args.max_seconds, args.graph_seconds)
    target_episode = getattr(args, "target_episode", None)
    if (args.seed < 0 or args.episodes <= 0 or (target_episode is not None and target_episode <= 0) or args.update_epochs <= 0 or
            any(not math.isfinite(value) or value <= 0 for value in positive) or
            not 0 < args.checkpoint_seconds <= 1700 or
            args.freeze_every <= 0 or not args.opponent or len(args.opponent) > 4 or
            args.paskrig_scale not in (0.5, 1.0, 2.0) or not 0 < args.memory_limit <= 80 or
            not 0 < args.gpu_temperature_limit <= 80 or not 0 < args.gpu_memory_limit <= 90):
        raise ValueError("invalid training configuration")
    validate_card_mode(args.card_mode, args.card_checkpoint)
    set_background_priority(); torch.set_num_threads(1)
    ram, temp, vram, limit = resource_status(args.memory_limit, args.gpu_temperature_limit, args.gpu_memory_limit)
    if limit:
        raise RuntimeError(f"resource guard before startup: {limit} RAM={ram} GPU={temp} VRAM={vram}")
    source = Path(args.init_from).resolve(strict=True)
    card = card_source = None
    inherited = set()
    if args.card_checkpoint is not None:
        card_path = Path(args.card_checkpoint).resolve(strict=True)
        card, card_data = frozen_card_player(card_path)
        inherited.update(deal_ranges(card_data))
        card_source = dict(path=str(card_path), sha256=sha(card_path), migration=card_data.get("migration"))
    historical = []
    opponent_sources = {}
    for path in args.opponent:
        path = Path(path).resolve(strict=True)
        digest = sha(path)
        name = f"history:{digest}"
        if name in opponent_sources:
            raise ValueError("duplicate historical opponent")
        previous, data = bidder_source(path)
        inherited.update(deal_ranges(data))
        historical.append((name, LearnedPolicy(previous.eval().requires_grad_(False), deterministic=True)))
        opponent_sources[name] = dict(path=str(path), sha256=digest, migration=data.get("migration"),
                                      episode=data["episode"])
    config = dict(policy_role=ROLE, seed=args.seed, device="cpu", update_epochs=args.update_epochs,
                  learning_rate=args.lr, paskrig_scale=args.paskrig_scale, reward="pairwise_illustrative_v1",
                  solo_multiplier=1.0, coverage="numeric", card_mode=args.card_mode,
                  mixture="learner_wins_70_30_blocks_v2" if card is not None else "all_tactical",
                  opponent_sources=opponent_sources, opponent_order=list(opponent_sources),
                  league="shuffled tactical + balanced historical + latest self",
                  historical_schedule=HISTORY_SCHEDULE,
                  freeze_every=args.freeze_every, declarer="PartnerAwareTactical", optimizer="Adam",
                  update="episode_ppo_fixed_rollout_advantage",
                  python_version=platform.python_version(), torch_version=str(torch.__version__), numpy_version=np.__version__,
                  init_source=str(source), init_sha256=sha(source),
                  card_checkpoint=card_source["path"] if card_source else None,
                  card_sha256=card_source["sha256"] if card_source else None,
                  card_migration=card_source["migration"] if card_source else None,
                  code_sha256=code_hash(), trainable="body,bidding,value")
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed % (2**32))
    network, init_data = bidder_source(source)
    config["init_migration"] = init_data.get("migration")
    inherited.update(deal_ranges(init_data))
    config["inherited_deal_ranges"] = sorted(inherited)
    lock_declaration_heads(network)
    frozen_self = LearnedPolicy(copy.deepcopy(network).eval().requires_grad_(False), deterministic=True)
    optimizer = torch.optim.Adam([p for p in network.parameters() if p.requires_grad], lr=args.lr)
    episode = learner_wins = frozen_episode = 0
    auto_root = getattr(args, "resume_latest", None)
    if args.resume and auto_root:
        raise ValueError("choose either --resume or --resume-latest")
    if args.resume or auto_root:
        if auto_root:
            args.resume, resumed, data = find_latest_resume(auto_root, config, network, optimizer, frozen_self, args.freeze_every)
        else:
            resumed, data = load_resume_candidate(args.resume, config, network, optimizer, frozen_self, args.freeze_every)
        if data["config"]["code_sha256"] != config["code_sha256"]:
            print("Resuming across a reviewed compatible code update.", flush=True)
        network.load_state_dict(resumed.state_dict()); optimizer.load_state_dict(data["optimizer"])
        episode = int(data["episode"])
        state = data["league_state"]
        learner_wins = state["learner_wins"]
        frozen_episode = state["frozen_episode"]
        if not (0 <= learner_wins <= episode and frozen_episode == episode // args.freeze_every * args.freeze_every):
            raise ValueError("inconsistent league resume state")
        frozen_self.network.load_state_dict(state["frozen_model"], strict=True)
        torch.set_rng_state(data["torch_rng"].cpu()); random.setstate(data["python_rng"]); np.random.set_state(data["numpy_rng"])
    if target_episode is not None and episode >= target_episode:
        print(f"Target already reached: episode={episode} target={target_episode}; no training started.", flush=True)
        return
    ram, temp, vram, limit = resource_status(args.memory_limit, args.gpu_temperature_limit, args.gpu_memory_limit)
    if limit:
        raise RuntimeError(f"resource guard after model load: {limit} RAM={ram} GPU={temp} VRAM={vram}")
    bidder = LearnedPolicy(network, deterministic=False)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    (args.run_dir / "manifest.json").write_text(json.dumps({"config": config, "arguments": vars(args),
        "torch_version": str(torch.__version__), "started_utc": datetime.now(timezone.utc).isoformat()},
        indent=2, default=str), encoding="utf-8")
    metrics = args.run_dir / "metrics.csv"
    graph = args.run_dir / "graphs" / "bidding.png"
    checkpoints = args.run_dir / "checkpoints"
    start_episode = episode
    start = last_save = last_graph = time.monotonic()
    stopped = False
    safe = True
    reason = "complete"
    tactical = ("tactical:conservative", ConservativeNumericTactical())

    def snapshot(reason):
        state = dict(learner_wins=learner_wins, frozen_episode=frozen_episode,
                     frozen_model=frozen_self.network.state_dict())
        save_checkpoint(checkpoints, network, optimizer, episode, config, reason, state)

    def request_stop(signum, frame):
        nonlocal stopped
        stopped = True
        print("Stop requested; finishing current episode.", flush=True)

    def refresh_graph():
        try:
            if plotting_headroom(args):
                plot_metrics(metrics, graph)
            else:
                print("Graph deferred to preserve resource headroom; metrics remain available.", flush=True)
        except Exception as exc:
            print(f"Graph deferred: {exc}; metrics remain available.", flush=True)

    old_handler = signal.signal(signal.SIGINT, request_stop)
    gpu_status = sampled_gpu_status()
    cooling = False
    try:
        with metrics.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS); writer.writeheader(); file.flush()
            snapshot("start")
            while episode < (target_episode if target_episode is not None else start_episode + args.episodes):
                now = time.monotonic()
                if stopped or (args.run_dir / "STOP").exists():
                    reason = "requested"; break
                if now - start >= args.max_seconds:
                    reason = "deadline"; break
                try:
                    ram, temp, vram, limit = resource_status(args.memory_limit, args.gpu_temperature_limit,
                                                             args.gpu_memory_limit, gpu_status=gpu_status)
                except GPUStatusUnavailable as exc:
                    ram = temp = vram = None
                    limit = str(exc)
                if limit or (cooling and not cooldown_ready(ram, temp, vram, args)):
                    if not cooling:
                        print(f"Cooldown: {limit} (RAM={ram}, GPU={temp}, VRAM={vram}). Waiting for headroom.", flush=True)
                        snapshot("cooldown")
                        last_save = time.monotonic()
                        cooling = True
                    elif now - last_save >= args.checkpoint_seconds:
                        snapshot("periodic")
                        last_save = time.monotonic()
                    time.sleep(max(0, min(2, args.max_seconds - (time.monotonic() - start))))
                    continue
                if cooling:
                    print(f"Cooldown complete: RAM={ram}, GPU={temp}, VRAM={vram}. Resuming.", flush=True)
                    cooling = False
                safe = False
                opponents = (tactical, historical[historical_index(args.seed, episode, len(historical))],
                             (f"self:{frozen_episode}", frozen_self))
                row = game_episode(bidder, card, args.seed, episode, args.paskrig_scale, opponents, learner_wins)
                loss = update_policy(bidder, optimizer, row["training_reward"], args.update_epochs,
                                     fixed_advantage=True)
                episode += 1
                learner_wins = row["learner_wins"]
                if episode % args.freeze_every == 0:
                    frozen_self.network.load_state_dict(network.state_dict())
                    frozen_episode = episode
                row.update(loss=loss, ram_percent=ram, gpu_c=temp, vram_percent=vram, seconds=round(time.monotonic()-start, 3))
                writer.writerow(row); file.flush(); safe = True
                now = time.monotonic()
                if episode % 50000 == 0 or now - last_save >= args.checkpoint_seconds:
                    snapshot("periodic")
                    last_save = time.monotonic()
                elif episode == frozen_episode:
                    snapshot("league")
                    last_save = time.monotonic()
                if now - last_graph >= args.graph_seconds:
                    refresh_graph()
                    last_graph = time.monotonic()
                if episode == 1 or episode % 100 == 0:
                    print(f"episode={episode} P(pass)={row['p_pass']:.3f} reward={row['standard_reward']:+.1f}", flush=True)
    except BaseException:
        reason = "error"; raise
    finally:
        signal.signal(signal.SIGINT, old_handler)
        if safe:
            snapshot("final_" + reason)
        else:
            print("Interrupted during game/update; resume from an earlier checkpoint.", flush=True)
        if episode > start_episode:
            refresh_graph()
    print(f"finished episode={episode} reason={reason} metrics={metrics} graph={graph}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-from", type=Path, required=True)
    p.add_argument("--card-mode", choices=CARD_MODES, default="mixed")
    p.add_argument("--card-checkpoint", type=Path, help="frozen numeric checkpoint, required in mixed mode")
    p.add_argument("--opponent", type=Path, action="append", required=True,
                   help="fixed historical bidder; repeat for up to four versions")
    p.add_argument("--freeze-every", type=int, default=5000)
    p.add_argument("--run-dir", type=Path, required=True)
    resume = p.add_mutually_exclusive_group()
    resume.add_argument("--resume", type=Path)
    resume.add_argument("--resume-latest", type=Path, metavar="ROOT",
                        help="search ROOT recursively for the compatible bidder checkpoint with most episodes")
    p.add_argument("--seed", type=int, required=True)
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--episodes", type=int, default=100000000, help="additional episodes after resume")
    budget.add_argument("--target-episode", type=int, help="stop at this total episode number")
    p.add_argument("--update-epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.00001)
    p.add_argument("--paskrig-scale", type=float, choices=(0.5, 1.0, 2.0), default=1.0)
    p.add_argument("--max-seconds", type=float, default=18900)
    p.add_argument("--checkpoint-seconds", type=float, default=1600)
    p.add_argument("--graph-seconds", type=float, default=300)
    p.add_argument("--memory-limit", type=float, default=80)
    p.add_argument("--gpu-temperature-limit", type=float, default=80)
    p.add_argument("--gpu-memory-limit", type=float, default=90)
    try:
        train(p.parse_args())
    except GPUStatusUnavailable as exc:
        p.exit(1, f"Could not start training safely: {exc}\n")


if __name__ == "__main__":
    main()
