"""Bounded, paired bidding diagnosis; never resumes or changes the pilot."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
from torch.nn import functional as F

from training.bidder_candidates import ConservativeNumericTactical, PartnerAwareTactical
from training.bidder_game import BiddingAndCards, uses_model
from training.bidder_objective import bidding_utility
from whist_ai.engine import BID_ORDER, WhistGame
from whist_ai.model import LearnedPolicy, encode_observation, load_training_checkpoint
from whist_ai.policies import TacticalPolicy
from whist_ai.resources import _gpu_status
from whist_ai.simulator import GameController

INDEX = {"pass": 0, **{b: i + 1 for i, b in enumerate(BID_ORDER)}}
ACTION_NAMES = ("pass", *range(7, 14))


def resource_check():
    ram = psutil.virtual_memory().percent
    temp, vram = _gpu_status()
    if ram >= 80 or temp >= 80 or vram >= 90:
        raise RuntimeError(f"resource guard: RAM={ram:.1f}%, GPU={temp:.1f}C, VRAM={vram:.1f}%")
    return ram, temp, vram


def hcp(hand):
    return sum(max(0, rank - 8) for _, rank in hand)


def numeric_legal(game):
    return tuple(x for x in game.legal_bids() if x == "pass" or isinstance(x, int))


def teacher_data(seed, count):
    """Auction observations only; never record other hands or outcomes."""
    teacher = ConservativeNumericTactical()
    states, masks, targets = [], [], []
    for i in range(count):
        if i % 100 == 0:
            resource_check()
        game = WhistGame(seed=seed + i, dealer=(seed + i) % 4)
        controller = GameController(game, [BiddingAndCards(teacher, TacticalPolicy(), "numeric") for _ in range(4)])
        while game.phase == "bidding":
            obs = controller.observation(game.current_player)
            legal = numeric_legal(game)
            action = teacher.choose_bid(obs, legal)
            mask = np.full(11, -1e9, dtype=np.float32)
            mask[[INDEX[a] for a in legal]] = 0
            states.append(encode_observation(obs)); masks.append(mask); targets.append(INDEX[action])
            controller.step()
    return torch.tensor(np.asarray(states)), torch.tensor(np.asarray(masks)), torch.tensor(targets)


def imitate(pilot, out, seed, hands, epochs):
    torch.manual_seed(seed)
    states, masks, targets = teacher_data(seed, hands)
    network = copy.deepcopy(pilot).requires_grad_(True).train()
    optimizer = torch.optim.Adam(network.parameters(), lr=0.001)
    metrics_path = out / "imitation_metrics.csv"
    with metrics_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "hands", "observations", "loss", "accuracy", "teacher_bid_fraction"])
        writer.writeheader(); file.flush()
        for epoch in range(epochs):
            resource_check()
            order = torch.randperm(len(targets))
            loss_sum = 0.0
            correct = 0
            for indices in order.split(128):
                logits, _ = network(states[indices], "bidding")
                logits = logits + masks[indices]
                loss = F.cross_entropy(logits, targets[indices])
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), 1)
                optimizer.step()
                loss_sum += float(loss.detach()) * len(indices)
                correct += int((logits.argmax(dim=1) == targets[indices]).sum())
            writer.writerow(dict(epoch=epoch + 1, hands=hands, observations=len(targets),
                                 loss=loss_sum / len(targets), accuracy=correct / len(targets),
                                 teacher_bid_fraction=float((targets != 0).float().mean())))
            file.flush()
            plot_imitation(out)
    with (out / "candidate_imitation.pt").open("xb") as file:
        torch.save(dict(model=network.state_dict(), optimizer=optimizer.state_dict(),
                        method="teacher-imitation-prototype-not-resumable", seed=seed, hands=hands,
                        epochs=epochs, teacher="ConservativeNumericTactical", torch_rng=torch.get_rng_state()), file)
    return network.eval()


def plot_imitation(out):
    with (out / "imitation_metrics.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot([int(r["epoch"]) for r in rows], [float(r["loss"]) for r in rows], marker=".")
    axes[0].set_ylabel("Træningstab mod lærer")
    axes[1].plot([int(r["epoch"]) for r in rows], [float(r["accuracy"]) for r in rows], marker=".")
    axes[1].set_ylabel("Træningsnøjagtighed mod lærer"); axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("Epoch")
    fig.tight_layout(); (out / "graphs").mkdir(exist_ok=True)
    fig.savefig(out / "graphs" / "imitation.png", dpi=120); plt.close(fig)


class Probe:
    def __init__(self, auction, declaration, force=None):
        self.auction, self.declaration, self.force = auction, declaration, force
        self.first = None
        self.legal = None
        self.probabilities = None

    def choose_bid(self, obs, legal):
        if self.first is None:
            self.legal = tuple(legal)
            if isinstance(self.auction, LearnedPolicy):
                with torch.no_grad():
                    logits, _ = self.auction.network(torch.tensor(encode_observation(obs)), "bidding")
                    mask = torch.full_like(logits, float("-inf"))
                    mask[[INDEX[x] for x in legal]] = 0
                    probabilities = torch.softmax(logits + mask, dim=0)
                    self.probabilities = {str(a): float(probabilities[INDEX[a]]) if a in legal else 0.0 for a in ACTION_NAMES}
            choice = self.auction.choose_bid(obs, legal)
            self.first = choice
            if self.force is not None:
                if self.force not in legal:
                    raise ValueError("counterfactual action is not legal")
                return self.force
            return choice
        return self.auction.choose_bid(obs, legal)

    def choose_trump(self, obs, legal):
        return self.declaration.choose_trump(obs, legal)

    def choose_partner(self, obs, legal):
        return self.declaration.choose_partner(obs, legal)


def play(game, actor, selected, card, auction, declaration, force=None):
    """Only a probe sees the actor's public observation; hidden hands stay in engine."""
    probe = Probe(auction, declaration, force)
    policies = [BiddingAndCards(probe if s == actor else PartnerAwareTactical(),
                                card if s == actor and selected else TacticalPolicy(), "numeric") for s in range(4)]
    controller = GameController(game, policies)
    try:
        with torch.no_grad():
            controller.run()
    finally:
        card.clear_transitions()
        if isinstance(auction, LearnedPolicy):
            auction.clear_transitions()
    numeric = isinstance(game.current_bid, int)
    team = {game.declarer, game.partner_player} - {None}
    tricks = sum(game.tricks_won[s] for s in team) if numeric else None
    return dict(first=probe.first, legal=probe.legal, probabilities=probe.probabilities,
                utility=bidding_utility(game, actor, 1), contract=game.current_bid,
                actor_role=("individual" if not numeric else "declarer" if actor == game.declarer else
                            "partner" if actor == game.partner_player else "defender"),
                success=int(tricks >= game.current_bid) if numeric else None,
                solo=int(numeric and game.declarer == game.partner_player),
                model_assigned=int(selected), model_used=int(selected and policies[actor].model_card_decisions > 0),
                model_decisions=policies[actor].model_card_decisions if selected else 0,
                actor_tricks=game.tricks_won[actor])


def make_game(seed, episode):
    return WhistGame(seed=seed + episode, dealer=(seed + episode // 4) % 4)


def compare(out, seeds, episodes, pilot, imitation, card):
    fields = ["seed", "episode", "deal_seed", "actor", "dealer", "hcp", "method", "first", "legal",
              *["p_" + str(a) for a in ACTION_NAMES], "utility", "contract", "actor_role", "success",
              "solo", "model_assigned", "model_used", "model_decisions", "actor_tricks"]
    cf_fields = ["seed", "episode", "deal_seed", "actor", "hcp", "alternative", "pass_utility",
                 "bid_utility", "difference", "bid_role", "bid_success", "bid_solo", "model_assigned"]
    metrics = out / "paired_metrics.csv"
    cf_path = out / "paired_counterfactuals.csv"
    with metrics.open("x", newline="", encoding="utf-8") as f, cf_path.open("x", newline="", encoding="utf-8") as cf_file:
        writer, cf_writer = csv.DictWriter(f, fieldnames=fields), csv.DictWriter(cf_file, fieldnames=cf_fields)
        writer.writeheader(); cf_writer.writeheader(); f.flush(); cf_file.flush()
        for seed in seeds:
            for episode in range(episodes):
                if episode % 16 == 0:
                    resource_check()
                actor = (seed + episode) % 4
                selected = uses_model(seed, episode)
                base = make_game(seed, episode)
                points = hcp(base.hands[actor])
                methods = (("pilot_original_declaration", pilot, pilot),
                           ("pilot_fixed_declaration", pilot, PartnerAwareTactical()),
                           ("tactical_old", TacticalPolicy(), TacticalPolicy()),
                           ("tactical_partner", PartnerAwareTactical(), PartnerAwareTactical()),
                           ("tactical_conservative", ConservativeNumericTactical(), ConservativeNumericTactical()),
                           ("imitation", imitation, PartnerAwareTactical()))
                first_pilot = None
                for name, auction, declaration in methods:
                    result = play(make_game(seed, episode), actor, selected, card, auction, declaration)
                    if name == "pilot_fixed_declaration":
                        first_pilot = result
                    row = dict(seed=seed, episode=episode + 1, deal_seed=seed + episode, actor=actor,
                               dealer=base.dealer, hcp=points, method=name, first=result["first"],
                               legal="|".join(map(str, result["legal"])))
                    probabilities = result["probabilities"] or {}
                    row.update({"p_" + str(a): probabilities.get(str(a), "") for a in ACTION_NAMES})
                    row.update({k: result[k] for k in ("utility", "contract", "actor_role", "success", "solo",
                                                        "model_assigned", "model_used", "model_decisions", "actor_tricks")})
                    writer.writerow(row); f.flush()
                legal_bids = [a for a in first_pilot["legal"] if isinstance(a, int)]
                if first_pilot["first"] == "pass" and legal_bids:
                    action = min(legal_bids)
                    alt = play(make_game(seed, episode), actor, selected, card, pilot, PartnerAwareTactical(), force=action)
                    cf_writer.writerow(dict(seed=seed, episode=episode+1, deal_seed=seed+episode, actor=actor,
                                            hcp=points, alternative=action, pass_utility=first_pilot["utility"],
                                            bid_utility=alt["utility"], difference=alt["utility"]-first_pilot["utility"],
                                            bid_role=alt["actor_role"], bid_success=alt["success"], bid_solo=alt["solo"],
                                            model_assigned=int(selected)))
                    cf_file.flush()


def conditional(out, seed, count, draws, pilot, card):
    """Opening-only: condition on own hand, resample unseen cards uniformly.

    No hidden information is passed to the policy. Outcomes estimate each fixed
    action under these specific opponent and continuation assumptions.
    """
    fields = ["hand_id", "draw", "deal_seed", "actor", "hcp", "pilot_action", "pilot_p_pass", "alternative",
              "pass_utility", "bid_utility", "difference", "bid_role", "bid_success", "bid_solo",
              "model_assigned", "model_used_pass", "model_used_bid"]
    with (out / "conditional.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); f.flush()
        found = 0
        index = 0
        while found < count:
            if index % 64 == 0:
                resource_check()
            dealer = index % 4
            actor = (dealer + 1) % 4
            origin = WhistGame(seed=seed + index, dealer=dealer)
            index += 1
            hand = tuple(origin.hands[actor])
            if hcp(hand) < 15:
                continue
            obs = GameController(origin, [TacticalPolicy() for _ in range(4)]).observation(actor)
            teacher = ConservativeNumericTactical()
            bid = teacher.choose_bid(obs, numeric_legal(origin))
            if bid == "pass":
                continue
            unseen = [(s, r) for s in range(4) for r in range(13) if (s, r) not in hand]
            selected = uses_model(seed, found)
            for draw in range(draws):
                if draw % 8 == 0:
                    resource_check()
                pool = unseen.copy()
                random.Random(seed + found * 1000003 + draw * 99991).shuffle(pool)
                def board():
                    game = WhistGame(seed=seed + index, dealer=dealer)
                    game.hands[actor] = list(hand)
                    for j, seat in enumerate(s for s in range(4) if s != actor):
                        game.hands[seat] = sorted(pool[j*13:(j+1)*13])
                    # The policy's entire opening observation is unchanged across hidden deals.
                    visible = GameController(game, [TacticalPolicy() for _ in range(4)]).observation(actor)
                    if visible != obs:
                        raise RuntimeError("hidden-hand resampling changed visible observation")
                    return game
                passed = play(board(), actor, selected, card, pilot, PartnerAwareTactical(), force="pass")
                melded = play(board(), actor, selected, card, pilot, PartnerAwareTactical(), force=bid)
                writer.writerow(dict(hand_id=found, draw=draw, deal_seed=seed+index-1, actor=actor, hcp=hcp(hand),
                                     pilot_action=passed["first"], pilot_p_pass=passed["probabilities"]["pass"],
                                     alternative=bid, pass_utility=passed["utility"], bid_utility=melded["utility"],
                                     difference=melded["utility"]-passed["utility"], bid_role=melded["actor_role"],
                                     bid_success=melded["success"], bid_solo=melded["solo"], model_assigned=int(selected),
                                     model_used_pass=passed["model_used"], model_used_bid=melded["model_used"]))
                f.flush()
            found += 1


def plot(out):
    path = out / "paired_metrics.csv"
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    methods = list(dict.fromkeys(r["method"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    means = [np.mean([float(r["utility"]) for r in rows if r["method"] == m]) for m in methods]
    passes = [np.mean([r["first"] == "pass" for r in rows if r["method"] == m]) for m in methods]
    axes[0].bar(methods, means); axes[0].axhline(0, color="black", linewidth=.8)
    axes[0].set_ylabel("Forsøgsreward pr. spil")
    axes[1].bar(methods, passes); axes[1].set_ylim(0, 1); axes[1].set_ylabel("Andel første pas")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    (out / "graphs").mkdir(exist_ok=True)
    fig.savefig(out / "graphs" / "comparison.png", dpi=120); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--card", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=200, help="per held-out seed")
    p.add_argument("--teacher-hands", type=int, default=600)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--conditional-hands", type=int, default=40)
    p.add_argument("--draws", type=int, default=16)
    a = p.parse_args()
    if min(a.episodes, a.teacher_hands, a.epochs, a.conditional_hands, a.draws) <= 0:
        p.error("counts must be positive")
    resource_check(); torch.set_num_threads(1)
    pilot_net, pilot_data = load_training_checkpoint(a.pilot, device="cpu")
    digest = hashlib.sha256(a.card.read_bytes()).hexdigest()
    if digest != pilot_data["config"]["card_sha256"]:
        raise ValueError("wrong frozen card checkpoint")
    card_net, _ = load_training_checkpoint(a.card, device="cpu")
    card_net.requires_grad_(False); pilot_net.requires_grad_(False)
    card = LearnedPolicy(card_net.eval(), deterministic=True)
    pilot = LearnedPolicy(pilot_net.eval(), deterministic=True)
    a.out.mkdir(parents=True, exist_ok=False)
    seeds = [1950000000, 1960000000]
    (a.out / "manifest.json").write_text(json.dumps({"arguments": vars(a), "test_seeds": seeds,
        "teacher_seed": 1450000000, "conditional_seed": 1970000000,
        "pilot_sha256": hashlib.sha256(a.pilot.read_bytes()).hexdigest(), "card_sha256": digest,
        "description": "frozen pilot, observed-action teacher, corrected partner declaration, fixed 70/30"},
        default=str, indent=2), encoding="utf-8")
    try:
        candidate_net = imitate(pilot_net, a.out, 1450000000, a.teacher_hands, a.epochs)
        imitation = LearnedPolicy(candidate_net, deterministic=True)
        compare(a.out, seeds, a.episodes, pilot, imitation, card)
        conditional(a.out, 1970000000, a.conditional_hands, a.draws, pilot, card)
    finally:
        plot(a.out)
    print(f"complete: {a.out}", flush=True)


if __name__ == "__main__":
    main()
