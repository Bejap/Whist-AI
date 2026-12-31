"""Shared masked policy network for the phase-separated controller."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .engine import BID_ORDER, Card
from .policies import Policy

LEGACY_OBSERVATION_SIZE = 584
MAX_BID_EVENTS = 14  # At most ten distinct bids and four passes.
OBSERVATION_SIZE = LEGACY_OBSERVATION_SIZE + 52 + 3 + MAX_BID_EVENTS * 44
OBSERVATION_VERSION = 5
ACTION_SPACE_VERSION = 1
RULES_VERSION = 4  # Version 4 makes numeric 7 a no-trump contract.
PHASE_INDEX = {"bidding": 0, "choose_trump": 1, "choose_partner": 2, "play": 3}


class PolicyNetwork(nn.Module):
    def __init__(self, hidden_size: int = 256) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(OBSERVATION_SIZE, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.heads = nn.ModuleDict({
            "bidding": nn.Linear(hidden_size, 11),
            "choose_trump": nn.Linear(hidden_size, 4),
            "choose_partner": nn.Linear(hidden_size, 4),
            "play": nn.Linear(hidden_size, 52),
        })
        self.value = nn.Linear(hidden_size, 1)

    def forward(self, observation: torch.Tensor, phase: str) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.body(observation)
        return self.heads[phase](features), self.value(features).squeeze(-1)


def encode_observation(observation: dict[str, Any]) -> np.ndarray:
    vector = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
    index = 0
    for suit, rank in observation["hand"]:
        vector[index + suit * 13 + rank] = 1.0
    index += 52
    for player, (suit, rank) in observation["played_cards_by_player"]:
        vector[index + player * 52 + suit * 13 + rank] = 1.0
    index += 208
    for player, (suit, rank) in observation["current_trick_by_player"]:
        vector[index + player * 52 + suit * 13 + rank] = 1.0
    index += 208
    for player, suit in observation["void_suits"]:
        vector[index + player * 4 + suit] = 1.0
    index += 16
    vector[index + PHASE_INDEX[observation["phase"]]] = 1.0
    index += 4
    current_bid = observation["current_bid"]
    if current_bid is None:
        bid_index = 0
    elif current_bid == "paskrig":
        bid_index = 11
    else:
        bid_index = BID_ORDER.index(current_bid) + 1
    vector[index + bid_index] = 1.0
    index += 12
    if observation["trump_suit"] is not None:
        vector[index + observation["trump_suit"]] = 1.0
    index += 5
    if observation["partner_suit"] is not None:
        vector[index + observation["partner_suit"]] = 1.0
    index += 5
    vector[index + observation["player"]] = 1.0
    index += 4
    if observation["declarer"] is not None:
        vector[index + observation["declarer"]] = 1.0
    index += 5
    if observation["partner_player"] is not None:
        vector[index + observation["partner_player"] + 1] = 1.0
    index += 5
    vector[index + observation["dealer"]] = 1.0
    index += 4
    for passed_player in observation["passed_players"]:
        vector[index + passed_player] = 1.0
    index += 4
    vector[index:index + 4] = np.asarray(observation["tricks_won"], dtype=np.float32) / 13.0
    index += 4
    action_index = {"pass": 0}
    action_index.update({bid: position + 1 for position, bid in enumerate(BID_ORDER)})
    for player, action in observation["bid_history"]:
        vector[index + player * 12 + action_index[action]] = 1.0
    index = LEGACY_OBSERVATION_SIZE
    for suit, rank in observation["bordlaegger_hand"] or ():
        vector[index + suit * 13 + rank] = 1.0
    index += 52
    called_card = observation["called_card"]
    if called_card is not None:
        rank = called_card[1]
        if rank not in (11, 12):
            raise ValueError("called card must be a king or ace")
        vector[index + (1 if rank == 11 else 2)] = 1.0
    else:
        vector[index] = 1.0
    index += 3
    history = observation["bid_history"]
    if len(history) > MAX_BID_EVENTS:
        raise ValueError("bidding history exceeds supported maximum")
    for position, (player, action) in enumerate(history):
        vector[index + position * 44 + player * 11 + action_index[action]] = 1.0
    return vector


class LearnedPolicy(Policy):
    def __init__(self, network: PolicyNetwork, device: str = "cpu", deterministic: bool = False) -> None:
        self.network = network
        self.device = torch.device(device)
        self.deterministic = deterministic
        self.transitions: list[tuple[torch.Tensor, str, tuple[int, ...], torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def _choose(self, observation: dict[str, Any], phase: str, legal_indices: Sequence[int]) -> int:
        state = torch.as_tensor(encode_observation(observation), dtype=torch.float32, device=self.device)
        # Training recomputes logits and values during each update; retaining
        # rollout graphs wastes memory and does not contribute gradients.
        with torch.no_grad():
            logits, value = self.network(state, phase)
            mask = torch.full_like(logits, float("-inf"))
            mask[list(legal_indices)] = 0.0
            distribution = Categorical(logits=logits + mask)
            action = torch.argmax(distribution.logits) if self.deterministic else distribution.sample()
            log_probability = distribution.log_prob(action)
        self.transitions.append((state, phase, tuple(legal_indices), action.detach(), log_probability, value))
        return int(action.item())

    def choose_bid(self, observation, legal_bids):
        index = {"pass": 0}
        index.update({bid: position + 1 for position, bid in enumerate(BID_ORDER)})
        action = self._choose(observation, "bidding", [index[bid] for bid in legal_bids])
        return "pass" if action == 0 else BID_ORDER[action - 1]

    def choose_trump(self, observation, legal_suits):
        return self._choose(observation, "choose_trump", legal_suits)

    def choose_partner(self, observation, legal_suits):
        return self._choose(observation, "choose_partner", legal_suits)

    def choose_card(self, observation, legal_cards):
        indices = [suit * 13 + rank for suit, rank in legal_cards]
        action = self._choose(observation, "play", indices)
        return divmod(action, 13)

    def clear_transitions(self) -> None:
        self.transitions.clear()


def save_checkpoint(
    network: PolicyNetwork,
    path: str | Path,
    optimizer: torch.optim.Optimizer | None = None,
    episode: int = 0,
    policy_role: str = "shared_full_game",
    config: dict[str, Any] | None = None,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(model=network.state_dict(), observation_size=OBSERVATION_SIZE,
                   observation_version=OBSERVATION_VERSION, action_space_version=ACTION_SPACE_VERSION,
                   rules_version=RULES_VERSION, policy_role=policy_role, episode=episode,
                   config=config or {}, torch_rng=torch.get_rng_state())
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if next(network.parameters()).is_cuda:
        payload["cuda_rng"] = torch.cuda.get_rng_state_all()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_training_checkpoint(
    path: str | Path,
    device: str = "cpu",
) -> tuple[PolicyNetwork, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    expected = {
        "observation_size": OBSERVATION_SIZE,
        "observation_version": OBSERVATION_VERSION,
        "action_space_version": ACTION_SPACE_VERSION,
        "rules_version": RULES_VERSION,
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise ValueError(f"checkpoint {key} is incompatible")
    network = PolicyNetwork().to(device)
    network.load_state_dict(checkpoint["model"])
    return network, checkpoint


def load_checkpoint(path: str | Path, device: str = "cpu") -> PolicyNetwork:
    network, _ = load_training_checkpoint(path, device=device)
    return network
