"""Copy a trusted v4 card-play model into the v5 architecture, without optimizer state."""
import argparse
from pathlib import Path

import torch
from training.holdout import deal_ranges

from whist_ai.model import (ACTION_SPACE_VERSION, LEGACY_OBSERVATION_SIZE,
                            OBSERVATION_SIZE, OBSERVATION_VERSION, RULES_VERSION,
                            PolicyNetwork)


def migrate(source: Path, destination: Path):
    data = torch.load(source, map_location="cpu", weights_only=True)
    for key, value in {"observation_size": LEGACY_OBSERVATION_SIZE,
                       "observation_version": 4, "action_space_version": ACTION_SPACE_VERSION,
                       "rules_version": 1, "policy_role": "declarer_card_play"}.items():
        if data.get(key) != value:
            raise ValueError(f"incompatible source {key}")
    state = dict(data["model"])
    old = state["body.0.weight"]
    if old.shape != (256, LEGACY_OBSERVATION_SIZE):
        raise ValueError("unexpected first-layer dimensions")
    expanded = old.new_zeros((256, OBSERVATION_SIZE))
    expanded[:, :LEGACY_OBSERVATION_SIZE] = old
    state["body.0.weight"] = expanded
    network = PolicyNetwork()
    network.load_state_dict(state, strict=True)
    result = {"model": network.state_dict(), "observation_size": OBSERVATION_SIZE,
              "observation_version": OBSERVATION_VERSION, "action_space_version": ACTION_SPACE_VERSION,
              "rules_version": RULES_VERSION, "policy_role": "declarer_card_play",
              "episode": 0, "initialization": {"source": str(source), "source_episode": data.get("episode"),
                                                "source_observation_version": 4,
                                                "source_rules_version": 1,
                                                "deal_ranges": sorted(set(deal_ranges(data))),
                                                "rules_change": "first leader after dealer; failed nolo ends after the trick; 7 has no trump",
                                                "optimizer": "reset"}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        torch.save(result, stream)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(f"saved={migrate(args.source, args.destination)}")


if __name__ == "__main__":
    main()
