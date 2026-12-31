"""Copy v5/rules-v2 weights to a current-rules warm start; never resume old optimizer."""
import argparse
import hashlib
from pathlib import Path
import torch
from training.holdout import deal_ranges
from whist_ai.model import ACTION_SPACE_VERSION, OBSERVATION_SIZE, OBSERVATION_VERSION, RULES_VERSION, PolicyNetwork


def migrate(source: Path, destination: Path):
    raw = source.read_bytes()
    data = torch.load(source, map_location="cpu", weights_only=True)
    for key, value in {"observation_size": OBSERVATION_SIZE, "observation_version": OBSERVATION_VERSION,
                       "action_space_version": ACTION_SPACE_VERSION, "rules_version": 2}.items():
        if data.get(key) != value:
            raise ValueError(f"incompatible source {key}")
    if data.get("policy_role") not in ("general_card_play", "declarer_card_play"):
        raise ValueError("unsupported policy role")
    network = PolicyNetwork()
    network.load_state_dict(data["model"], strict=True)
    result = dict(model=network.state_dict(), observation_size=OBSERVATION_SIZE,
                  observation_version=OBSERVATION_VERSION, action_space_version=ACTION_SPACE_VERSION,
                  rules_version=RULES_VERSION, policy_role=data["policy_role"], episode=0,
                  initialization=dict(source=str(source), source_sha256=hashlib.sha256(raw).hexdigest(),
                                      source_episode=data.get("episode"), source_rules_version=2,
                                      deal_ranges=sorted(set(deal_ranges(data))),
                                      rules_change="failed nolo ends after the trick; 7 has no trump", optimizer="reset"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as file:
        torch.save(result, file)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(f"saved={migrate(args.source, args.destination)}")


if __name__ == "__main__":
    main()
