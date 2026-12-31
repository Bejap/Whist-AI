"""Explicit weight-only transfer from legacy trump-seven rules to rules v4."""

import argparse
import os
import tempfile
from pathlib import Path

import torch

from training.finetune_bidder import sha
from training.holdout import LEGACY_BIDDER_RANGES, deal_ranges
from whist_ai.model import (ACTION_SPACE_VERSION, OBSERVATION_SIZE, OBSERVATION_VERSION,
                            RULES_VERSION, PolicyNetwork)


def migrate(source, destination, kind):
    source, destination = Path(source).resolve(strict=True), Path(destination)
    if kind not in ("bidder", "numeric_card"):
        raise ValueError("unsupported migration kind")
    old = torch.load(source, map_location="cpu", weights_only=False)
    imitation = old.get("method") == "teacher-imitation-prototype-not-resumable"
    if imitation:
        if kind != "bidder" or old.get("teacher") != "ConservativeNumericTactical":
            raise ValueError("incompatible legacy imitation checkpoint")
        source_version = 3  # Documented origin: v3 pilot and v3 teacher.
    else:
        source_version = old.get("rules_version")
        if (source_version != 3 or old.get("observation_version") != OBSERVATION_VERSION or
                old.get("action_space_version") != ACTION_SPACE_VERSION or old.get("observation_size") != OBSERVATION_SIZE):
            raise ValueError("source must be an observation-v5, rules-v3 checkpoint")
        if kind == "numeric_card" and (old.get("policy_role") != "general_card_play" or
                old.get("config", {}).get("scenario_group") != "numeric"):
            raise ValueError("source is not the numeric card specialist")
        if kind == "bidder" and old.get("policy_role") not in ("numeric_bidder_imitation_finetune_v1", "bidder_numeric_experiment"):
            raise ValueError("source is not a legacy bidder")
    network = PolicyNetwork()
    network.load_state_dict(old["model"], strict=True)
    seed = old.get("config", {}).get("seed", old.get("seed"))
    count = old.get("hands") if imitation else old.get("episode")
    inherited = set(deal_ranges(old))
    if kind == "bidder":
        inherited.update(LEGACY_BIDDER_RANGES)
    payload = dict(model=network.state_dict(), observation_size=OBSERVATION_SIZE,
                   observation_version=OBSERVATION_VERSION, action_space_version=ACTION_SPACE_VERSION,
                   rules_version=RULES_VERSION, policy_role="general_card_play" if kind == "numeric_card" else "bidder_v4_weight_init",
                   episode=0, config={"scenario_group": "numeric", "transfer": "rules3_to_rules4_weight_only",
                                      "inherited_deal_ranges": sorted(inherited)},
                   migration={"kind": kind, "source": str(source), "source_sha256": sha(source),
                              "source_rules_version": source_version, "source_episode": old.get("episode"),
                              "source_seed": seed, "source_deals": count,
                              "source_init_sha256": old.get("config", {}).get("init_sha256"),
                              "note": "weight-only transfer; reset optimizer/RNG/episode; no established seven strength"})
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".migration-", suffix=".tmp",
                                         delete=False) as file:
            temporary = Path(file.name)
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"weight-only transfer: {source} -> {destination}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument("--kind", choices=("bidder", "numeric_card"), required=True)
    a = p.parse_args()
    migrate(a.source, a.destination, a.kind)
