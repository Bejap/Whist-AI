"""Conservative (first seed, count) reservations, including scenario retries."""

from training.general_scenarios import SEEDS_PER_SCENARIO

# The imitation source inherited the 200-game pilot, which used the fixed
# numeric card checkpoint. Keep this lineage even in an all-tactical test
# where the card file is not loaded and old bidder files lack these ranges.
LEGACY_BIDDER_RANGES = (
    (1200000000, 200), (1450000000, 600), (230001, 3046656 * SEEDS_PER_SCENARIO),
)


def deal_ranges(data):
    config = data.get("config", {})
    if config.get("seed") is not None and data.get("episode"):
        general = data.get("policy_role") == "general_card_play"
        stride = SEEDS_PER_SCENARIO if general else 1
        # Legacy trainers use 1-based episode numbers as offsets.
        offset = int(data.get("policy_role") in ("shared_full_game", "card_play"))
        yield config["seed"] + offset, data["episode"] * stride
    for first, count in config.get("inherited_deal_ranges", ()):
        yield first, count
    for source in (data.get("initialization"), config.get("initialization")):
        if source:
            yield from source.get("deal_ranges", ())
    migrations = [data.get("migration"), config.get("init_migration"), config.get("card_migration")]
    migrations.extend(source.get("migration") for source in config.get("opponent_sources", {}).values())
    for source in migrations:
        if source and source.get("source_seed") is not None and source.get("source_deals"):
            stride = SEEDS_PER_SCENARIO if source.get("kind") == "numeric_card" else 1
            yield source["source_seed"], source["source_deals"] * stride


def check_holdout(seed, episodes, ranges, *, stride=1):
    if seed < 0 or episodes <= 0:
        raise ValueError("need a non-negative seed and positive evaluation count")
    for first, count in ranges:
        if seed < first + count and first < seed + episodes * stride:
            raise ValueError(f"held-out evaluation overlaps training seeds [{first}, {first + count})")
