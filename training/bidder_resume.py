"""Allow only reviewed, exact source transitions for bidder checkpoints."""

# Stored outside the fingerprint so both sides of each transition can be pinned.
MONITOR_UPGRADE = (
    "24f8ef22f28318b89c8736d128cf9c7fcfbee28fa7bcc33482d3cf18edcf28d4",
    "a6ec475f97cdd5ac785bd3f1b322a6078276efb28e19e869df4cbc021febcd69",
)
AUTO_RESUME_HASH = "1dfa75dab99ca7caac6da726b1fa8bdaf028263fd5b450e0f722ff96e64d193e"
TARGET_EPISODE_HASH = "b302491ec2b3127bfb7cdb430b6789e074c98bd65ccf92ec94e8df7520e288cd"
REVIEWED_TRANSITIONS = {MONITOR_UPGRADE, *((old, AUTO_RESUME_HASH) for old in MONITOR_UPGRADE),
                        *((old, TARGET_EPISODE_HASH) for old in (*MONITOR_UPGRADE, AUTO_RESUME_HASH))}


def compatible_bidder_config(stored, current):
    if stored == current:
        return True
    transition = stored.get("code_sha256"), current.get("code_sha256")
    return transition in REVIEWED_TRANSITIONS and dict(stored, code_sha256=transition[1]) == current
