"""Allow only reviewed, exact source transitions for bidder checkpoints."""

# Stored outside the fingerprint so both sides of each transition can be pinned.
MONITOR_UPGRADE = (
    "24f8ef22f28318b89c8736d128cf9c7fcfbee28fa7bcc33482d3cf18edcf28d4",
    "a6ec475f97cdd5ac785bd3f1b322a6078276efb28e19e869df4cbc021febcd69",
)


def compatible_bidder_config(stored, current):
    if stored == current:
        return True
    transition = stored.get("code_sha256"), current.get("code_sha256")
    return transition == MONITOR_UPGRADE and dict(stored, code_sha256=transition[1]) == current
