# Training handoff: observation version 4

The corrected patch is based on redesign commit d4e9b03. It hides the called
card holder until the card is played and rejects old observation checkpoints.
Do not use old checkpoints as a starting point for this observation version.

No substantive training should be launched with the current declarer trainer:
it overwrites a single checkpoint, has no wall-clock deadline, and its resource
guards can wait indefinitely. It does not satisfy the requested immutable 50,000
episode / 30 minute snapshots or bounded shutdown. Resume also lacks complete
configuration and random-state validation. The reward functions in phase 2 are
training objectives, and do not establish actual game-point settlement.

Before a long run, confirm the actual settlement and special-contract rules,
implement and test bounded checkpointing, recovery and fixed-deal evaluation,
then run a resource benchmark. First train declarer card play for 7, 8 and 9;
the auction, trump and partner selection are fixed in that first stage. Later
stages cover 10–13, all nolo contracts and Paskrig, partner and defender play,
and finally bidding, passing, trump and partner selection, with separate
held-out metrics and gates as described in the training plan.
