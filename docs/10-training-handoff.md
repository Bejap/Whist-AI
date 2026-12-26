# Training handoff: observation version 5

The corrected patch is based on redesign commit d4e9b03. It hides the called
card holder until the card is played and rejects old observation checkpoints.
Do not use old checkpoints as a starting point for this observation version.

The declarer trainer writes distinct snapshots every 50,000 episodes and at
most every 1,700 seconds, and a final snapshot when stopping. It checks RAM,
GPU temperature and VRAM before each episode. At a limit it saves and pauses,
polling every 15 seconds until RAM is below 75%, GPU temperature below 70 C,
and VRAM below 85% with the default limits. Pause time counts toward the wall
clock deadline; snapshots continue during the pause. The deadline and checkpoint interval are checked at episode
boundaries; a running episode, graph or filesystem operation may delay them.
Each snapshot contains model, optimizer, RNG state and configuration. Writes
are exclusive but not atomic; after a crash, choose an earlier valid snapshot
if the newest cannot be loaded. The reward functions in phase 2 are training
objectives and do not establish actual game-point settlement.

The user clarified that Bordlaegger's hand is visible and all contracts play
until all cards are played. Version 5 includes the exposed hand, the announced
called card's rank, and ordered bidding history. The user prioritizes a balanced risk-sensitive reward over
exact game-point settlement; label current reward metrics accordingly.

For a new v5 experiment use `--init-from runs\migration_v5_01\candidate_187981_v5.pt`
and a new run directory. This is a warm start with a fresh optimizer and episode
counter, not a resumption of the v4 run. Resume a v5 run with `--resume` and
its own checkpoint. Do not mix v4 and v5 metrics. The candidate is selected
from the tested checkpoints, not a claim that it is the best possible policy.
The current trainer still trains only numeric declarer card play; it does not
train bidding, partner, defenders, or nolo/Paskrig.

The resource guard stopped the real smoke test at episode 0 because RAM was
85.4%, above the 80% limit. Free RAM and repeat a short test before a long run.
CUDA is unavailable in the installed PyTorch; use CPU unless that changes.

```powershell
py -3.12 -u -m training.train_declarer_cardplay --run-dir runs\trial_01 --episodes 1000000 --device cpu --memory-limit 80 --gpu-temperature-limit 80 --gpu-memory-limit 90 --max-seconds 18900
```

The directory must be new. Stop safely with Ctrl+C or create a file named STOP
in the run directory; the current episode finishes before the final save.
Resume in a new run directory with the original seed, contracts, device and
update epochs, adding `--resume PATH_TO_CHECKPOINT`. Evaluation is manual, not
automatic: use `python -m training.evaluate_declarer --episodes 576 --seed
900000 --checkpoint PATH_TO_CHECKPOINT --metrics NEW_EVAL.csv --graph
NEW_EVAL.png` for each snapshot, keeping the seed and episode count fixed and
the output paths distinct. This reports training reward, not official points.
Small groups are not reliable evidence; compare multiple independent seed sets.

First train declarer card play for 7, 8 and 9;
the auction, trump and partner selection are fixed in that first stage. Later
stages cover 10–13, all nolo contracts and Paskrig, partner and defender play,
and finally bidding, passing, trump and partner selection, with separate
held-out metrics and gates as described in the training plan.
