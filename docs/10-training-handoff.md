# Training handoff: observation version 5

The corrected patch is based on redesign commit d4e9b03. It hides the called
card holder until the card is played. Direct loading of incompatible checkpoints
is rejected. Only the explicit v4/rules-v1 weight migration described below is
supported; never initialize from observation version 3 or earlier.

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

The user clarified that Bordlaegger's hand is visible and that a failed Sol,
Ren sol or Bordlaegger ends immediately after the failing trick. This is rules
version 3; old rules-v2 checkpoints cannot be resumed without explicit weight
migration and new evaluation. Version 5 includes the exposed hand, the announced
called card's rank, and ordered bidding history. The user prioritizes a balanced risk-sensitive reward over
exact game-point settlement; label current reward metrics accordingly.

`--deal-sampling suitable` enables an experimental suitability-based sampler:
one fifth of scenarios remain unfiltered, Paskrig is unfiltered, and the rest
choose a plausible declarer hand from a small deterministic candidate set.
Numeric contracts 7–8, 9–10 and 11–13 select from 4, 8 and 16 candidates;
the three nolo contracts select from 8 using low-ace-aware heuristics. Scores are
heuristics, not probabilities or legal restrictions. Only the scenario generator
uses the score; policies receive ordinary legal observations. Fixed-deal
evaluation remains uniform so this selection does not contaminate the benchmark.

Use `python -m training.migrate_rules_v2 OLD.pt NEW.pt` to copy a trusted
observation-v5/rules-v2 model into rules v3 as a weight-only warm start. This
resets optimizer and episode, never overwrites the source, and records the
source hash. League members also need explicit copies; an old run cannot be
resumed as if its dynamics had not changed. Re-evaluate the migrated model and
the new sampling on fresh held-out deals before a substantive new run.

The previous rules-v2 experiment used `--init-from runs\migration_v5_rules2_01\candidate_187981.pt`;
that checkpoint is not directly compatible with rules v3. A migrated v3 weight
copy can be used in a new run directory. This is a warm start with a fresh optimizer and episode
counter, not a resumption of the v4 run. Resume a v5 run with `--resume` and
its own checkpoint. Do not mix v4 and v5 metrics. The candidate is selected
from the tested checkpoints, not a claim that it is the best possible policy.
The default curriculum still trains only numeric declarer card play. The new
`--curriculum general` trains card play for numeric contracts 7–13 in declarer,
partner and defender roles, all three nolo contracts in declarer and defender
roles, and Paskrig as an individual. It does not train bidding or declarations.
It uses deterministic fixed-contract scenarios, frozen rule opponents, and
the existing terminal training reward. The user confirmed the nolo trick limits
and low aces in nolo and Paskrig. The training reward is not verified official
settlement.

Initial rules-v2 checks compared the migrated candidate against the rule
baseline on 576 fixed deals at each of seeds 900000000 and 901000000 for
declarer 7–9. Both CSV/graph pairs are in `runs/rules2_numeric_baseline_01`.
The general baseline in `runs/general_rules2_baseline_02` uses 840 fixed deals
at seed 1020000000, only 30 per contract/role, so groups are exploratory and
marked as low sample. The matching `_01` is an earlier rendering of the same
cases without the low-sample marker.
`runs/general_baseline_01` and `runs/general_smoke_01` predate the rule fix and
must not be treated as results under rules v2.

For comparable general evaluations, use `training.evaluate_general` with the
same `--episodes 840` and `--seed 1020000000`, a checkpoint, and a fresh CSV
and graph path per snapshot. This is a small initial benchmark: reserve a
second unseen seed range and increase samples before selecting a best model.

The rules-v2 general smoke test completed 28 episodes, one per contract/role.
The earlier resource guard test stopped at episode 0 at 85.4% RAM; available
memory can change, so the guard remains active. CUDA was unavailable in the
installed PyTorch; use CPU unless that changes. The following historical
rules-v2 command must not be used under rules v3:

```powershell
py -3.12 -u -m training.train_declarer_cardplay --curriculum general --init-from runs\migration_v5_rules2_01\candidate_187981.pt --run-dir runs\general_01 --seed 3000000 --episodes 1000000 --device cpu --memory-limit 80 --gpu-temperature-limit 80 --gpu-memory-limit 90 --max-seconds 18900
```

The directory must be new. Stop safely with Ctrl+C or create a file named STOP
in the run directory; the current episode finishes before the final save.
Resume in a new run directory with the original curriculum, seed, contracts,
device and update epochs, replacing `--init-from` with `--resume PATH_TO_CHECKPOINT`.
Evaluation is manual, not automatic. For the general curriculum use
`python -m training.evaluate_general --episodes 840 --seed 1020000000
--checkpoint PATH_TO_CHECKPOINT --metrics NEW_EVAL.csv --graph NEW_EVAL.png`
for each snapshot, keeping seed and episode count fixed and paths distinct.
This reports training reward, not official points.
Small groups are not reliable evidence; compare multiple independent seed sets.

The stronger-opponent stage is a separate experiment after the current run:
use `--curriculum general --opponents mixed --init-from PATH_TO_SELECTED_CHECKPOINT`
with a new `--run-dir` and a distinct training seed such as 200000000. This
copies the selected policy weights and resets the optimizer and episode count.
For a true resume of that new run, preserve `--opponents mixed` and the seed,
and use `--resume` with one of its checkpoints in another new run directory.
Benchmark against the tactical baseline with `training.evaluate_general`
using `--baseline tactical --table-opponents tactical`; keep seed, sample count,
and output paths fixed across checkpoint comparisons except for unique paths.
The tactical policy has outperformed the original rule policy on the initial
benchmarks, but it is not a human-level opponent by assumption.

`--scenario-group nolo-declarer` is an isolated specialist experiment for
Sol, Ren sol and Bordlaegger as declarer. It changes scenario configuration;
resume must use the same group, seed, sampling and opponent configuration.
Initial tests and limitations are documented in `experiments/AB_RESULTS_DA.md`.

The league option `--opponents league --league-checkpoints PATH1 PATH2 PATH3`
uses fixed general-model snapshots plus the tactical policy. Keep every league
file unchanged; SHA-256 identities are stored and checked on resume. To resume,
provide the same `--league-checkpoints`, curriculum, seed and optimizer settings
with the new run's `--resume` checkpoint. A league run is one trainable learner
against frozen opponents, not four independently trained simultaneous agents.

First train declarer card play for 7, 8 and 9;
the auction, trump and partner selection are fixed in that first stage. Later
stages cover 10–13, all nolo contracts and Paskrig, partner and defender play,
and finally bidding, passing, trump and partner selection, with separate
held-out metrics and gates as described in the training plan.
