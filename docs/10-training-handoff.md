# Training handoff: observation version 5

## Readable training timelines

New batched training runs produce `graphs/traening_egne_stik.png` (numeric)
or `graphs/traening_reward.png` (nolo) and `graphs/traening_kontrakter.png`.
They are line charts from the flushed training rows rather than whole-run bar
charts. Each point summarizes the role's observations in a non-overlapping
50,000-game window; axes use absolute episode numbers and separate role panels.
An open marker denotes the last incomplete window. Numeric contract curves
show declarer-team contract success, inverting defender success. For nolo they
show success for the learner's own role. Training sampling and opponents differ
from held-out tests; neither chart proves strength against a fixed baseline.
Graph aggregates are maintained incrementally with bounded memory. A resumed
run has its own metrics and plots and is not silently combined with earlier
run files or checkpoints. Graph generation does not change policy state.

For an already running older process, build new timelines without touching its
existing `progress.png` (the first scan streams a snapshot of the flushed CSV):

```powershell
.\.venv-cuda\Scripts\python.exe -m training.plot_training_timeline `
  --metrics 'E:\Whist-Numeric-GPU-20261229-02\metrics.csv' `
  --output-dir 'E:\Whist-Numeric-GPU-20261229-02\graphs'
```

Optionally add `--watch-seconds 60 --stop-pid PROCESS_ID` for incremental
updates until that trainer exits, or stop the watcher with Ctrl+C. The watcher
uses below-normal priority and stops at 75% system RAM, 80°C or 90% VRAM to
leave room for the trainer; checks are sampled rather than a hard ceiling.
It never starts or stops training. Each graph file is replaced atomically.

## Isolated PPO batch strength comparison (2026-12-29)

The outstanding 16/32 versus 16/128 evaluation was completed on CPU using
the previously trained 1,024-game snapshots with seeds 310101 and 310102.
Within each pair, initialization seed, device, cohort size 16, learning rate,
two update epochs, minibatch size 256, uniform scenario sampling and mixed
training opponents match; only PPO episode batch size differs. The CPU mask
optimization was previously checked to preserve results bit-for-bit for the
same configuration. Different update times naturally lead to different
subsequent trajectories; this is part of the treatment.

Each pair was evaluated deterministically against tactical opponents on the
same 560 scenarios at seed 1930000000, with 20 deals per contract/role. All
scenario IDs, deal seeds, roles and seats were checked to match, as were the
tactical baseline outcomes. PPO 32 versus 128 mean own-team tricks were
5.669 versus 5.714 for training seed 310101 and 5.674 versus 5.564 for seed
310102; the tactical baseline was 6.462. Nolo success rates were 27.1% versus
25.0% and 25.7% versus 26.4%, respectively, versus 40.7% tactical. Approximate
paired-deal 95% intervals for PPO 128 minus 32 were [-0.055, 0.145] and
[-0.207, -0.012] own-team tricks, and [-5.9, 3.6] and [-4.7, 6.2] percentage
points in nolo. These intervals address deal variation conditional on each
trained pair, not uncertainty over training seeds; there are only two seeds,
20 examples per contract/role, and multiple comparisons. The results do not
establish that either batch size is generally stronger or equivalent.

Machine-readable summaries, including contract/role breakdowns, are in
`E:\Whist-profile-20261229-01\isolated_batch_comparison.json`; the paired
metrics and graphs are `strength_reference_31010{1,2}` and
`strength_batch128_cpu_31010{1,2}`. Evaluation uses the existing 80% RAM,
80°C and 90% VRAM sampled resource guard. Initial RAM was 61%; the guard was
checked every 16 scenarios. No continuous resource peak was recorded. No new
training was started and the old results were not overwritten.

## Batched inference profiling and CPU mask (2026-12-29)

`training.train_batched --profile` writes `profile.json` containing exclusive
wall-clock spans for simulation, preparation/transfers, action selection, PPO
updates, checkpoint writes and plotting. Profiling synchronizes CUDA around
spans and introduces overhead; unclassified wall time includes monitoring,
episode bookkeeping, metrics and profiling overhead. In the 512-episode
numeric 16/32 reference profile, CPU versus CUDA seconds were simulation
0.44/0.46, preparation/transfers 0.28/0.71, action selection 0.31/0.99,
PPO 0.70/0.68, checkpoint 0.04/0.03 and graph 0.95/0.46. The graph includes
one-time startup overhead. Profiles are diagnostic, not throughput timings.

The legal-card mask is now constructed in CPU memory and transferred once
instead of issuing GPU indexing operations for each game. No rule, reward,
observation, PPO formula, checkpoint configuration or policy version was
changed. Thirty-two matching old/new 1,024-game runs had exactly identical
model weights and relevant RNG state on the same device. Old-version
checkpoints with 66 pending episodes resumed through an update identically
with the old and new code, for each family and CPU/CUDA, including optimizer
and RNG. Profiling itself is tested not to alter results. Existing snapshots
remain valid when the original configuration is retained.

Unprofiled 1,024-game experiments compared cohort sizes 16, 32, 64 and 128
with fixed 128-game PPO batches, minibatch 256 and two epochs; the earlier
16/32 setting was also measured. Two seeds were run for each CPU/GPU pair.
The strongest candidates were repeated with 2,048 games, three seeds, and
alternating CPU/GPU order. At cohort/batch 128/128, CPU versus CUDA averaged
371.5 versus 418.8 games/s for numeric and 537.9 versus 582.5 for nolo.
This is approximately 12.7% and 8.3% higher CUDA throughput in these short
trials, not a guarantee for a longer run. Seeds/deals are matched, but CPU and
CUDA random draws yield different card trajectories. Timing excludes final
checkpoint/plot; see the recorded full timing and sampled resource columns.

Increasing PPO batch 32 to 128 changes how often the policy is updated and
changes its advantage normalization and optimizer update grouping. A paired
560-deal evaluation (20 per contract/role; two training seeds) compared the
original 16/32 CPU experiment with the 128/128 CUDA experiment. Numeric own
team tricks were 5.67/5.67 for the former, 5.64/5.71 for the latter and 6.46
for tactical. Nolo success was 27.1%/25.7%, 21.4%/25.7% and 40.7% tactical.
These are exploratory: changing device and cohort as well as PPO batch
confounds attribution; the sample cannot rule out meaningful strength loss.
The separate CPU-only comparison above addresses that confounding, but its
limited sample still cannot establish equivalence. Do not select a model or
claim equivalent playing strength from throughput alone.

An isolated simulation/IPC experiment compared sequential simulation with two
Windows worker processes, sending independent game states each decision round.
For 512 numeric games the serial runs took 0.43–0.62 s and the process runs
2.04–2.37 s, including pool startup; indexed results matched. This is not a
complete parallel PPO trainer, but the tested design did not justify adding
workers and their checkpoint/communication complexity.

Results, manifests, per-episode metrics, graphs, profiles, indexed IPC and
resume comparisons are in `E:\Whist-profile-20261229-01`. The throughput trials
recorded 1,024 or 2,048 episodes each and used own-team trick reward for
numeric and existing terminal training reward for nolo. Example refresh:
`python -c "from pathlib import Path; from training.plot_metrics import plot_general_cardplay; p=Path(r'E:\Whist-profile-20261229-01\verify_numeric_320101_128_cuda'); plot_general_cardplay(p/'metrics.csv', p/'graphs'/'progress.png')"`.
The long-run recommendation is provisional: use CUDA 128/128 only as a speed
experiment, not a proven strength improvement. At the end of testing another
GPU-using game became active; an additional profile stopped at the 80% RAM
guard after 128 games. Further profile and isolated strength runs were not
started at that time to avoid interfering with that activity; the isolated
strength run was completed later as described above. Resource sampling is not a
hard real-time ceiling and can detect a transient crossing after it occurs.

## Interleaved batched PPO experiment (2026-12-28)

`training.train_batched` interleaves separate games in one CPU thread and
batches the learner's ready decisions in one network call on CPU or CUDA. This
is concurrency, not parallel multicore simulation. Each controller owns its
game, observations, legal mask, action and records. PPO's parameters are not
updated until the complete on-policy episode batch has been collected. Numeric
uses centered own-team tricks; nolo uses the existing terminal training reward.
Numeric covers contracts 7–13 in declarer, partner and defender roles; nolo
covers Sol, ren sol and bordlægger as declarer and defender, plus Paskrig as
individual. No bidding model is trained. Opponents are fixed rule/tactical
policies, not league opponents. Uniform fixed-contract scenarios omit auction
history. The defaults start both models from random weights.

Snapshots are written at complete cohort boundaries, at 50,000-episode
boundaries, every 1,700 seconds by default, and at normal stop. A signal, STOP
file, deadline or resource limit encountered during collection discards that
cohort and restores its starting CPU/CUDA RNG state. Completed but not yet
updated episodes are saved. An exception during collection or optimizer update
does not create a new final checkpoint; use the last valid snapshot. Monitoring
is sampled at most once per second and checks occur between game steps; an
update, plot or filesystem operation can delay the limit/deadline/checkpoint.
Resource limit stops rather than pauses this trainer. The run is not a hard
real-time guarantee against a transient limit crossing.

Resume in a **new** run directory with the same device, seed, scenario group,
sampling, opponents and batch/update settings. `--episodes` is additional.
Old trainer checkpoints cannot be directly resumed: their algorithm and
configuration differ. This trainer does not offer a weight-import option;
copying only weights would start a new experiment with a reset optimizer, RNG,
episode count and pending batch, not resume. Interruption tests cover pending
data and cancelled cohorts on CPU and CUDA. Ending a run at a partial cohort
can change the batching and random draw order relative to an uninterrupted
run; for exact matching split at an ordinary cohort boundary.

Benchmarks and held-out comparisons are in `E:\Whist-batched-20261228-01`.
Two sequential repetitions per family/device used 1,024 episodes each, seeds
220001 and 220002, width 16, PPO batch 32, minibatch 256, two epochs and
uniform deals. CPU versus CUDA, episodes/s excluding final plot and snapshot:
numeric 292.6/212.1 versus 204.8/177.6; nolo 390.1/358.0 versus 252.0/227.6.
Observed sampled peaks were 76.5% system RAM, 56°C, and 7.78% VRAM. Samples
can miss short peaks; other desktop activity was present. CUDA was slower in
both repeats for each family; these small timings do not establish strength.

The paired fixed-deal evaluation uses seed 1920000000, 560 deals (20 per
contract/role), deterministic learner and tactical table opponents. The old
3,000-episode warm-start split checkpoints and two new 1,024-episode scratch
CPU splits were each compared with the same tactical baseline. For numeric,
mean own-team tricks were 5.85 old, 5.80/5.80 new, 6.65 tactical. For nolo,
success was 22.1% old, 27.1%/25.7% new, 47.1% tactical. These small groups
are exploratory; training budgets and initializations differ, and neither
newest nor fastest is automatically strongest. Per-role results and graphs,
paired rows and aggregate JSON are preserved in that directory.

## Snapshot publication update

New snapshots are written and fsynced to a temporary file in the checkpoint
directory, then published with an exclusive hard link. A failed write is not
published as a `.pt` checkpoint and existing snapshots are never replaced.
This requires a filesystem supporting hard links. A sudden power failure can
still affect filesystem metadata; retain earlier snapshots and validate loads.
This change does not add parallel games or batched inference.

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
are published exclusively after writing; after a crash, choose an earlier valid
snapshot if the newest cannot be loaded. The reward functions in phase 2 are training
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


Experimental imitation and nolo-declarer routing are documented in
`experiments/AB_RESULTS_DA.md`. `--objective imitation` uses the tactical
teacher's legal actions and ordinary player observations; its training metrics
describe teacher trajectories, not the learned policy. Resume an imitation
run only with the same objective and configuration. Evaluate a separate
specialist with `training.evaluate_general --nolo-specialist SPECIALIST.pt`
alongside the general `--checkpoint`; the router only selects it for a public
nolo declarer. It is not automatically used by production play. The 3,000- and
10,000-episode snapshots are retained separately; neither has been established
as best, and both remain weaker than the tactical baseline in the test.


Contract-family research prototype: `--scenario-group numeric` covers 7–13
in declarer, partner and defender roles; `--scenario-group nolo` covers Sol,
Ren sol and Bordlaegger in declarer and defender roles, plus Paskrig individual.
`training.evaluate_general --nolo-family-specialist` routes the public contract
to a nolo-family specialist and other contracts to the general/numeric model.
Both checkpoints must have compatible rules and observation versions; the
nolo checkpoint must record scenario_group=nolo. This is evaluation routing,
not automatic integration into a player. Full-strength training is unproven.

`--objective vectorized` batches card decisions within one episode while
retaining the existing clipped policy/value objective. This is not DouZero,
not batched multi-episode PPO and not a guarantee of better learning. Training
settings are checkpointed and must match exactly on resume. Measured on 210
numeric episodes: 14.1s reward versus 12.9s vectorized, including final graph;
timing is approximate and machine-dependent.

On unexpected exceptions at a safe boundary, the snapshot reason is now
`final_error`, and the exception propagates. A crash during an episode may not
produce a final snapshot; use the last valid periodic snapshot. Historical
`final_complete` files can have been written on an exception; the old run did
not record enough diagnostic data to determine its actual stop reason.

Research reference: Zha et al., DouZero (2021),
https://proceedings.mlr.press/v139/zha21a.html uses action-value networks,
Monte Carlo returns and parallel self-play actors; those components are not
implemented by this prototype. Schulman et al., PPO (2017),
https://arxiv.org/abs/1707.06347 uses minibatches and multiple epochs of
sampled interaction; the current update batches one episode only. To establish
a stronger learning method, implement and validate a resumable multi-episode
rollout/value-learning algorithm, benchmark it against the existing checkpoints
and tactical opponents, and only then recommend a substantive long run.


## Multi-episode PPO prototype

`--objective ppo-batch` collects complete episodes from the current policy
without updating it, then optimizes a clipped policy objective over shuffled
minibatches with fixed normalized Monte Carlo advantages, a value loss and an
entropy term. The implementation is inspired by PPO; it is not DouZero and
does not include its action-value architecture or parallel actors. Defaults
are 32 episodes per rollout batch and minibatches of 256 decisions. The batch
sizes are stored in the checkpoint configuration and bounded by the trainer.

Checkpoint snapshots store completed episodes waiting for the next update,
including the player's encoded observations, legal action sets, selected card,
old action log probabilities, value predictions and episode reward. They also
store model, optimizer and PyTorch RNG as before. A resume with the same
configuration restores pending data; an automated interrupted-versus-continuous
test checks identical weights and random state. Episode counts include pending
episodes: a checkpoint taken mid-batch has not yet used those games to update
the weights. STOP and deadlines save them rather than force an early update.
Snapshots are published after writing and deadlines are checked at episode boundaries.
`--episodes` on resume is an additional count, and a fresh run directory is
required. Metrics loss is blank for episodes that do not trigger an update.

The 3,000-episode trials `runs/ppo_batch_trial_numeric_01` and
`runs/ppo_batch_trial_nolo_01` warm-start from the same existing general
checkpoint with a reset optimizer, seed 1700000000, two epochs and mixed
opponents. Each checkpoint has 24 pending games; weights reflect 2,976 games.
The paired test `runs/ppo_batch_trial_eval_01/paired_summary.csv` uses 2,800
fixed uniform scenarios at seed 1180000000 against tactical opponents. On
all roles the old model had reward -4.690, split model -4.675, tactical -2.497;
success was 32.7%, 32.7% and 42.0%. The approximate paired 95% interval for
the split-minus-start reward is [-0.065, 0.095]. The scenarios were used in
previous comparisons, and only one training seed was tried. This does not
establish improved strength or justify calling either new model best.

For a real continuation, preserve `--curriculum general --objective ppo-batch`,
`--scenario-group`, `--batch-episodes`, `--minibatch-size`, seed, sampling,
opponents, epochs and device from the run manifest, replace `--init-from` by
`--resume CHECKPOINT`, and specify a new `--run-dir`. Check that the selected
checkpoint loads correctly. An interrupted update may leave no new checkpoint;
resume from the latest intact snapshot. The resource thresholds and elapsed
wall-clock limit apply on resume as a fresh time budget.


## GPU throughput investigation

For `ppo-batch` CUDA runs, `--rollout-device cpu` keeps a separate CPU copy of
the policy for individual card decisions and copies updated weights from the
CUDA training network after each rollout batch. The CPU policy is built by
copying the loaded network without consuming RNG. The option is recorded in
checkpoint configuration. Continue with the same device and rollout option;
CPU checkpoints cannot be resumed as CUDA by changing the device flag.
CUDA RNG states are restored from CPU byte tensors, and pending PPO data is
returned to CPU on load. A CUDA interruption/resume test covers these paths.
Existing checkpoints and CPU default behavior are preserved.

The measured profile in `runs/gpu_profile_01/cuda.prof` showed that individual
card decisions dominated the GPU update. Repeated numeric experiments in
`runs/gpu_repeat_*` compared 1,024 games per run from the same warm start:
for seeds 1770000000 and 1780000000, CPU episode times were 58.77 and 58.02
seconds; CPU rollout plus CUDA update took 59.84 and 59.55 seconds. Runs were
sequential while another training job was active, so timings are indicative,
not a controlled standalone benchmark. This does not demonstrate a GPU speed
advantage; CPU remains recommended. Different numerical operations and RNG
streams can yield different trajectories; throughput does not establish
learning equivalence. CUDA checkpoint resume with a pending batch was verified
on this machine. GPU temperature and memory limits remain active.
