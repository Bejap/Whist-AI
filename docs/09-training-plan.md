# Training plan: specialists before integration

This is the authoritative execution plan for model training. A training run is
not considered progress toward the final agent unless its phase gate below is
met and its artifacts are recorded.

## Current status

Observation version 4 hides the partner identity until the called card is
played. Earlier checkpoints were trained with leaked information and cannot
be resumed or evaluated as version 4; start a fresh experiment and baseline.
The user confirmed that a player holding all four aces must call a king. The
remaining details of legal partner-card selection and actual settlement still
need confirmation against the exact Esmakker rules.

Observation version 5 adds the exposed Bordlaegger hand, called-card rank and
ordered auction. V4 checkpoints cannot be resumed directly in the v5 trainer.
The explicit migration in `training.migrate_observation_v4` copies the v4
weights and zero-initializes new inputs; it resets the optimizer and episode
count and creates a new experiment, not an exact resume. Never migrate v3 or
earlier checkpoints. Before the opening-leader correction, a v5/rules-v1 copy
produced the same 1,152 rule/model rows as the v4/rules-v1 source on the old
evaluation set. The current rules-v2 migration is a weight-only warm start,
not evidence of unchanged full-game behavior after the rule change.

Rules version 2 corrects the first lead: the player after the dealer starts.
All rules-v1 training and evaluation results are historical; they cannot be
used to claim performance under the corrected rule. The v4-to-v5 migration is
an explicit transfer of weights across this rule change, with a new optimizer
and no claim of equivalent behavior. Evaluate before deciding whether to train.

Rules version 3 ends all failed nolo games after the failing trick, as explicitly
confirmed by the user. Previous rules-v2 checkpoints cannot be resumed directly;
`training.migrate_rules_v2` copies weights into a new rules-v3 initialization,
resets optimizer and episode, and records the source fingerprint. Old v2 metrics
are historical and cannot establish v3 results.

The optional `--deal-sampling suitable` experimental curriculum favors hands
that fit the fixed contract while keeping 20% unfiltered and all Paskrig deals
unfiltered. Suitability is a heuristic, not a legality check, nor a calibrated
estimate of bid probability. Evaluate it against a uniform-sampling control
on the same held-out deals; fixed evaluation remains unfiltered.

The bounded trainer also provides `--curriculum general` as an experimental
mixed contract/role curriculum. Its separate paired evaluator is
`training.evaluate_general`. This scaffolds all contracts and meaningful roles
but does not by itself establish the specialist phase gates or train bidding.

- [x] Rules engine and terminal settlement tests
- [x] Public-information observation with card ownership and void suits
- [x] Resumable checkpoints with optimizer state
- [x] Fixed rule opponents and held-out evaluation scaffold
- [x] Historical 138-feature checkpoint retained
- [ ] Declarer card-play curriculum
- [ ] Counterfactual contract evaluator
- [ ] Legacy checkpoint opponent adapter
- [ ] Bidding and declaration specialist
- [ ] Integrated controller benchmark

The existing `observation_v3` joint run is a historical full-game baseline. It
must not be used as evidence that the specialist plan has succeeded.

## Non-negotiable reward policy

Use the authoritative terminal Esmakker settlement from the rules specification.
Do not add a reward bonus for bidding 8 or 9, do not penalize bidding 7 merely
because it is 7, and do not add per-card or per-trick reward in the baseline.
Any shaping experiment requires an explicit comparison against the terminal
reward on identical seeds and must be rejected if held-out settlement worsens.

## Phase A: card-play specialist

The balanced scenario grid rotates contract, declarer, dealer, trump, and
partner suit independently over a complete cycle. It changes the scenario
sequence from earlier versions: use a fresh checkpoint, metrics file, and
graph for this experiment instead of appending to an older run.

For a paired held-out comparison of rule declarer and trained declarer, run
`python -m training.evaluate_declarer --episodes 576 --seed 900000 --checkpoint checkpoints/declarer_cardplay_balanced_v1.pt --metrics graphs/eval_900k.csv --graph graphs/eval_900k.png`.
Repeat with a second non-overlapping seed range and different output paths.
The metric called settlement is the engine's terminal game-point reward; it
is not a separate monetary settlement model. Each pair uses the same deal and
scenario. This benchmark alone does not establish the full Phase A exit gate.

The first card-play specialist is a declarer-team specialist. The auction and
declaration are fixed by the scenario, the learner is always the declarer, and
the partner and defenders are frozen rule policies. The learner receives the
legal public observation and selects only legal cards. Bidding is not learned
in this phase.

The historical mixed-role trainer is diagnostic only. It rotates one policy
through declarer, partner, and defender roles and mixes every contract; its
overall success rate must not be used as evidence that declarer play works.

## Competitive-strength evaluation and next opponent curriculum

The original RulePolicy card baseline simply plays its highest-ranked legal
card. `TacticalPolicy` is a new, observation-only candidate baseline that
accounts for the current trick, trump, avoiding tricks, and known teammates.
It uses no hidden hands. In paired tests at seeds 1040000000 and 1050000000,
100 deals per contract/role, tactical had higher mean training reward than the
old rule policy in 25 of 28 groups on each seed. The 50000 mixed-role model
had higher reward than tactical in only 3 of 28 groups on each seed. These are
early benchmarks, not evidence of human-level strength. In those two tests
both policies occupied the same evaluated seat on the same deals, while the
other seats used the old rule policy. `runs/tactical_table_01` separately
evaluates the model with tactical policies in the other three seats.

The preceding user-launched run used its original rule opponents. For
a separate experiment, `--curriculum general --opponents mixed`
trains against a deterministic mix of the old rule and tactical opponents.
`--init-from` accepts a compatible general checkpoint as a weight-only warm
start with a new optimizer, episode counter, metrics and experiment directory;
this is not an exact resume. Compare candidate checkpoints on fixed deals with
both rule and tactical tables, and do not select the newest automatically.

## First snapshot league

The bounded trainer supports `--opponents league` with one to four frozen
compatible general card-play checkpoints. For each non-learning seat, a
deterministic seeded choice selects the tactical baseline half the time and
one of the frozen checkpoints otherwise. Frozen policies receive only their
own normal observations, run in inference mode, and are not optimized. The
checkpoint records the paths, episode counts and SHA-256 hashes of the league;
resume rejects changed league files or configuration. This trains one learner
against a fixed population. These initial members are snapshots of a previous
run, not independently trained self-play agents. Future experiments can train
separate learners with different seeds, freeze them, and compare them on fixed
independent deals before including them in a new league.

Before the first league run, six eligible starting policies were compared on
two fixed 840-deal sets (seeds 1080000000 and 1090000000), with all other seats
using the tactical policy. The migrated original policy had the highest mean
training reward over the equally balanced 28 contract/role categories; its
lead over the next policy was small and each category had only 60 cases. It is
a provisional initialization, not a proven best or human-level model. Raw
comparisons and `checkpoint_ranking.csv` are in `runs/stronger_selection_01`.

### Phase A1: numeric declarer foundation

Start with numeric contracts 7, 8, and 9. Rotate declarer seat, dealer, deal
seed, trump suit, and partner card. The training target is the authoritative
terminal settlement for the declarer team. The primary metrics are declarer
team success and mean settlement, reported separately for each contract.

Do not resume the mixed-role checkpoint. Use a new checkpoint and metrics file
for this curriculum so that role and objective boundaries are explicit.

The A1 trainer is `training.train_declarer_cardplay`. The current bounded
user-owned launch and resume instructions are in `docs/10-training-handoff.md`.
The historical command below is retained for context and must not be used with
the new trainer:

```powershell
.venv\Scripts\python.exe -u -m training.train_declarer_cardplay `
	--episodes 100000 `
	--seed 150000 `
	--contracts 7,8,9 `
	--checkpoint checkpoints\declarer_cardplay_balanced_v1.pt `
	--device cuda `
	--update-epochs 4 `
	--memory-limit 80 `
	--memory-resume 75 `
	--gpu-temperature-limit 80 `
	--gpu-temperature-resume 70 `
	--gpu-memory-limit 90 `
	--metrics graphs\declarer_cardplay_balanced_v1_metrics.csv `
	--graph graphs\declarer_cardplay_balanced_v1_progress.png `
	--graph-every 1000
```

The previous `training.train_cardplay` command remains available only for
diagnostic comparison and must not write to the A1 checkpoint or metrics path.

### Phase A2: staged difficulty

Add contracts 10, 11, 12, and 13 only after A1 beats the fixed rule card-play
baseline on held-out declarer-team settlement. Add Sol, Ren sol, and
Bordlaegger as a separate no-trump curriculum after the numeric specialist is
stable. Add partner and defender specialists only after declarer performance
has passed its gate; their results are separate benchmarks, not training
signal for the declarer specialist.

Required eventual scenario coverage:

- Numeric contracts 7 through 13
- Sol, Ren sol, Bordlaegger, and Paskrig
- Declarer, partner, and defender roles
- Rotating dealer and fixed held-out seeds
- Conservative, balanced, aggressive, and random legal opponents

Required logged fields per episode:

- seed, rules version, policy version, scenario id
- contract, declarer, partner, seat role
- hand strength and estimated tricks for analysis only
- tricks per seat, team tricks, settlement, completion
- illegal action count and decision count

Exit gate:

- No illegal actions or incomplete games
- Checkpoint resume passes
- A1 held-out declarer-team settlement matches or beats the fixed rules
  card-play baseline for contracts 7 through 9
- Declarer success and settlement improve over training windows on two
  independent seed sets
- No contract is promoted to the next curriculum stage solely because overall
	success increased through defender episodes
- Results are reported by contract and seat role on two independent seed sets

## Phase B: counterfactual contract evaluation

For the same deal and opponent policies, evaluate legal alternatives such as
pass, 7, 8, and 9. Keep the deal, fixed card-play policy, declaration policy,
and opponent seeds identical. Store one row per candidate action with the final
settlement and trick outcome.

This evaluator is an analysis tool first. It does not change the official
training reward.

Required outputs:

- candidate action and expected settlement
- actual tricks and contract success
- overbid and underbid classification
- hand strength and estimated tricks
- comparison with the policy's chosen action

## Phase C: legacy and snapshot opponents

Implement a compatibility adapter for the old `balanced_policy.pt` using its
138-feature encoder. The adapter is frozen and may only be used as an opponent.
It must never be loaded into the 584-feature policy. Add newer checkpoints and
self-play snapshots only after the legacy match is reproducible.

## Phase D: bidding and declaration specialist

Freeze the Phase A card-play specialist in evaluation mode. Train bidding and
declaration separately against fixed rule opponents and the frozen card-play
specialist. Log bid calibration by hand strength, contract success, expected
tricks, overbid rate, underbid rate, and role.

Exit gate:

- Legal auctions and declarations
- Card-play specialist remains unchanged during bidding updates
- Counterfactual evaluator shows improved action selection on held-out deals
- Payment improves over the rule bidding baseline without a reward hack

## Phase E: integrated agent and population

Compose the specialists through the phase-aware controller. Benchmark against:

- Conservative rule policy
- Balanced rule policy
- Aggressive rule policy
- Random legal policy
- Frozen legacy `balanced_policy.pt`
- Frozen newer checkpoints
- Self-play snapshots, when available

Use identical held-out seeds, seat rotation, confidence intervals where
practical, and a machine-readable report. Joint fine-tuning is optional and
comes only after the integrated baseline passes.

## Training commands and ownership

The user launches substantive training. Every command must name:

- A new checkpoint path for the active phase
- Metrics and decision paths
- Seed and held-out seed set
- CUDA device and safety limits
- Resume behavior

Never resume a checkpoint from another observation or action-space version.
Never start Phase D while the Phase A exit gate is unchecked.
