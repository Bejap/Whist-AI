# Whist AI redesign

**Start her:** [Agentoverblik](AGENTOVERBLIK.md) samler det aktuelle projekt,
bekræftede og åbne regler, modeller, checkpoints, drift og kendte afvigelser.
De nummererede noter nedenfor bevarer plan og historik.

**Ny beslutning:** Brugerens plan for tre modeller og de nye mål er beskrevet i
[11-three-model-plan-da.md](11-three-model-plan-da.md). Den erstatter de ældre
afsnit nedenfor, hvor de foreslår én fælles kortspiller.

Det afgrænsede meldemodel- og rewardforsøg, som brugeren udtrykkeligt har bedt
om før de ældre fasegates, er beskrevet i [12-bidder-pilot-da.md](12-bidder-pilot-da.md).
Det er et separat forsøg og ikke en påstand om, at fasegates er bestået.
Opfølgningen om paskollaps og makkerkort er dokumenteret i
[13-bidder-diagnosis-da.md](13-bidder-diagnosis-da.md).
Seneste status for videre-træning og de korte sikkerhedstests er i
[14-bidder-finetune-status-da.md](14-bidder-finetune-status-da.md); den
erstatter ældre forslag til et længere meldeforløb.
Den gamle kommandos gyldighed og status for den nye liga fremgår af
[15-bidder-league-da.md](15-bidder-league-da.md).

This directory defines the new build in phases. The old training branch remains available as a historical baseline; this branch starts with design and verification before expensive training.

[Revision og sikker genoptagelse](16-review-da.md) beskriver rettelser efter
`cae0820`, herunder Bordlægger, holdout og afslutningen ved 18.917 spil.
[Opfølgning på meldeligaen](17-bidder-followup-da.md) beskriver den
balancerede modstanderplan, kortspilskontrollen, den nye holdout og
næste afgrænsede forsøg.
[Træningsstart](18-training-start-da.md) har separate kommandoer til melder
og talkortspiller, fælles kørselslås og vejledning til stop og resume.

## Phase order

1. [Vision and scope](01-vision-and-scope.md)
2. [Rules and game specification](02-rules-and-game-specification.md)
3. [Simulator and interfaces](03-simulator-and-interfaces.md)
4. [Data and baselines](04-data-and-baselines.md)
5. [Specialist learning](05-specialist-learning.md)
6. [Bidding and declaration](06-bidding-and-declaration.md)
7. [Full-game integration](07-full-game-integration.md)
8. [Evaluation and deployment](08-evaluation-and-deployment.md)
9. [Training plan and phase gates](09-training-plan.md)

A phase is complete only when its exit criteria and tests pass. Training is not considered progress by itself; a checkpoint must beat a fixed baseline on a held-out evaluation with reproducible seeds.

The execution order for model training is locked in
[09-training-plan.md](09-training-plan.md): card-play specialist first,
counterfactual evaluation and legacy opponents next, bidding/declaration after
that, and full integration last.

## Core architecture

The target is a phase-separated controller:

- The rules engine is deterministic and owns legality, hidden information, trick flow, and settlement.
- A bidding specialist selects a contract or pass.
- A declaration specialist selects trump and partner suit.
- A card-play specialist selects legal cards.
- The controller routes observations and action masks by phase.
- Evaluation compares the complete system against fixed rule and historical opponents.

The first implementation should use one shared card-play policy across roles, then compare that against role-specific policies only after the shared baseline is trustworthy.

## Working agreement

- Keep old checkpoints and generated results as historical artifacts until the new system has a replacement benchmark.
- Make every environment change with a focused regression test.
- Keep training and evaluation commands separate.
- Use CPU opponent inference by default to limit system RAM and GPU contention.
- Record configuration, code revision, seed, opponent set, and checkpoint path for every evaluation.
