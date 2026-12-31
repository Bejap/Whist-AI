# Opfølgning på Astra: meldeliga og holdout

## Status og bevarelse

Arbejdet er lavet i `redesign-work` på `codex/esmakker-training-safety`
med udgangspunkt i en ren arbejdsmappe ved `f92e9ef`. Ingen træning var aktiv.
Astras fire commits findes i den faktiske branch:

- `37582f1`: [simulatoren](../whist_ai/simulator.py) skjuler Bordlæggerens hånd
  indtil åbningskortet er spillet; [testene](../tests/test_simulator.py)
  kontrollerer begge sider af grænsen.
- `1516037`: [holdout](../training/holdout.py) reserverer kortscenariernes
  64-seed-blokke. Nye resultatfelter skelner kontraktsucces fra spillerens
  udfald, og tvunget første pas fra andre valg.
- `9aa9051`: [checkpointpubliceringen](../whist_ai/model.py) og de historiske
  [trænere](../training/train.py) beskytter eksisterende mål og kræver en
  kompatibel, eksplicit genoptagelse. Regressionstestene er bevaret.
- `f92e9ef`: [Astras notat](16-review-da.md) indeholder den historiske
  genafspilning og kommandoen til oprindelig genoptagelse.

Checkpointet ved spil 18.917 er uændret. SHA-256 før og efter evaluering:
`7eb6edcaea10952a826357ae0a4a1913c426cc10066e1041022ad201acae009a`.
Den rene worktree `E:\Whist-League-Resume-cae0820` ved `cae0820` matcher
checkpointets kodehash. Kildehash, optimizer, RNG, 5.287 vundne auktioner
og selvkopi fra 15.000 er kontrolleret igen uden træning. Brug kun
[den oprindelige resume-kommando](16-review-da.md#afsluttet-kørsel-genoptagelse-uden-at-blande-versioner)
til eksakt fortsættelse. Den nye kode afviser eksakt resume fra den gamle
kørsel. Gamle v4-vægte kan stadig indlæses til evaluering eller som
`--init-from` til et nyt forsøg med ny optimizer; det er ikke genoptagelse.

## Rettelser i denne arbejdsmappe

- **Historiske modstandere:** Før mødte sæde 0/2 kun 27.193 og sæde 1/3 kun
  50.030. [Træneren](../training/finetune_bidder.py) permuterer nu listen
  separat pr. sæde og blok med et lokalt, deterministisk seed. Hver fuld
  blok på fire gange antallet af versioner har præcis én forekomst af hvert
  sæde/modstander-par. En afbrudt blok kan være ubalanceret. Valget afhænger
  ikke af kort, reward eller global RNG. Selve bordplaceringen permuteres
  stadig separat. Manifestet registrerer tidsplanversionen. Direkte
  sammenligning af gamle og nye træningskurver ændrer derfor også
  modstanderfordelingen, ikke kun kortspillet.
- **Kortspil:** Standard `--card-mode mixed` bevarer 70/30 for den lærende
  melder, når den vinder. `--card-mode tactical` bruger taktik på alle fire
  pladser, også når læreren vinder, og må ikke modtage et kortcheckpoint.
  Manifest, episode-CSV og checkpointkonfiguration identificerer metoden.
  Resume med ændret kortmode afvises. I evalueringen bruger mixed en fælles
  70/30-tildeling pr. givning, ikke pr. politikafhængig tæller for vundne
  auktioner. Så kan samme auktion sammenlignes på tværs af kortmode.
- **Evaluering:** [Evaluatoren](../training/evaluate_finetuned_bidder.py)
  kan tage gentagne `--seed`, afviser overlappende blokke og rapporterer
  hver blok og det samlede resultat. Første kandidat er den ekstra
  parrede reference, udover taktisk. Rapporten tæller frivillige og tvungne
  første pas, genmeldinger, rolle, egne høje kontrakter og alenespil.
- **Arv:** Selv uden kortmodel i all-tactical er den kendte korttræning
  reserveret, fordi den indgik i den oprindelige meldemodels pilot. De
  kendte ældre områder er 200 pilotspil fra 1.200.000.000, 600
  imitationsgivninger fra 1.450.000.000, korttræningens 64-seed-blokke
  fra 230.001 og de konkrete meldekørsler i kilde- og checkpointmetadata.
  Nye [v3-overførsler](../training/migrate_rule3_seven.py) og ældre
  [regel-](../training/migrate_rules_v2.py) og
  [observationsoverførsler](../training/migrate_observation_v4.py)
  bevarer de træningsområder, som kildefilen faktisk oplyser.
  Gamle filer kan mangle forhistorie. Seedkontrollen registrerer ikke
  tidligere evalueringer eller identiske hænder fra ukendte kilder og
  reserverer hele kortblokke inklusive ubrugte forsøg. Nye evalueringer
  skal stadig bruge nye frø efter modelvalg.

Ingen spilleregler eller rewardformler er ændret.

## Diagnose: høje kontrakter og genmeldinger

Genlæsning af 18.917 loggede træningsspil bekræfter Astras tal. Rækkerne
kommer fra skiftende, samplende politikker og er ikke holdout. En genmelding
er her melderens anden eller senere **tal**melding i samme auktion; den
kræver, at en anden har budt over. Tabellen grupperer egne slutkontrakter.

| Kontrakt | Uden genmelding, hjemme / antal | Med genmelding, hjemme / antal | Gns. reward med genmelding |
|---|---:|---:|---:|
| 9 | 458/754 | 4/13 | −16,23 |
| 10 | 73/201 | 38/109 | −18,79 |
| 11 | 1/19 | 3/27 | −42,37 |
| 12 | 1/27 | 3/32 | −64,91 |
| 13 | 0/36 | 4/114 | −84,00 |

Imitation bruger spillerperspektiv og lovlige masker i
[hele lærerauktioner](../training/bidder_investigation.py), men den
[konservative lærer](../training/bidder_candidates.py) foreslår aldrig over 10.
Det giver ingen direkte efterligningstargets for 11–13.
[PPO](../training/train.py) anvender samme lovlige maske ved handling og
opdatering, et fast rollout-advantage i ligaen og slutreward ud fra spillerens
faktiske rolle. En lovlig genmelding 7 → efter andres 10 → 13 er regressionstestet.
Jeg fandt ingen fejl i lovligheden eller en reward med forkert fortegn for
disse handlinger. Der er ikke indført et kunstigt loft. Ved tvunget pas
har policy-valget ingen alternativ handling; værdihovedet lærer stadig af
resultatet. Gamle loggede første pas kan ikke alle opdeles i frivillige og
tvungne, da det felt manglede.

**Hypoteser, ikke påviste årsager:** Få høje imitationseksempler, høj
varians ved opdatering pr. spil, samme slutreward til alle egne
meldebeslutninger, og forskelle i holdets kortspil efter en vundet auktion
kan hver bidrage. Forsvar kan også give gevinst, når andre byder for højt.
Tab på genmeldinger viser ikke, at pas ville have været bedre på de samme
hænder. En separat batchtest kan holde rollout-politikken fast i f.eks.
32 spil, bruge samme reward og faste gamle værdier, og sammenligne mod
én-spils-PPO på fælles træningsseeds og ny holdout. Log antal optimizertrin,
rebids, outcome-varians og episodeantal; gem ufærdig batch og RNG eller
afvis resume uden dem. Der er ikke indført batch-PPO for meldemodellen.

## Ny parret evaluering, CPU

Alle fem frosne kandidater (imitation, 5.000, 10.000, 15.000 og 18.917)
samt taktisk baseline spillede 96 givninger fra hvert af seed 2.074.100.000
og 2.074.200.000. De samme 192 givninger blev genbrugt på alle tre
modstanderpaneler og begge kortmetoder; der er **ikke** 576 uafhængige
givninger. Panelerne havde tre ens meldere: konservativ taktisk, historisk
27.193 eller historisk 50.030. Kortmode ændrede ikke en eneste auktion i
denne parring. Tidsforbruget fra manifest til graf var ca. 23 sekunder
pr. kortmode; evalueret med én CPU-tråd og skjult CUDA. Standardgrænser
var 80 % RAM, 80 °C og 90 % VRAM.

Gennemsnitlig forsøgsreward på de 192 givninger pr. panel, med alle fire
kortspillere taktiske:

| Panel | Taktisk melder | Imitation | 5.000 | 10.000 | 15.000 | 18.917 |
|---|---:|---:|---:|---:|---:|---:|
| Taktisk | −0,32 | −0,55 | +0,06 | −0,12 | −0,29 | −0,88 |
| 27.193 | +8,51 | +8,38 | +3,93 | +3,32 | +5,82 | +3,17 |
| 50.030 | +5,49 | +5,28 | +1,71 | +1,16 | +1,91 | +1,02 |

18.917 minus imitation, parret med omtrentligt 95 %-interval:

| Panel | Taktiske kort | Mixed | Mixed minus taktiske kort, kun 18.917 |
|---|---:|---:|---:|
| Taktisk | −0,33 [−1,73; +1,06] | −0,62 [−2,09; +0,85] | −0,32 [−0,86; +0,21] |
| 27.193 | −5,20 [−8,27; −2,14] | −5,92 [−9,06; −2,78] | −0,52 [−1,22; +0,17] |
| 50.030 | −4,27 [−6,62; −1,92] | −4,84 [−7,33; −2,35] | −0,39 [−1,02; +0,25] |

18.917 havde henholdsvis 101, 130 og 129 frivillige første pas (ingen
tvungne ved første valg), og 0, 10 og 8 spil med genmelding. Med taktiske
kort var 59/86, 23/41, 22/43 egne kontrakter hjemme. For egne 10–13
var der 0, 9 og 11 spil med 0, 4 og 5 hjemme. Ingen egne alenespil.
Der var kun ni paskrige mod taktisk melder og ingen i de øvrige paneler.
Det er små delgrupper. Intervallerne gælder parrede forskelle på disse
givninger, ikke variation over trænede seeds, mennesker, andre
modstanderpaneler eller flere samtidige sammenligninger. Data taler imod
at bruge 18.917 som standardstart. Kortmodeforskellene inkluderer nul
og viser ikke, hvilken træningsmetode der giver en bedre fremtidig model.

Output ligger separat i `E:\Whist-Bidder-League-20261231-01\review-17-tactical`
og `review-17-mixed`: `manifest.json`, `metrics.csv`, `summary.csv`,
`paired.csv`, `graphs/comparison.png`. For en større gentagelse, brug
nye seedblokke og nye outputmapper. Eksempel: 512 givninger pr. blok.
Holdout stopper ved ressourcegrænserne.

```powershell
Set-Location 'C:\Users\Bejap\Desktop\Whist-AI-main\redesign-work'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$root = 'E:\Whist-Bidder-League-20261231-01'
$src = Join-Path $root 'sources-v4'
$snapshots = Join-Path $root 'training-20261231-010736\checkpoints'
$py = '.\.venv-cuda\Scripts\python.exe'
$candidates = @('--bidder', "$src\imitation.pt")
foreach ($episode in 5000,10000,15000,18917) {
    $files = @(Get-ChildItem -LiteralPath $snapshots -Filter ('episode_{0:000000000}_*.pt' -f $episode))
    if ($files.Count -ne 1) { throw "Uventet antal checkpoints ved $episode" }
    $candidates += @('--bidder', $files[0].FullName)
}
$common = $candidates + @('--opponent', "$src\historical-27193.pt", '--opponent',
    "$src\historical-50030.pt", '--seed', '2075100000', '--seed', '2075200000', '--episodes', '512')
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
& $py -B -u -m training.evaluate_finetuned_bidder @common --card-mode tactical --out "$root\bigger-tactical-$stamp"
if ($LASTEXITCODE -ne 0) { throw 'Taktisk holdout blev ikke gennemført' }
& $py -B -u -m training.evaluate_finetuned_bidder @common --card-mode mixed --card-checkpoint "$src\card-3046656.pt" --out "$root\bigger-mixed-$stamp"
```

## Kortspil og næste træningsforsøg

[Scenarierne](../training/scenarios.py) og
[scenarier på kontrakt og rolle](../training/general_scenarios.py) bruger
motorens v4-deklaration: 7 uden trumf, lovligt es-/kongekald og lovlige
kort. Deres tomme auktionshistorik er bevidst, fordi de starter på en fast
kontrakt. Det er ikke en realistisk auktion, men ingen falsk historik er
indkodet. Den aktuelle meldeevaluering gennemfører derimod en virkelig,
lovligt maskeret melderunde. Styrken for det frosne kortcheckpoint på 7
uden trumf er stadig ikke isoleret målt. En senere korttest kan køre
samme v4-givninger både med fast kontrakt og med en faktisk lovlig
auktion; sammenlign efter kontrakt og rolle. Opdigt ikke meldinger for
at matche en kunstigt fastsat kontrakt.

[Sologennemspilningen](../training/solo_call_diagnostic.py) kan allerede
holde den samme konstruerede kontrakt-10-hånd, skjulte kort og kortpolitik
konstant ved eget kontra eksternt kald. En opfølgning bør inkludere flere
offentligt tilladte kald på de samme hænder (og særskilt 7 uden trumf),
splitte efter styrke og rapportere parret reward og stik. Paskrig kan få
en særskilt test med fast paskrig, ellers med dokumenteret alle-pas-panel.
Rapportér den adskilt fra naturligt opståede paskrige; den ændrer fordelingen
og må ikke blandes ukritisk ind i gennemsnitsreward. Ingen rewardændring
eller omlægning af korttræning følger af disse forslag.

**Anbefaling (ikke startet):** Start fra imitation. Sammenlign to lige
store arme med samme træningsseed og den nye, balancerede modstanderplan.
Brug all-tactical som kontrol, men behold mixed som standard indtil et
træningsforsøg dokumenterer et bedre valg. Første trin er 3.000 spil pr.
arm, én arm ad gangen, højst 480 sekunder pr. arm, ca. 3–5 minutter pr.
arm ved ca. 11–15 spil/s som i den tidligere CPU-kørsel. Gentag begge
med et nyt fælles seed før en generel konklusion. Brug nye holdout-frø
efter valg af en kandidat; de 192 ovenfor er nu diagnosedata.

Nedenfor er kun planen. CPU; CUDA skjules. Ressourcegrænser: 80 % RAM,
80 °C, 90 % VRAM. Undgå samtidig træning. Hver arm får egne checkpoints
under `checkpoints/`, `metrics.csv` og `graphs/bidding.png`; grafen
opdateres så længe der er margin. Stop med Ctrl+C eller STOP-fil i
kørselsmappen.

```powershell
Set-Location 'C:\Users\Bejap\Desktop\Whist-AI-main\redesign-work'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$root = 'E:\Whist-Bidder-League-20261231-01'
$src = Join-Path $root 'sources-v4'
$py = '.\.venv-cuda\Scripts\python.exe'
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$common = @('--init-from', "$src\imitation.pt", '--opponent', "$src\historical-27193.pt",
    '--opponent', "$src\historical-50030.pt", '--seed', '2076100000', '--episodes', '3000',
    '--max-seconds', '480', '--freeze-every', '1000', '--graph-seconds', '60', '--checkpoint-seconds', '1600',
    '--memory-limit', '80', '--gpu-temperature-limit', '80', '--gpu-memory-limit', '90')
& $py -B -u -m training.finetune_bidder @common --card-mode tactical --run-dir "$root\ab-tactical-$stamp"
if ($LASTEXITCODE -ne 0) { throw 'Kontrolarmen fejlede' }
# Kontrollér at kontrolarmen nåede samme planlagte budget, før du sammenligner.
& $py -B -u -m training.finetune_bidder @common --card-mode mixed --card-checkpoint "$src\card-3046656.pt" --run-dir "$root\ab-mixed-$stamp"
```

Tests: `python -B -m tests.run_cpu` kørte 134 tests, én CUDA-test
sprunget over. Den nye testsuite tester fast sædebalance, reproduktion,
lovlig genmelding, taktisk konfiguration uden kortmodel, modebeskyttet
resume og holdout herunder overlappende seedblokke. Ingen ældre output
blev overskrevet. Der er ikke lavet commit, push eller ny træningskørsel.
