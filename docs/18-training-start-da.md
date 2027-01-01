# Træningsstart: melder eller talkortspiller

Dette dokument er indgangen til de to anbefalede træningskommandoer på
`codex/esmakker-training-safety`. Du starter og stopper selv én model ad
gangen. Se [Astra-opfølgningen](17-bidder-followup-da.md) for forsøgsdata,
og [regeloverblikket](AGENTOVERBLIK.md) for brugerbekræftede regler.

## Kontrolleret og ændret

- **Melder:** Den lokale Astra-opfølgning er bevaret. Sæde og historisk
  modstander er balanceret i fulde blokke; planen kan reproduceres ud fra
  seed og spilnummer. `mixed` bevarer 70/30 for den lærende vinder af
  auktionen, mens `tactical` bruger taktik på alle pladser. Genmeldinger,
  tvungne første pas, roller, alenespil og paskrig er adskilt i målingerne.
  Den tidligere holdout dækkede kendt træningsarv og to adskilte seedblokke.
  Ingen kendt overlapkontrol kan afdække manglende historik i gamle filer.
  Evalueringen støtter imitation som start, ikke 18.917-checkpointet som
  bedre standard. Hverken alle-taktik eller batch-PPO er påvist som en
  bedre *træningsmetode* for melderen; batch-PPO er fortsat et forslag.
- **Kort:** [Batchtræneren](../training/train_batched.py) kører nu
  ressourcekontrol før og efter modelindlæsning. Den udskyder grafarbejde
  ved lille margin og beholder målinger og checkpoints. CSV skelner
  spillerens succes fra kontraktens succes; de eksisterende grafmål og
  reward er uændrede. Begge træningsindgange renderer i en separat
  proces, så et Matplotlib-nedbrud ikke afbryder træneren.
  `--graph-window` justerer kun figurens interval.
- **Kortevaluering:** [Evaluatoren](../training/evaluate_general.py) kan
  vælge kun talkontrakter med `--scenario-group numeric`. Den sammenligner
  på identisk hånd, sæde og øvrige spillere, måler egne holdstik,
  rollesucces og kontraktudfald særskilt og skriver parrede forskelle
  med omtrentlige 95 %-intervaller, når gruppen har flere givninger.
  Den reserverer 64-seed-blokke fra kendt træningsarv. Den kan ikke
  bruge gamle v3-resultater som evidens for styrke ved v4.
- **Regler:** 7 uden trumf og Bordlæggerens åbne hånd efter det første
  udspil var allerede rettet i motor og simulator. De maskede scenarier
  og tests bruger disse regler og kun det lovlige spillerperspektiv.
  Faste kortscenarier har med vilje ingen meldehistorik, ikke en opdigtet
  auktion. Træning med realistiske, lovlige auktioner bør testes som en
  separat metode mod det nuværende scenariedesign. Ingen spilleregler
  eller rewardformler er ændret.
- **Én kørsel:** Begge anbefalede indgange tager samme
  [OS-filbaserede lås](../training/run_guard.py) for den lokale bruger,
  på tværs af arbejdsmapper. På Windows er filen
  `%LOCALAPPDATA%\Whist-AI\training.lock`. Det er den åbne lås, ikke
  filens eksistens, der blokerer. Normal afslutning, afbrydelse, fejl og
  procesdød frigiver den; slet ikke filen. Kendte ældre Python-kommandoer
  detekteres også, hvis de allerede kører, men ældre, eksterne eller
  skjulte starter omgår låsen og må ikke startes parallelt. Det er ikke
  en lås på tværs af OS-brugere eller maskiner. Brug ikke almindelig
  unittest-discovery ved siden af en træning.

## Vælg én kommando

Kør først dette i PowerShell:

```powershell
Set-Location 'C:\Users\Bejap\Desktop\Whist-AI-main\redesign-work'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$py = '.\.venv-cuda\Scripts\python.exe'
$root = 'E:\Whist-Training-Ready-20261231'
$src = 'E:\Whist-Bidder-League-20261231-01\sources-v4'
```

**Meldemodel.** 3.000 spil eller 8 minutter. Starter fra imitation,
med to historiske meldere og en frosset selvkopi. Taktisk kortspil på alle
fire pladser er det valgte kontrolforsøg, ikke en ny standard. CPU;
stopgrænser 80 % RAM, 80 °C GPU og 90 % VRAM. Checkpoints:
`$run\checkpoints`; målinger: `$run\metrics.csv`; hovedgraf for
forsøgsreward og pas: `$run\graphs\bidding.png`.

```powershell
$run = Join-Path $root ('bidder-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $py -B -u -m training.finetune_bidder --init-from "$src\imitation.pt" --opponent "$src\historical-27193.pt" --opponent "$src\historical-50030.pt" --card-mode tactical --run-dir $run --seed 2076100000 --episodes 3000 --max-seconds 480 --freeze-every 1000 --graph-seconds 60 --checkpoint-seconds 1600 --memory-limit 80 --gpu-temperature-limit 80 --gpu-memory-limit 90
```

**Spillemodel til talkontrakter 7–13.** 5.000 spil eller 10 minutter.
Starter med nye v4-vægte; den gamle talkortmodel med trumf på 7
overskrives eller genoptages ikke. Der trænes i runder som melder, makker og
forsvarer mod faste taktiske spillere. Målet er egne holdstik minus 6,5.
Dette er ikke en træning af nulspilsspecialisten. CPU; stopgrænser
80 % RAM, 80 °C GPU og 90 % VRAM. Checkpoints: `$run\checkpoints`;
målinger: `$run\metrics.csv`; grafer: `$run\graphs\traening_egne_stik.png`
og `$run\graphs\traening_kontrakter.png`.

```powershell
$run = Join-Path $root ('cards-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $py -B -u -m training.train_batched --scenario-group numeric --device cpu --sampling uniform --opponents tactical --run-dir $run --seed 2077100000 --episodes 5000 --max-seconds 600 --cohort-size 16 --batch-episodes 32 --minibatch-size 256 --update-epochs 2 --graph-window 500 --graph-seconds 60 --checkpoint-seconds 1600 --memory-limit 80 --gpu-temperature-limit 80 --gpu-memory-limit 90
```

### Stop, genoptagelse og grafer

- **Cooldown for meldemodellen:** Under kørsel sættes træningen på pause
  ved 80 % RAM, 80 °C eller 90 % VRAM med kommandoens standardgrænser.
  Den gemmer et cooldown-checkpoint og fortsætter først under henholdsvis
  75 %, 70 °C og 85 %. En midlertidigt manglende GPU-måling udløser også
  pause. RAM tjekkes for hvert spil, GPU omtrent én gang i sekundet under
  aktiv træning. Pausen tæller med i tidsbudgettet, kan afbrydes med STOP
  eller Ctrl+C og overskriver ingen checkpoints. Før opstart skal der
  stadig være plads til at indlæse modellen. Korttrænerens vagter er uændrede.
- Tryk Ctrl+C, eller opret `STOP` fra en anden terminal i den aktuelle
  kørselsmappe. Vent på at processen afslutter. Melderen afslutter en
  sikker episode; korttræneren kan kassere den igangværende kohorte og
  gemme tidligere komplette spil. Ved afbrydelse midt i en opdatering
  bruges det seneste sikre checkpoint. Filen `STOP` skal blive i den
  gamle mappe; den nye mappe får ikke filen med.
- Genoptag med samme kommando, seed, modelkilder og andre
  træningsparametre, men en ny `--run-dir` og
  `--resume 'FULD_STI_TIL_CHECKPOINT.pt'`. `--episodes` er ekstra
  spil, og tidsbudgettet er nyt. Korttræneren gemmer også spil fra en
  endnu ikke anvendt PPO-batch, så de ikke går tabt. Hold samme
  kode, enhed og konfiguration ved eksakt fortsættelse.
- Meldetræneren kan i stedet finde et checkpoint automatisk: erstat
  `--resume 'FULD_STI_TIL_CHECKPOINT.pt'` med `--resume-latest 'RODMAPPE'`.
  Den søger rekursivt i undermapper med navnet `checkpoints`, kontrollerer
  konfiguration, versioner og tilstand og vælger det kompatible checkpoint
  med flest gennemførte spil. Ved samme antal vælges seneste filtid. Stien
  og spilnummeret vises før start og gemmes i manifestet. Ingen kompatibel
  fil giver fejl, ikke en ny træning fra bunden. Søg kun i mapper med
  checkpoints fra pålidelige kilder. Brug stadig en ny outputmappe.
  `--episodes` er fortsat antal **ekstra** spil, ikke et samlet slutmål;
  alternativt angiver `--target-episode 100000` et samlet mål uanset det
  valgte checkpoint. Er målet allerede nået, starter ingen ny træning.
  Automatisk søgning gælder her
  meldetræneren, ikke korttræneren.
- 18.917-checkpointet har en særskilt, [verificeret resume-vej](16-review-da.md)
  fra den historiske worktree. Brug ikke den nye meldekommando til det.
  Den nye melder kan bruge kompatible vægte til et nyt forsøg, men
  dens kodehash, modstandere og træningskonfiguration skal passe ved
  eksakt resume. V3-kortcheckpoints kan ikke genoptages som v4.
- Kørslen `bidder-20261231-125244` gemte
  `episode_000000553_final_error_20261231T115324750842Z.pt` efter en fejl
  under GPU-målingen. Den konkrete, tidligere kodehash er kompatibel med
  cooldown-opdateringen; øvrige træningsparametre skal stadig passe.
  Kontrollér eller brug den sti som `--resume` med `--episodes 2447`
  og en ny kørselsmappe for at nå det oprindelige mål på 3.000 spil.
- Begge trænere skriver CSV løbende og forsøger grafopdatering hvert
  minut i kommandoerne ovenfor, hvis der er ressourcemargin. Opfrisk
  efter stop med `& $py -B -m training.plot_training_timeline --bidder-metrics "$run\metrics.csv" --output-dir "$run\graphs"`
  for melderen eller `& $py -B -m training.plot_training_timeline --metrics "$run\metrics.csv" --output-dir "$run\graphs" --window 500`
  for talkortspilleren.
  Graferne viser træningsmålinger, ikke modstanderuafhængig spillestyrke.

### Vurder talkortspilleren efter træning

Brug nye seeds, en ny outputmappe og den afsluttede kørsels checkpoint.
Dette eksempel giver 100 givninger per kontrakt og rolle. Gentag med
et andet, adskilt seed før konklusion. Brug ikke disse givninger til træning.

```powershell
$checkpoint = Get-ChildItem (Join-Path $run 'checkpoints') -Filter '*_final_*.pt' | Sort-Object Name | Select-Object -Last 1 -ExpandProperty FullName
$evaluation = Join-Path $root ('card-eval-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $py -B -u -m training.evaluate_general --checkpoint $checkpoint --scenario-group numeric --baseline tactical --table-opponents tactical --episodes 2100 --seed 2078100000 --metrics "$evaluation\metrics.csv" --graph "$evaluation\graphs\comparison.png"
```

### Verificerede korte kørsler

De to anbefalede indgange blev kørt efter hinanden med skjult CUDA. Melderen
afsluttede 24 spil og genoptog til 32. Talkortspilleren afsluttede 25 spil
med ét pending PPO-spil og genoptog til 32, hvor batchen var tømt.
Korttrænerens nulspilsindgang gennemførte også syv scenarier.
Checkpoints, CSV'er og grafer findes i
`E:\Whist-Training-Ready-20261231\verification`. På 42 parrede, nye
v4-givninger skrev kortevalueringen både rolle-/kontraktresultater og
parret statistik. To givninger per rolle/kontrakt er kun en funktionsprøve,
ikke en styrkemåling. Det ældre 18.917-checkpoint matchede fortsat sin
tidligere SHA-256, og den gamle resume-worktree var uændret.

Den sikre CPU-testsuite blev registreret i 138 tilfælde: 137 bestod og
én GPU-test blev sprunget over. Den ene samlede testproces havde native
Windows-nedbrud forskellige steder; de samme moduler blev gennemført
i mindre, sekventielle processer med skjult CUDA. Det er ikke en
validering af CUDA-træning. De 15 målrettede melde- og graftests blev
desuden gentaget med succes efter den sidste grafændring.
