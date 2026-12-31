# Whist-AI: agentoverblik

Dette er indgangen til feature-branchen `codex/esmakker-training-safety`.
Gennemgangen bygger på kode ved `7f704e0`, tidligere forsøgsnotater og en
skrivebeskyttet aflæsning af lokale kørsler 31. december 2026. Repoets
arbejdsaftaler står i [AGENTS.md](../AGENTS.md). Det primære Python-projekt er
`redesign-work`; bland det ikke sammen med prototypen i mappen ovenover eller
den ældre v3-worktree på E:.

## 1. Regler og hvad motoren gør

**Bekræftet direkte af brugeren:**

- **Auktion:** Rækkefølgen er 7, 8, Sol, 9, 10, Ren Sol, 11, 12,
  Bordlægger, 13. Pas er endeligt i melderunden, og fire pas giver paskrig.
  Spilleren efter giveren melder først og spiller første kort.
- **7 og makkerkald:** Ingen er tvunget til at melde 7. Hvis 7 vinder,
  spilles den uden trumf. Melderen kalder et es, eller en konge hvis
  melderen har alle fire esser. Melderen må kalde et kort på egen hånd
  og spiller da alene mod tre.
- **8–13 og skjult makker:** Melderen vælger trumf og må ikke kalde et
  kort i trumffarven. Det kaldte kort er offentligt. Ejeren bliver først
  offentlig, når kortet spilles, også ved eget kald.
- **Stikspil:** Følg farven, hvis du kan; ellers må du spille ethvert
  kort. Højeste trumf vinder, ellers højeste kort i udspilsfarven.
- **Nulspil:** Sol tillader ét stik; Ren Sol og Bordlægger ingen.
  Spillet stopper efter det stik, der gør kontrakten tabt. Es er lavest
  i Sol, Ren Sol, Bordlægger og paskrig og højest i talkontrakter.
- **Bordlægger:** Hånden vises for alle **straks efter rundens første
  udspil**, uanset hvem der spiller ud, og før næste spiller vælger sit
  kort. Programmet viser den for tidligt.

**Kontrol mod koden:** [Motoren](../whist_ai/engine.py) tillader pas og lader
7 springe trumfvalget over. Ved 7 er alle fire farver lovlige til makkerkald.
Motoren vælger rang efter melderens esser og accepterer også melderen som
ejer af kaldet. Faste kortscenarier afviser trumf på 7.
[Motortestene](../tests/test_engine.py) og [meldetestene](../tests/test_bidder_game.py)
dækker de forløb. En ældre models evne til at træffe lovlige valg under v4
er ikke bevis for, at den er stærk i 7 uden trumf.

**Kodens adfærd nedenfor er ikke i sig selv en regelbekræftelse.**
Tabellen forklarer også detaljer, som ikke blev bekræftet særskilt.
Se listen over åbne detaljer nederst.

| Emne | Det gør programmet |
|---|---|
| Givning og auktion | Fire spillere får 13 kort hver. Spilleren efter giveren melder først. Både melderunden og kortspillet går frem gennem sæderne i rækkefølge. |
| Meldingernes rang | 7, 8, Sol, 9, 10, Ren Sol, 11, 12, Bordlægger, 13. En ny melding skal være højere. Pas er endeligt i auktionen. Fire pas giver paskrig; ved en melding og tre passerede spillere vinder den højeste melding. |
| Talkontrakt | Melderholdet skal nå det meldte antal stik. Ved 8–13 vælges trumf før makkerkort, og motoren forbyder makkerkald i trumffarven. Også her anvender motoren es, konge ved fire esser og mulighed for eget kald. |
| Stik | Spilleren efter giveren spiller først ud; derefter spiller stikvinderen ud. Man følger udspilsfarven, hvis man kan; ellers er ethvert kort lovligt. Højeste trumf vinder, ellers højeste kort i udspilsfarven. |
| Nulspil og paskrig | Ingen trumf eller makker. Es er lavest; i talkontrakter er det højest. Sol tillader ét stik, Ren Sol og Bordlægger nul. De stopper efter et fuldt, tabsgivende stik. Paskrig spiller alle 13 stik; færrest stik vinder, og delte vindere er mulige. |

### Synlig information

[Spilstyringen](../whist_ai/simulator.py) leverer et spillerperspektiv, ikke
hele givningen. Spilleren får egen hånd, offentlige meldinger og deres
rækkefølge, giver, melder, kontrakt, trumf og kaldt kort, spillede kort med
ejere, stik og konstaterede manglende farver fra færdige stik. I Bordlægger
viser programmet hele melderens hånd fra kortspillets start og derefter de
resterende kort. Det strider mod brugerens afklaring: første spiller får
for meget at vide, når udspilleren ikke selv er Bordlægger-melder.
Spillerens position, egne kort og legale valg er modellens grundlag;
scenariebyggerens indblik i hele givningen sendes ikke til modellen.

Motoren kender makkeren til holdopgørelsen. Programmet viser først sædet
offentligt, når det kaldte kort ligger i aktuelt eller tidligere stik.
Ejeren kan selv udlede rollen fra hånden; det gælder også melderen ved
eget kald. Det er programmets informationsgrænse, som er testet i
[spilstyringstestene](../tests/test_simulator.py) og
[observationstestene](../tests/test_observation_v5.py). Brugeren har
bekræftet denne timing for offentliggørelse af makkeren.

### Point og forsøgsbelønning

Efter brugerens ønske dækker denne gennemgang kun forsøgsbelønning,
ikke en officiel pointtabel. Skeln mellem:

- [Motorens forsøgsreward](../whist_ai/rewards.py): Talkontrakter giver ved
  succes `melding − 7 + holdstik − 6`. Ved tab gives `−(melding − 7) − 2 × bet`,
  med yderligere minus seks for 13. Sol, Ren Sol og Bordlægger bruger
  henholdsvis plus 4/minus 6, plus 8/minus 12 og plus 12/minus 18 for
  melderen. Paskrig belønner en spiller med færrest stik med forskellen
  mellem flest og færrest; andre får minus to gange deres overskud over
  minimum. Disse belønninger er ikke generelt nulsum.
- [Talkortspillerens holdstikmål](../training/general_scenarios.py): Egne
  holdstik minus 6,5. Syv egne holdstik og opfyldt kontrakt er forskellige
  målepunkter.
- [Meldeligaens forsøgsreward](../training/bidder_objective.py): Parvise
  overførsler med grundsats `2 × (melding − 6)`. Succes giver grundsats og
  overstik. Første bet koster 1,75 gange satsen; hvert ekstra bet yderligere
  en halv sats. En solomelder har tre overførsler, normalt to pr. spiller
  på melderholdet. Der er intet særgebyr for at passe. Paskrig bruger
  motorens reward, ganget med den valgte forsøgsskala (aktuelt én).

## 2. Modeller og hvem der spiller

[PolicyNetwork og checkpointlæser](../whist_ai/model.py): PyTorch-net med
fælles krop, separate hoveder for melding, trumf, makkersuit og kort og
ét værdihoved. Versionsnumre: regler 4, observation 5, handlinger 1.
Modellen maskerer ulovlige handlinger, før den sampler eller vælger det
mest sandsynlige valg. [Motoren](../whist_ai/engine.py) og ligaens
[politikadapter](../training/bidder_game.py) afviser ulovlige handlinger.
Et hoved i arkitekturen er ikke bevis for, at det er trænet.

- **Talkortspiller:** [Scenarierne](../training/general_scenarios.py)
  starter på fast kontrakt, roterer mellem melder, makker og forsvarer og
  kan vælge mere egnede hænder uden at ændre, hvad der er lovligt.
  [Batched PPO](../training/train_batched.py) samler flere samtidige
  scenarier i inferens- og træningsbatch. Én plads lærer. Den konkrete
  3.046.656-episoders kørsel brugte CUDA, eget holds stikmål,
  egnethedsudvalg og blandet regelbaseret/taktisk modstand, ikke selvspil.
  Fast kontrakt betyder tom meldehistorik, selv om input kan rumme den.
- **Nulspilskortspiller:** Nulspil og paskrig kan trænes som særskilt
  kontraktfamilie med henholdsvis melder/forsvarer og individuel spiller.
  [Korttræneren](../training/train_declarer_cardplay.py) indeholder også
  ældre specialforsøg med efterligning, coaching og fastfrosne kortligaer.
  [Routerne](../whist_ai/policies.py) kan i evaluering vælge enten specialisten
  kun for nulmelderen eller for hele nulspilsfamilien inklusiv paskrig.
  Det er ikke standardruten i den aktuelle meldetræning.
- **Meldemodel:** [Meldeligaen](../training/finetune_bidder.py) starter fra
  en imitationsmodel og kører maskeret PPO pr. spil. Kun én plads og
  modellens krop, meldehoved og værdihoved opdateres. Den ser pas og 7–13,
  ikke Sol, Ren Sol eller Bordlægger som meldevalg. Modstanderne er én
  konservativ taktisk melder, én roterende fortidig model og én fast kopi
  af den lærende model, som udskiftes efter et bestemt antal spil. Dette
  er selvspil mod snapshots, ikke fire samtidigt lærende pladser.
- **Deklaration og kort i meldeligaen:** Trumf og kald styres af
  [taktiske deklarationspolitikker](../training/bidder_candidates.py), også
  når den lærende vinder. Kun den lærende vinderplads kan bruge den
  fastfrosne talkortmodel, tre af hver ti vundne auktioner. I de andre
  syv, på alle andre pladser og ved paskrig bruges taktiske kortspillere.
  Kortmodellerne opdateres ikke. Holdout bruger parret tildeling pr.
  givning; den observerede andel blandt vundne auktioner kan afvige.

**Implementeret:** Spilmotor, simulering og hjælpetest, særskilte
korttrænere, forsøgsvis numerisk meldeliga, evaluering og checkpointdrift.
**Ikke etableret:** En færdig, dokumenteret stærkere tre-modelspiller til
hele spillet; trænet trumfvalg, trænet makkerkald, lærte nulmeldinger i den
aktuelle liga eller verificeret officiel afregning. Se
[tre-modelplanen](11-three-model-plan-da.md) og [seneste liganotat](15-bidder-league-da.md);
undgå at starte efter gamle kommandoer i [faseoverdragelsen](10-training-handoff.md).

## 3. Checkpoints, drift og evaluering

De faktiske filer er lokale og ikke versionsstyrede. På denne maskine:

- `E:\Whist-Bidder-League-20261231-01\sources-v4` rummer
  `imitation.pt`, `historical-27193.pt`, `historical-50030.pt` og
  `card-3046656.pt`. Vægtene er [kopieret fra v3](../training/migrate_rule3_seven.py)
  med kildehash, ikke genoptaget med gammel optimizer eller RNG. Originale
  kortvægte findes i `E:\Whist-Numeric-GPU-20261229-02\checkpoints`.
  Den oprindelige træning havde trumf på 7. På rapporteret v3-holdout lå
  det endelige kortcheckpoint på ca. 6,13 egne stik mod taktikkens 6,63
  (4.200 parrede tilfælde, se `paired_numeric_two_seed_summary.csv` i
  `E:\Whist-Numeric-heldout-20261230-01`). Det dokumenterer ikke styrke på v4.
- Seneste v4-meldeprøve: 128 spil, bit-identiske vægte og optimizer ved
  kontinuerlig og 64 + 64 genoptaget træning. `holdout-2073200000` i samme
  E-mappe rummer 192 fælles givninger mod taktisk melder og to historiske
  paneler. Intet sikkert løft over baseline; få høje meldinger og solospil.
  Ældre nulspecialister og CSV'er er beskrevet i
  [kortspilsforsøgene](../experiments/AB_RESULTS_DA.md). De angivne
  3.000/10.000-specialistvægte fandtes ikke på deres dokumenterede
  checkpointstier under denne gennemgang; historiske CSV'er er bevaret.
- **Kørende ved statusaflæsning kl. 01.14 dansk tid:** Brugerens CPU-run
  `E:\Whist-Bidder-League-20261231-01\training-20261231-010736`,
  seed 2073400000, 5.754 afsluttede spil. Snapshot ved spil 5.000 og
  træningsgrafen fandtes; der blev ikke rørt ved processen eller dens filer.
  Grænserne var 30.000 spil eller én time, 80 % RAM, 80 °C og 90 % VRAM.
  Seneste loggede RAM i aflæsningen var 67,6 %. Dette er et øjebliksbillede,
  ikke en styrke- eller afslutningsstatus.

Læs `manifest.json`, `metrics.csv`, `graphs/bidding.png` og
`checkpoints/` i den aktive mappe. Ligaen forsøger at opdatere grafen
hvert minut i dette run, men udskyder ved for lav ressourcemargin.
Den logger pr. spil og gemmer ved start, ligaskift (5.000 spil her),
hver 50.000-spilsgrænse eller efter højst 1.600 sekunder som mål, samt ved
sikker afslutning. Kontrol sker mellem spil; det er ikke en realtidsgaranti.
[Grafvejledning](15-bidder-league-da.md#drift-og-næste-verifikation) viser
hvordan en eksisterende graf kan opdateres efter behov.

For ligaens genoptagelse bruges en ny outputmappe, samme kode og
træningskonfiguration, samme kildefiler og det valgte checkpoint.
Snapshot indeholder model, optimizer, RNG, frosset selvkopi, modstanderhash
og vundne auktioner til kortspillertildelingen. Ctrl+C eller filen `STOP`
beder om sikkert stop. Andre og ældre trænere har egne formater; brug ikke
denne regel som universel resume-vejledning.

[Evaluering af kort](../training/evaluate_general.py) sammenligner på samme
scenarie, sæde og kontrakt, opdelt efter rolle. [Evaluering af meldinger](../training/evaluate_finetuned_bidder.py)
bruger de samme givninger mod hvert modstanderpanel og logger meldevalg,
rolle, succes, reward og parrede forskelle. Forskellige mål og regelsæt
kan ikke sammenlignes direkte. Kodebasen har
[regelmotor-](../tests/test_engine.py), [spilstyrings-](../tests/test_simulator.py),
[reward-](../tests/test_rewards.py), [ligatrænings-](../tests/test_finetune_bidder.py)
og [batchtests](../tests/test_batched_training.py). Ved denne gennemgang
bestod 26 målrettede test af motor, spilstyring og reward. Der blev
ikke startet en træning.

## 4. Fejlmuligheder og forskelle at gennemgå

1. **Bordlæggerens hånd bliver synlig før udspillet.**
   [Spilstyringen](../whist_ai/simulator.py#L61) inkluderer hånden så snart
   spilfasen starter. [Den nuværende test](../tests/test_simulator.py#L9)
   forventer det allerede ved første kortvalg. Et skrivebeskyttet
   simulatoropslag viste alle 13 kort til en udspiller, der ikke var
   melder, før nogen havde spillet. Det er en konkret
   forskel fra brugerens bekræftede regel og kan påvirke kortvalg,
   træningsforløb og historiske evalueringer af Bordlægger. Den er ikke
   rettet i denne dokumentationsopgave.
2. **Overlapkontrollen i meldeevaluering er for snæver for kortdata.**
   [Evaluatoren](../training/evaluate_finetuned_bidder.py#L32) omsætter
   de historiske træningsdata til intervallet fra seed til seed plus
   antal spil. [Kortscenarierne](../training/general_scenarios.py#L46)
   bruger derimod seed plus 64 gange scenarieindekset plus forsøg.
   Eksempel: Kortepisoden 47.606 har faktisk seed 3.276.721 i
   `E:\Whist-Numeric-GPU-20261229-02\metrics.csv`, uden for
   evaluatorens lineære interval.
   Det gjorde ikke den rapporterede holdout med seed 2.073.200.000
   overlappende med disse kilder. Et andet seedvalg kan blive fejlagtigt godkendt.
3. **Motorens reward er ikke en bekræftet afregning.**
   [Motoren](../whist_ai/engine.py#L189) giver samme modsatte reward til
   hver modspiller: Ren Sol kan f.eks. give plus 8, minus 8, minus 8,
   minus 8. Paskrig er også udtrykkeligt ikke nulsum. Den numeriske
   meldeliga bruger derimod parvise, balancerede overførsler.
   [Regelspecifikationen](02-rules-and-game-specification.md) nævner
   nulsum i sit mål; dokumenterne bør ikke tolkes som en fælles pointtabel.
4. **Meldehistorik og regelversion er forskellige mellem træning og brug.**
   Den numeriske kortmodel er trænet på faste v3-kontrakter og har ikke
   valideret 7 uden trumf i sin historiske styrkeevaluering. Den kan
   gennemføre lovligt i v4; styrken er en åben test. Tom træningshistorik
   kan også give et fordelingsskift, når den møder faktiske auktioner.
5. **Taktisk kald begrænser, hvad vi lærer om alenespil.**
   Eget kald er lovligt. [Kaldheuristikken](../training/bidder_candidates.py)
   foretrækker normalt et eksternt kald; den bevidste soloheuristik
   kræver stærk trumf og udløses derfor ikke i 7 uden trumf.
   Manglende alenespil i en prøve er ikke tegn på, at eget kald er ulovligt.
6. **Ældre vejledninger, formater og filer er historiske.**
   [Fase 6](06-bidding-and-declaration.md) beskriver trænet deklaration,
   ikke den nuværende liga. Checkpoints er versionskontrollerede af
   læseren, ikke indchecket i Git. Brug manifestet og verificér, at
   hver refereret fil faktisk findes, før en ældre evaluering gentages.

## 5. Regelspørgsmål til ejeren

De stillede regelspørgsmål er besvaret, inklusiv timingen i Bordlægger
og essernes rang. Officiel afregning er uden for opgaven efter C3.
Følgende programdetaljer blev ikke forelagt særskilt og står åbne:

- Er kaldets es/konge- og alenesemantik i 8–13 helt den samme som ved 7?
- Er alle nulspil og paskrig altid uden trumf og makker, og kan flere
  spillere dele førstepladsen i paskrig?
- Anvender spillet altid fire spillere, 52 kort og 13 kort hver, og
  spiller stikvinderen altid ud til næste stik?
