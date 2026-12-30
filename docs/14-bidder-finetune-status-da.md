# Kontrolleret videre-træning: kort forsøg

**Historisk dokument (regler v3).** Kommandoerne nedenfor beskriver den gamle
træner og kan ikke genoptage under regler v4. Se
[status for meldeligaen](15-bidder-league-da.md).

Status: En **kontrolleret længere prøve kan startes af brugeren**, men hverken
en styrkeforbedring eller stabilitet i fem timer er dokumenteret. Efter den
første diskprøve blev stoppet af RAM-vagten ved 80,5 %, faldt RAM igen, og de
korte prøver og E:-checkpunkttests nedenfor blev gennemført. Grænserne blev
ikke hævet. Førstevalg er den oprindelige imitationskandidat og standardreward
×1, ikke et udvalgt 100-spilscheckpoint; forskellene var for små til at
retfærdiggøre en rangering. En længere kørsel er et forsøg, som bør overvåges
og evalueres undervejs, ikke en dokumenteret bedre model.

## Design under forberedelse

`training.finetune_bidder` indlæser imitationskandidaten fra diagnosen som
vægte alene, med ny Adam-optimizer. Den lærer meldehoved, fælles netværkskrop
og værdihoved af afsluttet spilreward; den makkerbevidste taktiske policy
vælger fortsat både trumf og makkerkort. Modellen får kun lovlige observationer
og handlinger. Kortspilsmodellen er frosset og kører på CPU; 3 af 10
reproducerbart permuterede pladstildelinger bruger talkontraktmodellen, resten
taktik. Øvrige pladser bruger den faste taktiske kortspiller. Loggerne skelner
tildelt og faktisk kortspiller og anvender altid taktik i paskrig.

Modellens deklarationshoveder fryses, men den delte krop kan ændre deres
uddata. De er ikke trænet eller valideret som deklarationspolitik; ingen
styrkepåstand fremsættes for egne trumf- eller makkerkortvalg. Nulmeldinger
indgår ikke. Alle eksisterende modeller og resultater er bevaret.

Træneren logger standardreward, træningsreward, P(pas), faktisk
første valg, roller, kontrakter og kortspilstildeling pr. spil. En separat
evaluator sammenligner imitation, dens trænede kopier og den konservative
taktiske baseline på samme givninger. Den korte evaluering er gennemført på
300 nye givninger fra to testfrø.

## Reward og afgrænset følsomhedstest

Standardreward fra diagnosen er uændret. For `B=2*(melding-6)` giver hvert
modstanderpar `B+overstik` ved succes og `-(1,75*B + (bet-1)*0,5*B)` ved tab.
Melder alene har tre modstandere og får dermed tre overførsler; med makker
har hver på melderholdet to. Eksempelvis giver 10 præcis hjemme +24 alene,
mens én bet giver −42 alene. Det er **forsøgsreward**, ikke verificeret officiel
afregning. Et pas vurderes efter slutresultatet, ikke med en automatisk straf.

Den nye træner har en eksplicit `paskrig_scale` på 0,5, 1 eller 2, hvor 1 er
den eksisterende standard. Kun paskrigens terminalreward skaleres; talkontrakter
og valg påvirkes ikke af nogen generel passtraf. Skalaværdien indgår i
checkpointkonfigurationen og må ikke ændres ved resume. De to alternativer er
følsomhedsantagelser, ikke officielle takster.

Uden at starte ny træning blev de eksisterende 400 parrede diagnosticerede
spil fra commit `9a14ef3` genberegnet med de tre skalaer. Resultatet er rent
efterregnet: politikker, meldinger og kortspil er identiske og ændrer sig ikke
med skalaen. Det viser ikke, hvordan modellen ville lære med en anden skala.

| Fast politik | Paskrig ×0,5 | Standard ×1 | Paskrig ×2 |
| --- | ---: | ---: | ---: |
| Imitationskandidat | +0,944 | +0,830 | +0,603 |
| Konservativ taktisk baseline | +0,851 | +0,708 | +0,420 |
| Taktisk med forbedret makkerkort | −0,834 | −0,978 | −1,265 |

For imitationskandidat minus konservativ baseline var forskellen henholdsvis
+0,093 [−0,159; +0,344], +0,123 [−0,148; +0,393] og +0,183
[−0,150; +0,515]. Intervallerne er omtrentlige parrede 95 %-normalintervaller
for de samme 400 givninger; de dækker ikke usikkerhed over træningsfrø eller
ændret adfærd under træning. Data blev allerede brugt til den tidligere
diagnose og er ikke en ny, hidtil uset test af en videre-trænet kandidat.
Dette giver ikke grundlag for at vælge en ny rewardskala.

Nye maskinlæsbare rækker og figuren ligger separat i
`E:\Whist-Bidder-Finetune-20261230-01\historical_scale_verified`.

## Nye korte videre-træningsforsøg

Fra samme imitationsvægte blev tre uafhængige træningsfrø, 1600000000,
1610000000 og 1620000000, hver kørt i 100 spil ved hver af paskrigskalaerne
0,5, 1 og 2. Den parrede test anvendte 150 nye givninger fra hvert af frøene
2000000000 og 2010000000. Alle 11 politikker blev målt på de samme 300
givninger. Resultaterne her er deres reward under **standardskalaen ×1**:

| Policy | Reward | Faktisk første-pas | Gennemsnitlig P(pas) |
| --- | ---: | ---: | ---: |
| Imitationskandidat | +1,263 | 77,7 % | 0,780 |
| Konservativ taktisk baseline | +1,137 | 83,7 % | Ikke relevant |
| Videre-trænet, ×1, frø 1600000000 | +1,270 | 77,0 % | 0,776 |
| Videre-trænet, ×1, frø 1610000000 | +1,270 | 76,7 % | 0,766 |
| Videre-trænet, ×1, frø 1620000000 | +1,270 | 77,0 % | 0,775 |

Hver videre-trænet models parrede forskel fra imitation var +0,0067 med et
omtrentligt 95 %-interval [−0,0064; +0,0197]. Det giver ikke dokumentation
for forbedring. Imitation minus taktisk var +0,127 [−0,095; +0,348].
Intervallerne beskriver givningsvariation for konkrete modeller og dækker
ikke usikkerhed over imitationsfrø eller rewardvalg; de tre træningskopier
er ikke uafhængige testgivninger. 100 opdateringer er for lidt til at afgøre
langtidsstabilitet, men der ses ikke et nyt totalt paskollaps i denne prøve.

De tre skalagruppers gennemsnitlige P(pas) var 0,7730, 0,7724 og 0,7724 for
henholdsvis ×0,5, ×1 og ×2; alle havde +1,270 i gennemsnitlig standardreward.
Forskellene er her meget små og kan ikke fastlægge en langsigtet læringseffekt.
Ingen skalaændring er dokumenteret bedre end standard.

For 15–19 honnørpoint var der 28 givninger*; imitation passede 5/28* og havde
middel P(pas)=0,179, mens alle tre ×1-kopier også passede 5/28*. For 20+ var
der kun 3 givninger*. Ingen af de evaluerede modeller blev melder i 9–13 eller
spillede alene; effekten af høje meldinger og alenespil er derfor ikke målt.
I imitationsrækken var kontraktsucces 43/49* og hos den taktiske 33/38*.
`*` markerer grupper med under 100 eksempler. Det er ikke uafhængige estimater
af generel meldestyrke.

For hver politik blev kortmodellen tildelt 90/300 gange. Hos imitation og de
tre ×1-kopier blev den faktisk brugt 77 gange; 13 modeltildelinger endte i
paskrig og brugte taktik. På de ni træningskørsler var der 30 modeltildelinger
pr. 100 spil og 24–28 faktiske modelanvendelser. Samplede maksimumværdier i
disse træningsrækker var 65,6 % RAM, 57 °C og 5,96 % VRAM; disse er ikke
kontinuerte maksimumværdier.

Alle `trial_scale*_seed*` ligger under
`E:\Whist-Bidder-Finetune-20261230-01`; den parrede evaluering har `metrics.csv`,
`summary.csv`, `paired.csv` og `graphs/comparison.png` i undermappen
`heldout_300`; den supplerende graf `graphs/comparison_prob_na.png` markerer,
at den deterministiske taktiske baseline ikke har en P(pas). Felterne
`bid_policy`, `trump_policy` og `partner_policy` angiver
ansvaret. Der er ikke startet en lang kørsel.

## Checkpoints og teststatus

Koden tilstræber snapshots ved start, efter hver 50.000 episoder, senest efter
1.600 sekunder og ved normal afslutning, samt ved sikkert stop på en
ressourcegrænse. Checkpointet indeholder model, optimizer, konfiguration,
source- og kodehash samt Torch-, Python- og NumPy-tilfældighedstilstand.
Opdateringer og spil afsluttes før et sikkert snapshot; crash midt i et spil
kan kræve det forrige. Tids- og ressourcekontrollen er samplet, ikke et hårdt
realtidsloft. CPU bruges, og GPU-temperatur og VRAM kontrolleres også.

Den endelige version bestod 31 målrettede tests. På E: blev 8 spil fulgt af en
genoptagelse på 8 sammenlignet med 16 sammenhængende spil: model, optimizer,
konfiguration og RNG var identiske. Et faktisk tidsinterval på 0,1 sekund gav
periodiske snapshots, og STOP-filen gav `final_requested`. En *syntetisk*
checkpointkopi med tælleren sat til 49.999 udløste 50.000-grænse-snapshot;
den er mærket `SYNTHETIC` og er **ikke en model trænet i 50.000 spil**.
Filpublicering på E: anvender fsync og atomisk hardlink uden at overskrive
tidligere snapshots. Grænserne kontrolleres mellem spil; systemaktivitet,
grafik og filskrivning kan forsinke checkpoint og stop.
Trænerens indledende advarsel om afventende E:-validering blev skrevet før
disse tests; denne status er nyere. Den uændrede kilde bevarer kodehashen i de
nyligt producerede checkpoints.

## Brugerens valgfrie længere forsøg

Dette er en **valgfri eksperimentkommando**, ikke en påstand om at metoden er
stærkere eller fri for senere paskollaps. Kør den selv fra PowerShell. Den
træner kun meldinger og værdifunktion på CPU, med taktisk trumf og makkerkort,
og bruger standardforsøgsreward. Frøet er separat fra de korte forsøg og de
hidtidige test. Episodeloftet er bevidst højt; tidsgrænsen er 18.900 sekunder
(5 timer og 15 minutter) plus mulig forsinkelse ved en igangværende operation.
Outputmappen skal være ny.

```powershell
Set-Location 'C:\Users\Bejap\Desktop\Whist-AI-main\redesign-work'
.\.venv-cuda\Scripts\python.exe -u -m training.finetune_bidder `
  --init-from 'E:\Whist-Bidder-Diagnosis-20261230-01\main\candidate_imitation.pt' `
  --card-checkpoint 'E:\Whist-Numeric-GPU-20261229-02\checkpoints\episode_003046656_final_20261230T001227128610Z.pt' `
  --run-dir 'E:\Whist-Bidder-Finetune-Long-20261230-01' `
  --seed 1630000000 --episodes 100000000 --max-seconds 18900 `
  --update-epochs 2 --lr 0.00001 --paskrig-scale 1.0 `
  --checkpoint-seconds 1600 --graph-seconds 300 `
  --memory-limit 80 --gpu-temperature-limit 80 --gpu-memory-limit 90
```

Metrics: `E:\Whist-Bidder-Finetune-Long-20261230-01\metrics.csv`; graf:
`E:\Whist-Bidder-Finetune-Long-20261230-01\graphs\bidding.png`; checkpoints:
`E:\Whist-Bidder-Finetune-Long-20261230-01\checkpoints`. Træneren stopper
sikkert ved en ressourcegrænse; grafik kan udsættes, hvis der ikke er margin
til at indlæse grafikbiblioteket. Lav en fil `STOP` i run-mappen eller tryk
Ctrl+C for stop ved næste sikre episodegrænse.

For at genoptage: Brug samme kode, kilder, seed, skala og optimeringsparametre,
tilføj `--resume 'FULD_STI_TIL_CHECKPOINT.pt'`, og skift `--run-dir` til en ny
mappe. `--episodes` er ekstra spil, og `--max-seconds` er et **nyt tidsbudget**
efter genoptagelsen. Brug ikke de syntetiske testcheckpoints. Hvert resume har
sine egne metrics og grafer. Sammenlign snapshots på nye, fælles testgivninger,
før der vælges en kandidat.

En graf kan genopfriskes manuelt, når der er ressourcemargin, fra repositoryroden:

```powershell
.\.venv-cuda\Scripts\python.exe -c "from training.finetune_bidder import plot_metrics; plot_metrics(r'E:\Whist-Bidder-Finetune-Long-20261230-01\metrics.csv', r'E:\Whist-Bidder-Finetune-Long-20261230-01\graphs\bidding.png')"
```
