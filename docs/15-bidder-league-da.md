# Meldeliga, regler v4

**Status: klar til en afgrænset længere forsøgsrunde.** Brugeren har
bekræftet, at ingen er tvunget til at melde 7. En vundet 7-kontrakt
spilles altid uden trumf, og fire pas giver stadig paskrig. Funktion,
stop, genoptagelse og holdout er prøvet med de rigtige checkpoints;
resultaterne dokumenterer endnu ingen forbedret spillestyrke.

## Kilder og bevarelse

Den tidligere kørsel på E: lukkede normalt efter STOP med et endeligt checkpoint
ved 50.030 spil. Der blev ikke fundet en aktiv Python-træningsproces. Regler v3
og de oprindelige runs/checkpoints bevares. Migrering til regelsæt v4 er kun en
ny kopi af vægte; gammel optimizer, RNG og episodetæller bruges ikke videre.
Den nye fil angiver kildens hash og træningshistorik. Det gælder både tidligere
meldere og kortspilscheckpointet ved 3.046.656 spil. Kortspilleren har set 7
med trumf i sin historiske træning, ikke den nu gældende 7 uden trumf. At
input- og handlingsmasker virker er ikke evidens for god trumffri kortføring.
De verificerede vægtkopier ligger i
`E:\Whist-Bidder-League-20261231-01\sources-v4`: imitation, de tidligere
versioner fra 27.193 og 50.030 spil og kortmodellen. Hashene på originalerne
var uændrede efter kopieringen. Det faktiske frosne kortcheckpoint gennemførte
13 lovlige kortvalg i hver af to faste 7-kontrakter (med makker og alene),
uden trumf eller tidlig offentlig afsløring. Det var en funktionstest,
ikke en måling af spillestyrke.

Imitationskandidaten (600 træningshænder) er det foreløbige udgangspunkt; den
havde dokumenteret, ikke-total passtilbøjelighed i den gamle parrede prøve.
Det nyeste checkpoint vælges ikke automatisk. I de første 1.000 historiske
træningsspil var der 689 pas, 212 × 7, 82 × 8, 16 × 9 og 1 × 11 som første
valg; i de sidste 1.000 var der 401 pas, 205 × 7, 78 × 8, 299 × 9, 9 × 10,
3 × 11 og 5 × 13. 12 forekom ikke. Kontraktsucces for egen 9 ved slutningen
var 148/288, med −5,86 i gennemsnitlig forsøgsreward; ingen af fem 13'ere
lykkedes. Det er træningsdata med skiftende model og gammelt regelsæt, ikke
en holdout-sammenligning. En ny afgrænset sammenligning under de gamle regler
blev afvist af RAM-vagten før første kortgivning (92,6 % mod loftet på 80 %).

## Hvad der lærer

Kun én plads opdateres af maskeret, klippet PPO med slutreward og en
værdibaseline fra rollout. Den fælles krop, meldehovedet og værdihovedet lærer
at vælge fra pas og talkontrakterne 7–13. Modstanderne er én konservativ
taktisk melder, én roterende fast tidligere model og én fast kopi af egen
politik, som kun udskiftes efter en fast episodegrænse. Sæder permuteres
reproducerbart. Input er egen hånd og offentligt kendt auktionshistorik
m.m.; kun spillede kort kan afsløre makkeren offentligt. Optimeringen ser
slutresultatet, men ingen anden hånd er en del af en beslutningsobservation.
Opdatering efter ét spil giver støjende estimater; korte prøver kan vise
tekniske fejl, men ikke afgøre stabilitet, risiko eller modelstyrke på lang sigt.

Trumf ved 8–13 og makkerkald ved 7–13 afgøres af PartnerAwareTactical,
uanset hvem der vinder auktionen. Integer 7 går direkte til makkerkald.
Regelmotoren tillader eget es (egen konge, hvis alle esser haves); heuristikken
foretrækker normalt et eksternt kald og har kun en særregel for stærke
trumfbaserede alenespil. Eksperimentet lærer derfor hverken trumfvalg,
makkerkald eller selv at vælge alenespil, og 7 alene kan være sjælden med
denne heuristik. Deklarationshovederne bruges ikke; en ændret fælles krop er
ikke en valideret deklarationspolitik.

Kun melderens egen plads har mulighed for frosset modelkortspil, og kun når
det er den lærende plads, der vandt kontrakten. Tre af hver ti sådanne sejre
tildeles modellen; de øvrige syv og alle andre pladser bruger TacticalPolicy.
Vinder en anden auktionen, eller bliver det paskrig, spiller taktikken på
alle fire pladser. En separat parret evaluator bruger fælles tildeling pr.
kortgivning for at sammenligne spillere på samme betingelser; den realiserede
modelandel blandt melderens sejre kan derfor afvige fra 30 % i holdout.

## Gevinst, tab og paskrig

Tallene er forsøgsreward, ikke officiel afregning. Hvert par af modspillere
overfører ved succes 2 × (melding − 6) plus overstik. Ved én bet er
overførslen negativ med 1,75 × grundsatsen; hver efterfølgende bet lægger
0,5 × grundsatsen til tabet. Med makker giver 7 lige hjemme/én bet +4/−7
til hver på melderholdet; alene +6/−10,5 til melderen. For 13 er de
tilsvarende tal +28/−49 og +42/−73,5. Alene betyder tre i stedet for to
overførsler, ikke en ekstra bonus eller et ekstra strafgebyr.

Paskrig beholder motorens asymmetriske reward: +13/−26 er yderpunkterne,
og f.eks. giver stikfordeling 1/2/4/6 reward +5/−2/−6/−10. Det kan fylde
mere end en 7'er, mindre end dyr bet i en høj kontrakt. Desuden kan den
passende få høj positiv reward som forsvarer, hvis modstanderen sætter
en dyr kontrakt; pas er derfor ikke lig med paskrig. Der er intet særgebyr
for pas. Det er ikke dokumenteret, at paskrigsskala ×1, ×0,5 eller ×2 er
bedre under v4. Holdout-rapporten genberegner alle tre skalaer på samme
forløb; det måler skalaens direkte betydning, ikke læring ved hver skala.

## Drift og næste verifikation

Hvert nyt run får separat mappe på E:, med manifest, løbende metrics.csv
og graphs/bidding.png. Checkpoints gemmer lærende og frosne selvvægte,
versionen af selvkopien, faste modstanders filhash, optimering, RNG og
tælleren for 70/30 efter vundne auktioner. Der skrives ved hver ligaversion,
hver 50.000-spilsgrænse, tidsgrænsen (standard 1.600 sekunder) og ved normal
afslutning. Kontrol sker mellem spil; stop og checkpoints har ikke
hårde realtidsgarantier. Ctrl+C eller en STOP-fil i kørselsmappen anmoder om
stop. Genoptagelse kræver samme kode, kilder, seed og optimeringsparametre
med --resume, ny kørselsmappe og nyt spil-/tidsbudget. En gammel v3-fil kan
ikke bruges som resume til v4-ligaen.

Grafen kan opdateres fra repo-roden med eksisterende metrics, hvis der er
ressourcemargin (erstat `RUNMAPPE` med den konkrete mappe):

```powershell
.\.venv-cuda\Scripts\python.exe -c "from training.finetune_bidder import plot_metrics; plot_metrics(r'RUNMAPPE\metrics.csv', r'RUNMAPPE\graphs\bidding.png')"
```

Grafgenerering kræver ekstra margin (under 75 % RAM ved et RAM-loft
på 80 %). Ved manglende margin udskydes grafen, mens rækker fortsat
skrives til CSV, så længe træneren er under ressourcegrænserne.

## Kort prøve og holdout

128 spil med seed `2073100000` blev gennemført fra imitationsvægtene.
Der var 19 førstevalg af 7 og 21 vundne auktioner, hvor modellen spillede
kortene i 6 (30 %-tildelingen bruger blokke på ti vundne auktioner).
Den ubrudte prøve og en prøve afbrudt med STOP efter spil 64 og genoptaget
til 128 gav identiske vægte, optimizer, RNG, ligatilstand, meldevalg og
reward ved samme spilnummer; kildefilernes hash var uændrede. Prøvens
højeste loggede RAM-forbrug var 73,0 %. I en separat 56-spilsprøve blev
grafen observeret under kørsel efter 16, 32 og 46 spil, og tidsstyrede
checkpoints blev verificeret særskilt fra ligaversionerne.

Resultaterne er gemt under `E:\Whist-Bidder-League-20261231-01` i
`smoke`, `smoke-stop`, `smoke-resumed`, `smoke-live` og
`holdout-2073200000`. Holdout-mappen rummer panel- og kildeoplysninger i
`manifest.json`, alle meldevalg i `metrics.csv`, kontrakt- og rolleopdelinger
i `summary.csv`, parrede forskelle i `paired.csv` og `graphs/comparison.png`.
Samme 192 hidtil usete givninger bruges for alle kandidater og paneler.
De tre paneler er derfor ikke 576 uafhængige observationer.

| Modstanderpanel | Førstevalg: pas / 7 / 8 / 9 / 10 / 11 / 12 / 13 | Egne kontrakter vundet | Prøvens gns. reward | Imitation | Fast taktisk |
|---|---:|---:|---:|---:|---:|
| Fast taktisk | 143 / 31 / 15 / 3 / 0 / 0 / 0 / 0 | 32/45 | −0,698 | −0,771 | −0,766 |
| Historisk 27.193 | 161 / 18 / 10 / 2 / 1 / 0 / 0 / 0 | 9/12 | +3,708 | +3,651 | +3,927 |
| Historisk 50.030 | 159 / 19 / 11 / 2 / 1 / 0 / 0 / 0 | 10/15 | +3,000 | +2,943 | +3,146 |

Prøven og imitation er tæt på den taktiske reference; de parrede
95 %-intervaller for prøven mod denne inkluderer nul på alle tre paneler.
De to historiske kandidater klarede sig dårligere som melder på alle paneler.
Mod den taktiske modstander valgte de f.eks. 9 som første melding 54 og
55 gange, mod prøvens 3, og fik −4,125 og −4,026 i gennemsnitlig reward.
Imitationsvægtene er derfor det foretrukne konservative udgangspunkt;
128 træningsspil underbygger ikke et skift fra imitation til prøvens vægte.

Prøven passede i 74,5–83,9 % af sine førstevalg: intet altid-pas-kollaps,
men høje meldinger og alenespil er næsten uprøvede. Egne 7-kontrakter
lykkedes 18/27, 3/3 og 3/5 på de tre paneler. Der var kun ét eget
alenespil, som tabte. Mod taktisk modstand endte 29/192 i paskrig
(−0,345 i snit i de 29); at gange paskrigens reward med 0,5, 1 og 2
gav samlet henholdsvis −0,672, −0,698 og −0,750. Mod de historiske
paneler forekom ingen paskrig. Det er for lidt til at kalibrere en ny
paskrigsskala; fortsæt med ×1 og mål igen efter en afgrænset træning.
