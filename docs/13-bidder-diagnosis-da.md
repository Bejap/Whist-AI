# Diagnose af pas-kollaps og makkerkort

Dette er en opfølgende kort undersøgelse, ikke officiel pointafregning og ikke
en bestået træningsgate. De tidligere filer, checkpoints, motorregler og
resultater er ikke ændret. Den historiske taktiske strategi findes stadig og
bruges som sammenligningsgrundlag.

## Makkerstrategi

Den oprindelige `TacticalPolicy` prioriterer mange høje kort i den kaldte
farve og tager ikke hensyn til, om den selv har det kaldte kort. Derfor valgte
den ofte eget es og spillede alene uden et udtrykkeligt solovalg.

Den nye, særskilte `PartnerAwareTactical` vælger normalt en lovlig farve, hvis
es den ikke selv holder. Har den alle fire esser, gælder det i stedet kongen.
Blandt de fremmede kort prioriteres støtte i farven. Den kan vælge eget kort,
hvis den har mindst 24 honnørpoint, mindst seks trumfer og A/K/D i trumf; hvis
alle lovlige kort er egne, er alenespil også uundgåeligt. Dette er en enkel,
konservativ heuristik, ikke en dokumenteret optimal soloafgørelse. De lovlige
valg og reglerne er uændrede; modellen får kun egen hånd og offentlig trumf.

En tredje taktisk kandidat, `ConservativeNumericTactical`, bruger samme
makkerstrategi og en ny gradueret budheuristik: pas under styrke 14, ellers
meld 7 som minimum, med højere mål for hver fjerde ekstra styrkeenhed fra 18,
maksimalt 10; styrke er honnørpoint plus længde ud over fire i længste farve.
Et mål vælges kun, hvis det er lovligt i den aktuelle auktion. Ingen straf for
pas indgår. Denne lærer er en forsøgsbaseline, ikke et facit eller en ny regel.

## Design

Pilotcheckpointet efter 200 spil og den oprindeligt angivne talkortspiller er
fastfrosset og hashkontrolleret. To nye frø, 1950000000 og 1960000000, gav 200
givninger hver. Samme givning, dealer, evaluerede plads og 70/30-korttildeling
genbruges på tværs af metoder; de tre øvrige pladser bruger den historiske
taktiske meldestrategi med den nye makkerheuristik. Alle kortspilsvalg på de
øvrige pladser er fortsat den faste taktiske kortspiller. Begge taktiske
meldere evalueres under **samme nye bordmodstandere**; kun den evaluerede plads
adskiller sig. Det isolerer ændringerne på den plads, men er ikke direkte den
samme bordopsætning som i den historiske 300-givningsprøve.

På den evaluerede plads tildeltes talkortmodellen præcis 120 af 400 spil for
hver metode. For pilotens 400 pas blev den faktisk brugt 85 gange; øvrige
modeltildelinger endte i paskrig og blev spillet taktisk. Tildeling og faktisk
anvendelse er særskilt registreret i hver række. Den anden taktik og
imitationsmodellen havde henholdsvis 101 og 105 faktiske anvendelser, fordi de
frembragte andre slutkontrakter.

Meldepolitikken ser kun egen hånd, offentlige meldinger og lovlige valg.
Maskerede sandsynligheder måles ved den første reelle beslutning. Ved
counterfactual-afspilninger tvinges den ene analysehandling eksplicit; det er
ikke automatisk korrektion af en ulovlig handling. Ingen skjulte hænder gives
til policyen. Enhedstests kontrollerer blandt andet, at bytte af skjulte hænder
ikke ændrer sandsynlighederne.

## Hvorfor passede piloten?

En genopbygning af startvægtene med det oprindelige Torch-frø blev målt på de
samme 400 observationer. Middelværdien for `P(pas)` steg fra **0,164** ved
initialisering til **0,840** efter 200 spil. Pas var største lovlige enkeltvalg
på 48/400 observationer ved initialisering og 400/400 efter træning. Det
betyder ikke, at pilotens stokastiske policy har 100 % passandsynlighed: på
de to frø var middel henholdsvis 0,837 og 0,842; variationen over alle hænder
var 0,457–0,999. Kun fem observationer havde `P(pas)<0,5`, men pas var stadig
større end enhver enkelt tilladt melding på alle 400.

| Honnørpoint | Antal | Pilot `P(pas)` | `P(7)` | `P(8)` | `P(9–13)` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–9 | 192 | 0,843 | 0,024 | 0,029 | 0,104 |
| 10–14 | 156 | 0,840 | 0,028 | 0,034 | 0,098 |
| 15–19 | 49* | 0,832 | 0,033 | 0,040 | 0,096 |
| 20+ | 3* | 0,776 | 0,047 | 0,056 | 0,121 |

`*` betyder færre end 100. Middelværdier for en melding omfatter nul, når den
ikke var lovlig. Træningen begyndte med tilfældige, ofte høje meldinger: de
første 50 spil havde middelreward −61,3, og i hele træningsprøven havde de 84
første-meldinger gennemsnit −62,9 mod +6,0 for de 116 første-pas. I første og
sidste 50-spilsblok var der henholdsvis 12 og 37 pas. Høje tab, taktikkens
alenekald, lille datamængde og den simple enkeltspilsopdatering er plausible
årsager til kollapset; tallene alene identificerer ikke én kausal årsag.

## Paskrig og skala

Den gamle paskrigreward blev ikke ændret. Den er individuel og asymmetrisk,
mens de foreslåede talværdier er parvise og summerer til nul. Eksempelvis
giver paskrig-stikfordelingen `[0,2,4,7]` værdierne `[+7,-4,-8,-14]`, sum −19.
Den er derfor ikke en afstemt nulsumsoverførsel sammenlignelig med talkontrakter.

For pilotbordets 400 spil havde 118 paskrigsspil middel −3,13 og gennemsnitlig
absolut reward 6,50; de øvrige 282 numeriske spil havde middel +0,19 og
gennemsnitlig absolut reward cirka 19,03 for den evaluerede plads. Grupperne
opstår ved forskellige spil og hænder, så forskellen er ikke en kausal effekt
af at vælge pas. Den viser skala- og asymmetriproblemet, men fastlægger **ikke**
en korrekt konvertering til penge eller en retfærdig ny paskrigssats. Behold
historisk reward, indtil alternative skalaer og konsekvenser er testet separat.

## Samme givninger: forslag afprøvet

En ny meldekandidat blev lavet ved kort supervised imitation af den
konservative observation-only-lærer: 600 separate træningsgivninger, 2.423
lovlige meldeobservationer, ti epochs og ingen terminal pass-straf. Den er en
kopi, ikke en ændring af pilotens netværk. Kandidatens deklaration håndteres i
testen af den nye makkerbevidste taktiske policy, ikke et utrænet
deklarationshoved. Kandidatfilen er et forskningsartefakt, **ikke** et sikkert
resume-checkpoint til den eksisterende RL-træner. Træningsnøjagtighed 94,5 % er
ikke et mål for styrke på nye givninger.

| Melder på evalueret plads | Første pas | Gennemsnitlig forsøgsreward | Succes som melder | Alene som melder |
| --- | ---: | ---: | ---: | ---: |
| Pilot, taktisk deklaration | 400/400 | −0,79 | 0 tilfælde | 0 |
| Oprindelig taktisk | 313/400 | −6,29 | 25/82* | 45/82* |
| Taktisk, ny makker | 313/400 | −0,98 | 49/82* | 0/82* |
| Konservativ taktisk lærer | 321/400 | +0,71 | 49/58* | 0/58* |
| Imitationskandidat | 306/400 | +0,83 | 58/72* | 0/72* |

`*` = under 100 deklarationer, altså usikre og selekterede grupper. Den gamle
og makkerbevidste taktik havde identiske første meldinger; forskellen isolerer
makkerreglen på evalueringspladsen i denne opsætning. Der var ingen soloforsøg
med den nye heuristik i dette lille datasæt; det beviser ikke, at dens strenge
solo-kriterium er optimalt eller generelt fordelagtigt.

For at kontrollere, at et bevidst alenekald også kan være fordelagtigt, blev
én konstrueret hånd med 30 honnørpoint og seks trumfer A/K/D/B/10/9 testet i
en fast 10-kontrakt mod det lovlige kald af et es på en anden hånd. På 100
parrede tilfældige fuldførelser med 30/70-kortspilsfordeling gav alenekaldet
middel +27,03 og 98 hjem; makkerkaldet gav +21,14 og 100 hjem. Parret solo
minus makker var +5,89 [3,96; 7,82] under forsøgsrewarden, men solospillets
værste udfald var −42 mod +18 med makker i denne lille prøve. Dette er blot én
bevidst konstrueret hånd med fastlagt kontrakt og trumf, ikke dokumentation for
at hele soloheuristikken er fordelagtig. Rækker og graf er gemt i `solo_hand/`.

For 15–19 honnørpoint passede pilot 49/49*, gammel/ny taktisk 2/49*, den
konservative lærer 9/49* og imitationskandidaten 8/49*. For 20+ var der kun
3 hænder*, og kun piloten passede dem. På to separate seedblokke var kandidatens
middelreward henholdsvis +1,30 og +0,36; pilotens var −0,58 og −0,99.

Parret kandidat-minus-gammel-taktisk var +7,12 forsøgsreward pr. givning med
approksimativt 95 % normalinterval [4,87; 9,37]. Kandidat-minus-makkerbevidst
taktisk var +1,81 [0,72; 2,89], og kandidat-minus-konservativ lærer var +0,12
[−0,15; 0,39]. Intervallerne beskriver hovedsagelig givningsvariation for én
træningsseed og de valgte politikker; de inkluderer ikke usikkerhed over model-
eller træningsseed, rewarddefinition, valg af modstander eller selektionsfejl.
De 70/30-permuterede blokke er ikke fuldt uafhængige observationer. Kandidaten
efterligner læreren og viser ikke, at den er stærkere end den.

## Forventede resultater på stærke åbningshænder

Et særskilt analysedesign valgte 40 åbningshænder med mindst 15 honnørpoint,
hvor den konservative lærer foreslog en lovlig melding. Piloten passede alle 40
med gennemsnitlig `P(pas)=0,730`. For hver hånd blev de 39 ukendte kort
tilfældigt omfordelt 16 gange; egen hånd, dealer, første tur og hele
observationen blev kontrolleret uændret. Hver fuldførelse blev afspillet både
med pas og med lærerens på forhånd fastlagte bud, 7 på 22 hænder, 8 på 17 og 9
på én. Efter buddet fortsatte pilotens meldepolicy; trumf og makker blev valgt
af den makkerbevidste taktiske deklaration. Kortspilstildelingen var 12/40
modelhænder, ens for begge alternativer; faktisk modelbrug registreres pr. spil.

Anslået gennemsnitlig melding-minus-pas var +7,51 forsøgsreward pr. hånd med
et omtrentligt interval [4,95; 10,08] beregnet på de 40 håndgennemsnit. På
38/40 hænder var det estimerede gennemsnit positivt. Kun 16 fuldførelser pr.
hånd giver stor usikkerhed for den enkelte hånd; prøven er lille, selekteret og
omfatter åbninger, ikke alle auktionssituationer. Tallene er forventninger under
den valgte kortspillerblanding, deklarationspolitik og modstandere, ikke
almengyldige forventninger eller et bevis for hvert individuelt bud. Udvælgelsen
af alternativet brugte kun egen hånd og lovlige valg, aldrig de faktisk skjulte
kort. De 640 afspilninger blev reproduceret med identiske outcomes og ekstra
logning af pilotens faktiske valg og kortmodelbrug.

## Konklusion og næste trin

En kombination af en mere hensigtsmæssig makkerstrategi og kort imitation
fremmer nyttige meldinger i denne prøve uden at straffe alle pas. Det giver et
konkret udgangspunkt, men **ikke grundlag for en lang træning endnu**: den nye
model er meget sikker i sine sandsynligheder, der er kun én træningsseed og få
stærke hænder, og pointskalaerne er uafklarede. Den rette opfølgning er større
uafhængige, parrede tests med flere træningsseeds, andre rimelige meldings- og
deklarationsalternativer, eksplicit kalibrering og følsomhedsanalyse for
paskrigens reward, før en ny RL-træner eller en lang kørsel vælges.

Alle nye data er separat gemt under `E:\Whist-Bidder-Diagnosis-20261230-01`:
`main/paired_metrics.csv`, `main/paired_counterfactuals.csv`,
`main/imitation_metrics.csv`, `main/candidate_imitation.pt`,
`probability_drift/probabilities.csv`, `conditional_verified/conditional.csv`
og de maskinlæsbare tabeller under `summary/`. Figurerne ligger i de respektive
`graphs/`-mapper. Grafen for sammenligningen kan genopfriskes fra roden med:

```powershell
.\.venv-cuda\Scripts\python.exe -c "from pathlib import Path; from training.bidder_investigation import plot; plot(Path(r'E:\Whist-Bidder-Diagnosis-20261230-01\main'))"
```

Ressourcer blev kontrolleret før og under de korte kørsler mod grænserne 80 %
RAM, 80 °C og 90 % VRAM; der findes ikke en kontinuerlig måling af maksimal
belastning. Der blev ikke startet et langt træningsforløb.
