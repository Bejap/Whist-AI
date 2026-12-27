# Afgrænsede kortspilsforsøg

## Formål og opsætning

Begge A/B-forsøg starter fra `runs/rules3_warmstart_01/league_8831.pt` med
ny optimizer. Den eksisterende model og checkpoints er ikke ændret. Reward er
projektets træningsreward, ikke verificeret officiel pointafregning. Alle
evalueringer bruger regler v3, identiske ufiltrerede kortgivninger, den samme
taktiske baseline og taktiske spillere på de øvrige pladser. Disse evalueringer
er ikke bevis for styrke mod mennesker.

## Blandede modspillere versus snapshot-liga

Hver kandidat gennemførte 2.000 episoder med samme scenarie-seed, egnethedsbaseret
udvælgelse og én opdateringsepoke pr. episode. De tilfældige modelhandlinger er
ikke nødvendigvis parret mellem træningerne, bl.a. fordi initialisering af
ligaspillere bruger RNG. Det er kun én træningskørsel pr. metode.

`runs/ab_eval_01/paired_summary.csv` sammenligner modellerne på 3.640 parrede
tilfælde fra to adskilte seed-intervaller: 130 pr. kontrakt/rolle. Over alle
grupper var reward -4,685 for start, -4,651 for blandet og -4,663 for liga.
Omtrentlige 95%-intervaller for parret forskel mod start var [-0,019; 0,088]
og [-0,043; 0,086]. Ingen sikker samlet forbedring er påvist. At gennemsnittet
vægter forskellige kontrakter med forskellig reward-skala er en begrænsning;
se også per-gruppe CSV og grafer frem for at vælge alene på samlet score.

## Sol-specialist

`--scenario-group nolo-declarer` træner kun melderens Sol, ren sol og
bordlægger, med ellers samme beskyttelse af skjult information. Denne gruppe
er et separat forsøg og ikke en fuldt integreret spiller. Træningen blev stoppet
kontrolleret ved 1.106 episoder, da RAM nåede grænsen på 80%.

`runs/nolo_eval_01/paired_two_seed_summary.csv` sammenligner modellen med start
på 3.640 parrede tilfælde fra seed 1200000000 og 1210000000. For de 390 Sol-
meldertilfælde var gennemsnitlig reward -8,641 før og -8,718 efter; omtrentligt
95%-interval for forskellen var [-0,296; 0,142]. Resultatet dokumenterer ikke
forbedring, og forsøget blev ikke kørt til de planlagte 2.000 episoder.
Numeric-roller vises også i filen for at opdage forringelse af tidligere evner.

Der må ikke vælges en kandidat som stærkest alene ud fra disse små, enkeltseedede
træningsforsøg. Evaluering og valg af videre træning skal også tage hensyn til
enkeltkontrakter, roller, usikkerhed, modspillerstyrke og nye uafhængige seeds.


## Efterligning og separat Sol-melder

Med `--objective imitation` lærer kortnetværket af den taktiske regelsystems
lovlige valg på spillerens egen observation. Træningsreward og succes i disse
forløb beskriver lærerens spil, ikke elevens styrke. Selvstændig evaluering er
derfor nødvendig. Det træner hverken meldinger eller deklarationsvalg.

Først blev alle roller efterlignet i 2.000 episoder fra samme warm start. I
`runs/imitation_eval_01/paired_two_seed_summary.csv` ses ingen samlet påvist
forbedring; numeric-gruppen blev svagere. Derfor holdes Sol-melderen isoleret.

En separat Sol/ren sol/bordlægger-melder blev trænet 3.000 episoder med samme
warm start og videreført til 10.000 i et separat run. `NoloDeclarerRouter`
bruger kun specialisten for melderen i de tre offentlige kontrakter; øvrige
roller bruger det uændrede generelle checkpoint. Routing er indtil videre
udtrykkeligt valgt ved evaluering og er ikke automatisk indsat i en spiller.

Bekræftende sammenligning: `runs/nolo_final_eval_01/paired_summary.csv`, seeds
1260000000 og 1270000000, 5.600 faste ufiltrerede scenarier, heraf 200 pr.
kontrakt/rolle. Baseline og de tre kandidater blev målt på samme hænder og
pladser med taktiske spillere på de øvrige pladser. Succes som melder:

| Kontrakt | Startmodel | Specialist 3.000 | Specialist 10.000 | Taktisk baseline |
| --- | ---: | ---: | ---: | ---: |
| Sol | 29 % | 60 % | 62 % | 87,5 % |
| Ren sol | 14 % | 34,5 % | 31 % | 64 % |
| Bordlægger | 18,5 % | 33 % | 32 % | 64 % |

De tre gruppers omtrentlige parrede 95%-intervaller for reward-forskel mod
start ligger over nul for begge specialister; se CSV for intervaller. Resultater
er afhængige af scenariefordelingen, modspillerne og reward-skalaerne. 3.000
og 10.000 er ikke uafhængige træningsforløb, og der er ingen entydig vinder
mellem dem. Behold begge og test et nyt uafhængigt seed-sæt før endeligt valg.
Ingen af disse målinger viser menneskestyrke eller styrke i meldinger.

Den generelle model er `runs/rules3_warmstart_01/league_8831.pt`. Specialisterne
ligger i `runs/ab_nolo_imitation_01/checkpoints/` og
`runs/ab_nolo_imitation_continue_01/checkpoints/`; deres metrics og grafer ligger
i de respektive run-mapper. Rå evalueringer og grafer ligger i
`runs/nolo_final_eval_01/`; yderligere evaluering ligger i
`runs/nolo_router_eval_01/`. Ingen tidligere model er overskrevet.


## Vejledning på blandede spillerforløb

Eksperimentet `--objective coaching` beder den taktiske lærer om et lovligt
handlingsforslag på hver tilstand, men vælger ved hvert kort tilfældigt med
sandsynlighed 50 % om læreren eller den lærende model spiller. Netværket
trænes på lærerens forslag også efter modellens egne kort. Dette er online
vejledning på blandede forløb, ikke en implementering af fuld DAgger med
akkumuleret datasæt. Træningsreward og succes er fra blandede forløb og er
ikke selvstændige evalueringer af modellen.

Startmodellen var 3.000-episoders Sol-specialisten. To kandidater startede med
samme vægte, ny optimizer, seed 800000000 og hver 3.000 episoder med samme
egnethedsbaserede scenarier: `runs/coaching_ab_01` brugte coaching, mens
`runs/coaching_control_01` brugte almindelig efterligning. Der er kun ét
træningsseed pr. metode; policyhandlinger og forløb er ikke identiske.

På seed 1280000000 blev start, coaching og kontrol målt på de samme 2.800
ufiltrerede scenarier mod den taktiske baseline og taktiske øvrige spillere.
Der var 100 tilfælde pr. kontrakt/rolle. Succes som Sol-melder:

| Kontrakt | Start | Coaching | Kontrol | Taktisk |
| --- | ---: | ---: | ---: | ---: |
| Sol | 53 % | 55 % | 57 % | 79 % |
| Ren sol | 36 % | 30 % | 27 % | 68 % |
| Bordlægger | 34 % | 36 % | 36 % | 66 % |

De omtrentlige parrede 95%-intervaller for forskellen i reward, coaching minus
kontrol, var [-1,08; 0,68], [-0,70; 1,90] og [-1,87; 1,87]. Forsøget viser
ikke en sikker forbedring fra coaching, og der er fortsat afstand til den
taktiske baseline. Resultaterne kan ikke fastslå menneskestyrke. CSV-filer,
grafer og `paired_nolo_summary.csv` findes i `runs/coaching_eval_01/`.
Træningskoden var ikke committed under forsøget: kopier af relevante kildefiler
og SHA-256 findes i `runs/coaching_eval_01/source_snapshot/`.

Brug det eksisterende 3.000-episoders checkpoint som reference, og bevar alle
kandidater. En stærkere næste test kræver flere uafhængige trænings- og
evalueringsseeds og/eller en forbedret metode; vælg ikke automatisk sidste
checkpoint. Ingen meldinger blev trænet i forsøget.
