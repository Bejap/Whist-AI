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
