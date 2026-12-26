# Forskningsnotat: self-play, håndvurdering og meldinger

## Status

Dette er isolerede forskningsforsøg. Brugeren godkendte de tre metoder til
implementering og afprøvning. De ændrer ikke den aktive træningsmetode og de
resulterende eksperimentelle modeller må ikke betegnes som produktionsklare.

## Kilder og overførbarhed

- [Gong, Jiang og Tian: Simple is Better](https://realworld-sdm.github.io/paper/42.pdf)
  undersøger bridge-meldinger med self-play og modeller fra en pulje. De bruger
  også en double-dummy-løsning til at vurdere udfald. Bridge og Esmakker har
  forskellige regler, og et perfekt-informationsresultat er ikke det samme som
  en realistisk kortspillers resultat. En kortspiller må ikke få skjulte kort.
- [Bridge Bidding via Deep Reinforcement Learning and Belief Monte Carlo Search](https://www.ieee-jas.net/en/article/doi/10.1109/JAS.2024.124488)
  beskriver en metode, hvor søgning kombineres med vurdering af usete hænder.
  Et trænet belief-netværk er ikke en forudsætning for første forsøg.
- [OpenSpiel scale](https://github.com/google-deepmind/open_spiel/blob/master/docs/scale.md)
  beskriver eksisterende værktøjer til ligaer, evaluering og batchede spil. Det
  er en referencearkitektur, ikke dokumentation for at Esmakker kan køre der
  uden implementering og integrationstest.
- [World Bridge Federation: hand evaluation](https://www.worldbridge.org/world-bridge-academy/bridge-starter-pack/bridge-starter-pack-7/)
  beskriver højkortspoint og farvefordeling i bridge. De er nyttige baselines,
  ikke lovregler eller automatisk korrekte sandsynligheder for Sol i Esmakker.

## Gennemført test

`runs/research_fixed_01/metrics.csv`: 2.800 faste, ufiltrerede scenarier under
regler v3, seed 1120000000; hvert scenarie sammenligner en taktisk spiller med
`runs/rules3_warmstart_01/league_8831.pt` i samme plads og med de samme øvrige
taktiske spillere. Der er 100 scenarier pr. kontrakt/rolle. Dette er ikke en
test mod mennesker eller en sammenligning af to trænede self-play-metoder.

`experiments.audit_value_head` genskaber kun melderens lovlige observation
før første udspil og sammenligner det eksisterende håndindeks med modellens
kortspils-værdihoved som rangering af kontraktsucces på disse givninger.
Værdihovedet vurderer reward, ikke succes-sandsynlighed, og får også den faste
kontrakt, trumf og kaldte kort; håndindekset bruger kun hånd og kontrakt.
Pre-lead observationen kan ligge uden for den situation, hovedet blev trænet
på, hvis melderen ikke er i tur. AUC 0,5 svarer til uafgørende rangering og
1,0 til perfekt rangering på stikprøven. Det er ikke en ny model eller en
meldingstest; AUC siger intet direkte om, hvor god et faktisk meldevalg er.

Resultat: `runs/research_hand_audit_01/value_comparison_100_marked.csv`.
Hver kontrakt har 100 givninger, men 9 og 10 havde kun 8 succeser, 11 kun én
og 12–13 ingen. Disse grupper er markeret som for små. På denne prøve var
værdirangeringen højere for 7–10, mens håndindekset var højere for de tre
nolo-kontrakter. Begge målinger har statistisk usikkerhed; ét genbrugt testsæt
er ikke tilstrækkeligt til at vælge metode.

## Godkendt forsøgsretning

1. Self-play: adskilte trænede ligamedlemmer med tilfældig udvælgelse af
   frosne snapshots og taktiske spillere, plus uafhængige faste evalueringer.
   Den eksisterende liga træner kun én model mod snapshots fra samme forløb.
2. Håndvurdering: behold håndindekset som baseline. Test en værdibaseret eller
   simuleringsbaseret estimator i et afgrænset A/B-forsøg med identisk start,
   beregningsbudget og skjult information. Ingen hårde meldingsforbud.
3. Meldinger: udvikl et separat meldelag. Sammenlign lovlige handlinger, også pas,
   via gennemspilninger med identiske givninger og frosne kortspillere. Rapportér
   valg, reward og kontraktsucces separat. Fuld-information er kun tilladt som
   eksplicit analyseetiket, aldrig som modelinput ved spil.

For hvert forslag kræves et funktionelt forsøg, holdout-evaluering pr. kontrakt
og rolle og kontrol for regelfejl og informationslæk. Kilderne alene og den
foreløbige AUC-test dokumenterer ikke, at metoderne forbedrer spilleevnen.

## Efter godkendelse: indledende A/B-forsøg

**Liga:** Fra samme rules-v3 vægte trænedes to modeller i 280 episoder hver,
samme scenarie-seed og ressourcebudget: blandede regel-/taktiske modspillere
versus liga med frosne snapshots/taktisk spiller. På 840 parrede givninger
(seed 1160000000, 30 pr. kontrakt/rolle) mod taktiske spillere var gennemsnitlig
reward for startmodellen -4,594, blandet kontrol -4,527 og liga -4,614. Omtrentlige
parrede 95%-intervaller for forskel fra start var [-0,030; 0,164] og [-0,103;
0,063]. Der er ikke evidens for forbedring; 280 episoder, kun én kørsel pr.
metode og 30 pr. gruppe er utilstrækkeligt. Dette er ikke fire selvstændigt
trænede ligamodeller. Data: `runs/research_selfplay_eval_01/`.

**Meldinger:** `rollout_opening_bid.py` vurderer lovlige åbningsmeldinger, inkl.
pas, via 8 tilfældige komplette fordelinger, som kun betinges på åbnerens egen
hånd. Den forudsætter, at samme spiller passer ved senere meldture, taktiske
spillere styrer de øvrige pladser, og en frossen kortspilsmodel spiller kortene
for åbneren. Dette er ikke en generel melder: efterfølgende meldebeslutninger,
belieffer fra meldinger, andre kortspillere og faktisk pointafregning mangler.
På 100 uafhængige åbningsgivninger (seed 1150000000) var gennemsnitlig terminal
træningsreward 0,09 for regelmeldingen og 1,88 for rollout. De samme givninger
blev anvendt, med omtrentligt parret 95%-interval [0,63; 2,95] for forskellen.
Det er lovende i dette scenarie, ikke bevis for bred spilleforbedring.

`train_opening_bid.py` trænede kun meldehovedet til at efterligne rollout på
100 adskilte åbningsgivninger (seed 1140000000); kortspil og netværkets øvrige
vægte var frosset. På testgivningerne ovenfor fik den lærte åbningsmelder 1,29
i gennemsnitlig reward og valgte kun pas eller 7. Det er en meget lille
prototype, ikke dokumentation for god dækning af alle meldinger. De 100 labels
og 8 simuleringer pr. handling er utilstrækkelige til realistiske påstande.
`runs/research_opening_bid_01/summary.csv`, `breakdown.csv` og `comparison.png`
indeholder per-metode og per-melding/rolle-resultater. Små grupper er markeret.
Målingerne er træningsreward, ikke officiel pointafregning.
