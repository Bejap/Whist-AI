# Forskningsnotat: self-play, håndvurdering og meldinger

## Status

Dette er et isoleret forskningsforsøg. Det ændrer ikke den eksisterende
træningsmetode og producerer ikke en ny trænet model. Godkendelse af nye
metoder skal komme fra brugeren, før de indføres i den aktive træning.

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

## Konkret forslag til godkendelse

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
