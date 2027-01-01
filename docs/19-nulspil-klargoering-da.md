# Klargøring af nulkontraktsspiller

Status: Forberedt til verifikation, ikke godkendt til lang træning. Arbejdet
er undersøgt, mens meldetræningen var aktiv. Der er ikke startet en anden
træning, ændret spilleregler eller ændret den aktive melders kode.

## Hvad der findes

- `training.train_batched --scenario-group nolo` træner én kortspiller på
  Sol, Ren Sol og Bordlægger som henholdsvis melder og forsvarer samt
  paskrig som individuel spiller. Scenarierne er faste kontrakter; de
  simulerer ikke en naturlig melderunde. Fordelingen er bevidst balanceret
  mellem syv kontrakt/rolle-scenarier og er ikke en naturlig spilfordeling.
- Kort trækkes kun blandt motorens lovlige kort, og observationen leveres
  fra spillerens perspektiv. Eksisterende tests dækker bl.a. lovlige kort,
  scenarier, tidlig afslutning og genoptagelse med ufærdig batch.
- Regelmotoren bruger es lavt ved nulspil og paskrig; Sol tabes efter andet
  stik, Ren Sol og Bordlægger efter første; Bordlægger vises efter første
  udspil; paskrig spiller 13 stik og kan have delte vindere. Kontrollér de
  bekræftede regler i `AGENTOVERBLIK.md` og den aktuelle kode før ændringer.
- Træningen bruger motorens forsøgsreward, ikke en verificeret officiel
  pointtabel. Den bør ikke ændres alene for at forbedre en graf.
- `training.evaluate_general --scenario-group nolo` kan sammenligne en
  model og en taktisk baseline på parrede givninger pr. kontrakt og rolle.
  Holdout-kontrol reserverer kendte træningsområder, men kender ikke
  nødvendigvis ældre modellers fulde historik.
- De anbefalede melde- og batchkorttrænere bruger begge `exclusive_training`.
  Låsen er pr. lokal Windows-bruger og gælder ikke alle ældre eller eksterne
  processer. En separat kontrol af aktive processer er fortsat nødvendig.

## Før næste træningsstart

1. Vent på, at den aktuelle melder er afsluttet. Kontrollér, at ingen anden
   træning kører. Ændr ikke delt kode under en aktiv kørsel.
2. Kør relevante eksisterende regel-, observations-, scenario-, låse- og
   CPU-tests samt en kort nulspils-smoketest og en resume-test. Dokumentér
   præcist eventuelle miljøbegrænsninger; påstå ikke at tests er bestået,
   hvis de ikke blev gennemført. Træneren gemmer en ufærdig PPO-batch.
3. Kontrollér, at graferne viser nulspillets mål pr. rolle og kontrakt,
   at CSV skrives løbende, og at checkpoints og genoptagelse beskytter
   eksisterende data. Batchtrænerens nuværende konfiguration kontrollerer
   versionsnumre og træningsparametre, men har ikke samme kodehashkontrol
   som meldeligaen. Hold koden uændret mellem start og genoptagelse, eller
   implementér og test en eksplicit kompatibilitetskontrol.
4. Vælg nye, dokumenterede trænings- og evalueringsområder, der ikke
   overlapper kendt historik eller hinanden. Hvert træningsscenarie kan
   bruge en blok på 64 værdier. Kontrollér hele de planlagte intervaller,
   og opgiv absolutte garantier for filer med ukendt historik.
5. Start kun på brugerens anmodning og fra brugerens terminal, med separate
   outputmapper og tydelige grænser. Vurder på to nye seedområder mod faste
   taktiske modstandere; rapportér antal, parrede forskelle og usikkerhed
   pr. kontrakt og rolle. Paskrig måles separat. En kort smoketest er ikke
   dokumentation for spillestyrke.

## Agentopgave til næste fase

Færdiggør punkterne ovenfor, når den aktuelle meldetræning er afsluttet.
Følg de bekræftede regler uden at tilføje, fjerne eller fortolke nye regler.
Spørg brugeren ved reel regeluklarhed. Bevar checkpoints og logs; overskriv
ikke eksisterende resultater. Foretag kun begrundede ændringer, og test
dem. Start ikke lang træning selv. Udarbejd en komplet kommando til en kort,
afgrænset første nulspilstræning samt en separat evalueringskommando. Angiv
outputstier, checkpoint, enhed, RAM-, GPU-temperatur- og VRAM-grænser samt
sikker stop- og resume-metode. Træn kun én model ad gangen. Oplys, hvad der
er verificeret, hvad der mangler, og om modelstyrke faktisk er målt.
