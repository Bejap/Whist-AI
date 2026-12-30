# Kontrolleret videre-træning: forberedelse og blocker

Status: **ikke klar til et langt forløb**. Der er forberedt en separat
forsøgstræner og parret evaluator, men den endelige kode er ikke afprøvet med
et rigtigt modelcheckpoint på E:. Ressourcevagten standsede den første
diskprøve før mappeoprettelse ved RAM 80,5 %, og RAM lå senere omkring
83–85 % uden træningsproces. Grænserne blev ikke hævet. De påkrævede korte
forsøg med flere frø og faktisk resultatbaseret videre-træning er derfor
**ikke gennemført**, og der gives ikke en kommando til lang træning endnu.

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

Træneren er tænkt til at logge standardreward, træningsreward, P(pas), faktisk
første valg, roller, kontrakter og kortspilstildeling pr. spil. En separat
evaluator sammenligner imitation, dens trænede kopier og den konservative
taktiske baseline på samme givninger. Evalueringsopsætningen, resultaterne og
træningskoden kræver stadig fuld kørsel og verifikation før anbefaling.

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

## Checkpoints og teststatus

Koden tilstræber snapshots ved start, efter hver 50.000 episoder, senest efter
1.600 sekunder og ved normal afslutning, samt ved sikkert stop på en
ressourcegrænse. Checkpointet indeholder model, optimizer, konfiguration,
source- og kodehash samt Torch-, Python- og NumPy-tilfældighedstilstand.
Opdateringer og spil afsluttes før et sikkert snapshot; crash midt i et spil
kan kræve det forrige. Tids- og ressourcekontrollen er samplet, ikke et hårdt
realtidsloft. CPU bruges, og GPU-temperatur og VRAM kontrolleres også.

En tidligere lokal iteration bestod en lille enhedstest med identiske model-,
optimizer- og RNG-tilstande efter afbrudt/genoptaget kørsel på C:. Siden blev
opstart og ressourcekontrol ændret for at mindske hukommelsesforbruget, så
**den endelige version skal testes igen**. E:-drevet bestod en isoleret prøve
af flush, fsync og atomisk hardlink-publicering af små testdata, men dette var
ikke en serialiseret PyTorch-model og opfylder derfor ikke kravet om en fuld
checkpoint-/resumeprøve på E:. Følsomhedsberegningens standardbibliotekstest
bestod. Ingen RAM-/GPU-grænse blev omgået.

Når der er sikker hukommelsesmargen, skal næste trin omfatte: endelige tests;
en reel kort kørsel og nøjagtig genoptagelse på E:; flere korte, uafhængige
træningsfrø; parret evaluering på nye givninger; faktisk træningsfølsomhed for
paskrigskalaen; samt kontrol af pasfrekvens og P(pas) efter håndstyrke. Først
derefter kan der vælges udgangspunkt og eventuelt gives én gennemprøvet
PowerShell-kommando til et længere, tidsbegrænset forsøg.
