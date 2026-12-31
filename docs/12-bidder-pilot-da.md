# Første meldemodel: afgrænset forsøg

Dette er et forskningsforsøg, ikke officiel pointafregning og ikke en bestået
styrke- eller produktionsgate. Brugerens ønske om et lille meldeforsøg afviger
fra den ældre faseplan, som først kræver en bestået kortspilsgate. Ingen
eksisterende model eller historiske resultater er erstattet.

## Afgrænsning og observation

Kun pas og talkontrakter 7–13 er tilladt i auktionen, også for modspillerne;
nulkontrakter tilføjes senere. Reglernes rækkefølge og lovlighedsmaske anvendes,
og ugyldige valg giver fejl frem for at blive erstattet. Trumf og makkerfarve
vælges særskilt efter vundet auktion. Spillets regler tillader kald af eget es;
har melderen alle esser, kaldes en konge, eventuelt egen. Makkerfarven skal
være forskellig fra trumf. Eget makkerkort betyder én mod tre.

Modellen bruger simulatorens almindelige spillerobservation: egen hånd, dealer,
offentlige meldinger og kendt spiltilstand, ikke andres hænder eller den skjulte
makkeridentitet. Tests bytter skjulte hænder og kontrollerer uændret observation
og indkodning. Træneren kender den afsluttede givning for at beregne reward og
statistik; disse slutdata indgår ikke som modelinput ved meldingen.

## Forsøgsreward v1

For et talspil med melding `b`, melderholdets stik `t` og grundsats
`B = 2*(b-6)` defineres værdien pr. modstanderpar:

- `t >= b`: `u = B + (t-b)`.
- `t < b`: `u = -(1.75*B + (b-t-1)*0.5*B)`.

For hvert par på hver sin side får vindersiden `u`, mens modstandersiden får
`-u`. I et 2-mod-2-spil får hver medspiller således `2u`, hver forsvarer `-2u`.
Alene mod tre får melderen `3u` og hver forsvarer `-u`. Standard er ingen
yderligere alenefaktor (`solo_multiplier=1`); en valgfri faktor gælder begge
sider i alenespil. Eksempel: 10 hjem præcis giver `u=8`, mens 10 med ét
manglende stik giver `u=-14`; alene giver det henholdsvis +24 og -42 til
melderen. Overskydende stik er antaget +1 pr. par. Hver ekstra bet medfører
yderligere `0.5*B` i tab pr. par. Niveauer, bet- og overstikssatser er
antagelser; intet her påstås at være kroner eller en officiel tabel.

Alle spillere får deres faktiske terminale værdi, også efter pas som makker
eller forsvarer. Paskrig bruger motorens eksisterende individuelle reward
(`paskrig_rewards`), ikke talkontraktformlen; de to skalaer er ikke kalibreret
mod hinanden og kan skabe pasincitament. Intet kunstigt pasgebyr anvendes.
Motorens hidtidige `terminal_reward` logges separat som reference. Det er ikke
en uafhængigt verificeret officiel afregning og har en anden solovægtning.

## Fordeling, træning og sikkerhed

Ved hvert spil udvælges på forhånd den lærende melders kortspiller i
reproducerbart permuterede 10-spilsblokke: præcis tre tildeles den specificerede
frosne talkontraktmodel, syv den taktiske spiller. Alle andre pladser bruger den
faste taktiske spiller. Tildeling påvirker ikke meldemodellens observation. Hvis
slutkontrakten er paskrig, spiller taktisk spiller også på en modeltildelt
plads; faktisk antal modelkortvalg og anvendelse registreres særskilt.
Kortmodellen kører deterministisk på CPU med `requires_grad=False` og uden for
optimizer. Dens filhash kontrolleres ved resume og evaluering.

Et nyt netværk trænes fra tilfældig initialisering, med én afsluttet givnings
terminalreward, delt value-funktion og et lille clipped policy/value-update pr.
episode. Det er en simpel prototype, ikke en valideret stærk PPO-implementering.
Der er ingen garanti for udforskning eller kalibrering. Checkpoint gemmer model,
optimizer, episodenummer, Torch-RNG, kildehash og konfiguration. Resume kræver
samme frø, kilde, reward, opsætning og kodehash, og et nyt outputbibliotek;
`--episodes` er ekstra episoder. Checkpoints publiceres atomisk, ved hver
50.000-spilsgrænse, efter højst 1.700 sekunder som standard og ved normal stop.
Kontrol sker mellem spil; igangværende spil, opdatering, grafik og filskrivning
kan forsinke tidsgrænsen. Et nedbrud midt i opdatering giver ikke et nyt sikkert
checkpoint. STOP-fil og Ctrl+C giver stop ved næste sikre grænse.

Ressourcer samples før spil, og job pauser ved 80 % RAM, 80 °C eller 90 % VRAM
og genoptager først med margin. Evalueringen standser ved grænsen. Målingerne er
ikke hårde realtidslofter. CPU bruges både til melde- og kortmodel, men GPU-status
overvåges også. Metrics flushes pr. spil og træningsgrafen indeholder reward,
pas og kontraktsucces; grafik genereres periodisk og ved afslutning.

## Kort prøve, 30. december 2026

Kilde: `E:\Whist-Numeric-GPU-20261229-02\checkpoints\episode_003046656_final_20261230T001227128610Z.pt`,
episode 3.046.656, SHA-256
`ce31468fca88e9c7b862c4b1580da11049512d664600c7d9ad04ddce7621d5b9`.
Træningens seed 1200000000 og 200 spil ligger i
`E:\Whist-Bidder-Pilot-20261230-01\train`. Af 200 tildeltes kortmodellen 60
gange, anvendtes 50 gange og undgik 10 gange paskrig. Maksimalt samplet RAM var
76,6 %, GPU 50 °C og VRAM 7,26 %. Tallene er samples, ikke kontinuerte maxima.
Frøområdet er tidligere brugt i et historisk evalueringsforsøg; denne overlapning
berører ikke den nedenstående separate meldetest.

Den parrede test anvendte 300 hidtil ubrugte meldetræningsgivninger fra seed
1900000000, samme hånd/dealer/plads og samme kortspilstildeling for de to
meldepolitikker. Øvrige pladser var taktiske. Det lærte net valgte deterministisk
pas på 300/300; taktisk melder passede 232/300 (77,3 %) og valgte 8:28, 9:19,
10:13, 11:4, 12:1, 13:3 og 7:0. Den lærte model blev aldrig melder, så dens
egen kontraktsucces og solopræstation kan ikke estimeres. Taktisk melder blev
melder 63 gange og lykkedes 12 (19,0 %, lavt antal). Som melder med makker var
11/18 vellykkede; alene 1/45. Begge grupper har lavt antal og er selekterede.

Første-pasandel efter honnørpoint (A=4, K=3, D=2, B=1):

| Håndpoint | Antal | Model | Taktisk |
| --- | ---: | ---: | ---: |
| 0–9 | 149 | 100 % | 100 % |
| 10–14 | 107 | 100 % | 75,7 % |
| 15–19 | 38* | 100 % | 5,3 % |
| 20+ | 6* | 100 % | 0 % |

`*` betyder færre end 100. Gennemsnitlig forsøgsreward var +6,86 mod -2,81 for
taktisk; parret forskel +9,67 (omtrentligt 95 % normalinterval [6,58; 12,76],
kun givningsvariation for dette ene seed/checkpoint). Taktisk vælger mange
egne esser og taber ofte alene, hvilket stærkt påvirker sammenligningen. Gammel
motorreward var henholdsvis +2,67 og +1,50; ingen af målene beviser styrke.

I alle numeriske spil, ikke kun som melder, var med-makker-succes 50/74 for
modelbordet og 56/87 for taktisk bord; alene-succes 4/140 og 5/176. Med-makker
grupperne er små, og disse grupper består af forskellige udfald, så de må ikke
tolkes som kausale effekter af makkerformen.

Pasdiagnostikken genafspiller 299 af modellens 300 pas med den laveste lovlige
talmelding tvunget ved første beslutning; resten af auktionen og deklarationen
foretages af den samme deterministiske model. Gennemsnitlig alternativ-minus-pas
var -24,89; alternativet var bedre på 49/299 givninger. For 15–19 point var
middel -10,70, bedre i 14/38; for 20+ var middel +0,92, bedre i 3/6. Den sidste
gruppe er alt for lille til at afgøre, om stærke hænder bør meldes oftere.
Den konkrete alternative melding og en endnu utrænet deklarationspolitik er
ikke optimal søgning; den høje straf og taktiske modstanderes ofte tabende
alenespil kan favorisere pas. Ét skjult udfald pr. hånd er ikke en estimeret
forventning for den enkelte hånd. Ingen modellers valg bruger skjulte kort.
Større uafhængige sæt og flere erklærings-/meldingsalternativer er nødvendige.

Et forsøg på 1.200 yderligere givninger blev afbrudt før første givning, fordi
RAM var over 80 % ved kontrol. De tomme, separate outputmapper bevares. Det
fuldførte sæt, rå par og grafik ligger under
`E:\Whist-Bidder-Pilot-20261230-01\heldout`; grupper under 100 markeres.
Se `metrics.csv`, `summary.csv`, `pass_counterfactuals.csv`, `pass_summary.csv`
og `comparison.png`. En større prøve eller ny træningskørsel kræver tilstrækkelig
ledig RAM. Ingen lang træning blev startet.

## Næste forsøg og resume

Brug et nyt seed, bibliotek og checkpoints, og undersøg især kollaps til pas,
belønningsskalaen for paskrig og den taktiske melders tendens til at kalde sig
selv. Ingen forbedring eller officiel afregning er dokumenteret. Et langt run er
et eksperiment, ikke en anbefalet produktionsmodel. Kør fra repositoryroden:

```powershell
.\.venv-cuda\Scripts\python.exe -u -m training.train_bidder `
  --card-checkpoint 'E:\Whist-Numeric-GPU-20261229-02\checkpoints\episode_003046656_final_20261230T001227128610Z.pt' `
  --run-dir 'E:\Whist-Bidder-Experiment-01' --seed 1300000000 `
  --episodes 1000000 --update-epochs 2 --max-seconds 21600 `
  --checkpoint-seconds 1700 --memory-limit 80 --gpu-temperature-limit 80 --gpu-memory-limit 90
```

Metrikker, checkpoints og `graphs\bidding.png` ligger under den nye run-mappe.
En mappe skal være ny. Resume: brug samme parametre og kode, tilføj
`--resume 'STI_TIL_CHECKPOINT.pt'`, og vælg en ny `--run-dir`. `--episodes`
angiver yderligere spil. Evaluér et valgt checkpoint på nye seedområder med
`python -m training.evaluate_bidder --bidder-checkpoint 'CHECKPOINT.pt'
--card-checkpoint 'SAMME_KORTMODEL.pt' --out 'NY_EVAL_MAPPE' --seed 1901000000
--episodes 1000`. Evalueringen måler én model mod taktisk melder og indeholder
pas-kounterfaktiske resultater; den vælger ikke et checkpoint automatisk.
