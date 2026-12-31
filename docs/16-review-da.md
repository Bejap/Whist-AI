# Revision af regler, målinger og drift – 31. december 2026

## Afsluttet kørsel: genoptagelse uden at blande versioner

Den oprindelige CPU-liga i `training-20261231-010736` stoppede via
ressourcevagten efter 18.917 af 30.000 spil. Sidste loggede måling var
79,9 % RAM, 52 °C og 8,56 % VRAM før spillet. En samtidig test brugte
utilsigtet CUDA og har sandsynligvis bidraget til RAM-stoppet. De seneste
målinger i CSV er ikke selve stopmålingen. Der er ikke startet en ny kørsel.

Genoptagelse skal bruge den oprindelige kode, ikke den reviderede liga.
Den lokale worktree på E: har revision `cae0820` med præcis de oprindelige
linjeskift. Den oprindelige kodehash er
`3567e0dfff28dfde6b16890c395428323cd4ee939abf060b6521af8a2a1c9fbe`.
Kontrolleret uden nye træningstrin: manifest, kildehash, model, optimizer,
RNG, 5.287 vundne auktioner og frosset selvkopi fra spil 15.000.
Kopiér ikke nye kildefiler ind i denne worktree. Nye ligakørsler normaliserer
linjeskift ved hashning.

**Kun til brugerens egen eventuelle genoptagelse.** Kør ikke samtidig med
andre forsøg eller en anden genoptagelse. CPU, ingen CUDA-træning. Samme
grænser: 80 % RAM, 80 °C og 90 % VRAM. Input er det afsluttende checkpoint
nedenfor; ny outputmappe med `checkpoints/`, `metrics.csv` og
`graphs/bidding.png`. Budget: højst 11.083 ekstra spil og 2.162 sekunder,
afrundet ned fra én time minus sidste loggede forbrug. STOP-fil i den nye
mappe eller Ctrl+C anmoder om sikkert stop.

```powershell
$python = 'C:\Users\Bejap\Desktop\Whist-AI-main\redesign-work\.venv-cuda\Scripts\python.exe'
$root = 'E:\Whist-Bidder-League-20261231-01'
$src = Join-Path $root 'sources-v4'
$old = Join-Path $root 'training-20261231-010736'
$checkpoint = Join-Path $old 'checkpoints\episode_000018917_final_resource_20261231T003135746977Z.pt'
$new = Join-Path $root ('resume-18917-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
Push-Location 'E:\Whist-League-Resume-cae0820'
try {
    & $python -B -u -m training.finetune_bidder `
        --init-from "$src\imitation.pt" --card-checkpoint "$src\card-3046656.pt" `
        --opponent "$src\historical-27193.pt" --opponent "$src\historical-50030.pt" `
        --resume $checkpoint --run-dir $new --seed 2073400000 `
        --episodes 11083 --max-seconds 2162 --freeze-every 5000 `
        --graph-seconds 60 --checkpoint-seconds 1600 `
        --memory-limit 80 --gpu-temperature-limit 80 --gpu-memory-limit 90
} finally {
    Pop-Location
}
```

## Hvad data viser

Kilde: de 18.917 rækker i den gamle kørsels `metrics.csv`. Dette er
træningsdiagnostik, ikke en evaluering af en fast politik.

- 11.909 første pas førte til 8.570 forsvarsroller, 3.331 makkerroller og
  kun 8 paskrige. Det er ikke tilstrækkeligt til at vælge paskrigsskala.
- Egne 7–9 gav tilsammen +8.511 i forsøgsreward på 4.722 spil. Egne 10–13
  gav −24.577,5 på 565 spil (123 hjemme). Af 150 egne 13 var 4 hjemme og
  114 var genmeldinger. Kun 5 af 91 egne alenespil lykkedes, ingen var 7.
  Disse grupper overlapper; en tabt kontrakt er ikke i sig selv bevis for,
  at pas eller et andet kald ville have været bedre.
- Ved genafspilning blev kortene genskabt fra `deal_seed` og `dealer`.
  Den registrerede melder fik slutkontrakten, og samme taktiske trumfvalg,
  kald og kortspil blev brugt. Taktikken læser ikke auktionshistorikken.
  For alle 3.700 taktiske kontrolspil var holdstik og reward præcis som
  logget. På de øvrige 1.587 spil sammenlignedes logget modelkortspil
  med denne taktiske erstatning: 872 mod 1.037 kontrakter hjemme,
  −0,55 holdstik og −4,38 i reward pr. spil (model minus taktik).
  Det viser en forskel på de valgte spil, ikke årsagen eller effekten af
  en anden træningsblanding. Den lærende melder kan rammes af dårligere
  kortspil, når den vinder auktionen, men ikke når modstanderen vinder.
- Historisk modstander 27.193 optrådte kun ved lærersæde 0/2, 50.030
  kun ved 1/3. Blandingen af bordpladser fjerner ikke denne sammenhæng.
  Et uafhængigt valg af modstander er en metodeændring, ikke implementeret.
- På de 192 parrede givninger i `holdout-2073200000` havde 128-spilsprøven
  og imitation forskellig reward på kun 2, 3 og 3 givninger pr. panel.
  Dette er samme 192 givninger, ikke 576 uafhængige observationer. Ingen
  konklusion om styrke for checkpointet ved 18.917 følger heraf.

## Rettelser og grænser

- Bordlægger afsløres efter åbningskortet. Samme vektorformat; nye
  korttrænere med Bordlægger markerer tidspunktet i konfigurationen, så
  gamle forløb ikke genoptages lydløst med en anden informationsgrænse.
  Markeringen gør ikke ældre vægte utrænede på de tidligere data.
- [Holdout](../training/holdout.py) reserverer også ubrugte forsøg i
  64-seed-blokkene og kan derfor afvise mere end det faktisk spillede.
  Nye liga- og generelle kortcheckpoints viderefører kendte træningsområder.
  Gamle filer kan mangle forhistorie. Kontrollen er ikke et globalt register
  over tidligere evalueringer; brug nye testfrø efter modelvalg.
- I nye liga-CSV'er er `success` stadig kontraktens udfald. `actor_success`
  er spillerens udfald inklusive delte sejre i paskrig. `auction` indeholder
  alle sæders meldinger; `bids` er kun egne valg. `forced_first_pass` angiver
  eneste lovlige førstevalg. Slutdata til logning er ikke modelinput.
- De historiske trænere `training.train` og `training.train_cardplay` bruger
  nu nye outputstier og eksplicit `--resume` med samme konfiguration, rolle
  og RNG. Ældre filer uden disse oplysninger er ikke eksakte resume-kilder.
- Kør `python -B -m tests.run_cpu` fra projektroden uden samtidig træning.
  Den kontrollerer kendte træningsprocesser, skjuler CUDA med `-1` og
  kontrollerer, at PyTorch ikke ser GPU'en. Et tomt miljøfelt er ikke nok
  på Windows. Almindelig unittest-discovery kan også aktivere GPU-tests.
