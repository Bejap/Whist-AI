# Plan: tre modeller til Esmakker Whist

## Beslutning

Der skal være tre modeller i alt: én kortspiller til talkontrakter 7–13,
én kortspiller til Sol, ren sol, bordlægger og paskrig, og senere én
meldemodel. Hver kortspiller skal håndtere sine relevante roller. Der trænes
ikke en separat model pr. rolle. De hidtidige checkpoints bevares, men de nye
forsøg starter fra tilfældige vægte efter brugerens ønske.

## Information og regler

Kortspillerne får kun lovlige observationer og handlinger. Melderens makker er
ikke offentlig før det meldte es eller den meldte konge spilles; ejeren kan se
kortet på sin egen hånd. Meld en konge, hvis melder har alle fire esser.
Bordlæggerens hånd er offentlig. Ved tab stopper Sol, ren sol og bordlægger
efter det afgørende stik. Spilleren efter dealeren spiller først ud.

Anbefalingen er at bevare offentlige meldinger og meldehistorik som input til
talkontraktspilleren: De er lovlige informationer og kan hjælpe med at udlede
kortfordeling og styre risiko. Ønsket om flest stik kræver ikke i sig selv at
størrelsen skjules. For nulspilleren er kontrakttypen nødvendig, fordi grænser
og mål varierer. Denne anbefaling kan ændres uden at genbruge en model, der er
trænet med skjult information.

De nuværende faste træningsscenarier springer selve melderunden over: Selve
kontrakten er synlig, men meldehistorikken er tom. Input understøtter en reel
meldehistorik, men modellen er endnu ikke trænet til at udlede information af
den. Realistiske lovlige meldinger er et særskilt kommende arbejde.

## Talkontraktspiller

Træn én model på melder, makker og modstander på 7–13. Beløn flere stik til
spillerens eget hold; forsvarerne belønnes for egne holdstik. Syv eller flere
holdstik er et særskilt målepunkt, ikke en grænse hvor yderligere stik ophører
med at tælle. Rapportér også den faktiske kontrakts succes: syv stik opfylder
en 7-melding, men ikke nødvendigvis en 8–13-melding. Sammenlign på ens faste
kortgivninger pr. kontrakt og rolle; rapportér gennemsnitlige holdstik,
andel med mindst syv stik, kontraktsucces og relevant træningsreward.
Første eksperiment bruger `--reward-target team-tricks` og den centrerede
træningsreward `egne holdstik - 6,5`. Syv holdstik giver altså +0,5, otte giver
+1,5 osv. For en forsvarer tælles forsvarernes stik. Dette er et træningsmål,
ikke officiel pointafregning. Modellen starter fra nye vægte; import af gamle
vægte til dette mål afvises, men checkpoint fra samme mål kan genoptages.

## Nulkontraktspiller

Én model trænes som melder og forsvarer i de tre nolo-kontrakter og som
individuel spiller i paskrig. Succesgrænserne og de tidlige afslutninger skal
respekteres. Paskrig er et selvstændigt scenarie uden melderhold, selv om det
rutes til samme model. Brug både plausible og svære hænder; et egnethedsindeks
er scenarieudvælgelse, aldrig en begrænsning af lovlige hænder.

## Meldemodel senere

Når kortspillerne er evalueret, trænes en meldemodel på lovlige meldinger,
herunder pas, trumf og makkerkort. En af de fastfrosne kortspillere gennemfører
kontrakten, og meldemodellen modtager belønning baseret på resultatet. Evaluér
også mod alternativer på samme hænder; en svag kortspiller kan ellers få gode
meldinger til at se dårlige ud. Meldemodellen er ikke en del af første træning.

## Sikker udførelse

Før længere træning: test regler, informationsgrænser, reward og genoptagelse;
kør små prøver og sammenlign mod faste baselines. Brug separate mapper,
checkpoints for hver 50.000 episoder og senest 30 minutter, tidsgrænse og
ressourceovervågning. Vælg ikke bedste checkpoint alene efter alder. E: kan
bruges til nye resultater; gamle resultater på C: og E: røres ikke.

Træningsreward er ikke verificeret faktisk pointafregning. Ingen træningsmetode
kan garantere en menneskestærk model; fremskridt skal måles mod baselines og
senere mod menneskeligt spil.
