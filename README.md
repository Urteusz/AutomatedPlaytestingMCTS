# MiniDungeons MCTS

Deterministyczna rekonstrukcja MiniDungeons 2 przygotowana jako środowisko do
testowania agentów i implementacji Monte Carlo Tree Search. Etap map i zasad
jest zamrożony; modułem badawczym jest MCTS.

## Jak działa program

1. `MiniDungeon` czyta plik mapy oraz reguły z JSON i buduje stan początkowy.
2. `MiniDungeon.step()` wykonuje akcję bohatera, a potem deterministyczne tury NPC.
3. Stan udostępnia `legal_actions()`, `clone()`, `state_key()` i metryki gry.
4. `MonteCarloTreeSearch` (`domain/mcts.py`) nie zna MiniDungeons: działa na
   dowolnym obiekcie z interfejsem `GameState` (`legal_actions()`, `step()`,
   `clone()`, `done`, `won`, `metric_values()`), a utility persony i terminale
   tree policy dostaje z zewnątrz. `MiniDungeonSearch` (`domain/md2_search.py`)
   podpina pod niego MD2: mapę z pliku, persony, zmienne Tabeli I i ślad bohatera.
   Drzewo powstaje na klonach stanu, a liście ocenia funkcja użyteczności persony. Kryterium zejścia dostarcza
   `domain/selection_policy` — UCB1 albo formuła wyewoluowana przez GP.
5. `cli/mcts_experiment` definiuje pojedynczą próbę, a `experiment_runner`
   rozdziela je na procesy i zapisuje wznawialny CSV. Obowiązujące wyniki liczy
   `scripts/final_experiment.py` — ten sam protokół z jawnymi konwencjami pomiaru.
6. `rl/` opakowuje ten sam silnik w środowisko Gymnasium dla PPO, a `native/`
   to port silnika i MCTS do C++ (×58) dla przebiegów budżetowanych iteracjami.

```mermaid
flowchart LR
    Exp[cli/mcts_experiment] --> MCTS[domain/mcts]
    Exp --> Run[infrastructure/experiment_runner]
    Rnd[cli/random_agent] --> Env
    MCTS --> Env[domain/engine: MiniDungeon]
    MCTS --> Pers[domain/personas: utility]
    MCTS --> Pol[domain/selection_policy: UCB1 / evolved]
    Pol --> Expr[domain/expression: drzewa wyrażeń]
    Evo[domain/evolution: GP] --> Expr
    Evl[cli/evolve] --> Evo
    Evl --> Run
    Evl --> Fit[domain/gp_fitness: f = utility persony]
    Fit --> MCTS
    Evl --> Pols[(data/rules/evolved_policies.json)]
    Pols --> Pol
    Env --> Rules[(data/rules)]
    Env --> Maps[(data/maps/md2/benchmark)]
    Run --> Results[(data/results/*.csv)]
    Exp --> Traces[(data/results/*_paths.jsonl)]
    Play[frontend/game_loop] --> Env
    Heat[frontend/heatmap] --> Env
    Heat --> Traces
    Heat --> Results
    Fin[scripts/final_experiment] --> MCTS
    Fin --> Run
    RL[rl: env, train, evaluate] --> Env
    RL --> Results
    Nat[native: C++ silnik + MCTS] -. test różnicowy .-> Env
    Sel[scripts/select_runs, native_budget] --> Nat
```

Agent MCTS tworzy `MiniDungeon` bezpośrednio ze ścieżki do pliku mapy — między
algorytmem a domeną nie ma warstwy serwisowej ani repozytorium.

### Granice warstw

| Warstwa | Odpowiedzialność | Nie zna |
| --- | --- | --- |
| `domain/engine` | stan, akcje, NPC, reguły, metryki | person, MCTS, wejścia-wyjścia |
| `domain/personas` | funkcje użyteczności czterech person | drzewa MCTS |
| `domain/mcts` | węzeł, UCB1, selekcja, ekspansja, rollout, propagacja | CSV, procesów, argumentów CLI |
| `infrastructure` | kanoniczne ścieżki, ślady partii, wznawialny CSV i pula procesów | przebiegu tury, person, tree policy |
| `cli` | argumenty, definicja pojedynczej próby, formatowanie tabel | logiki potworów |
| `frontend` | rysowanie planszy, ręczna rozgrywka, heatmapy, odtwarzacz partii | reguł gry — akcje bierze z `legal_actions()` |
| `rl` | środowisko Gymnasium, trening i ocena PPO, generator map | MCTS i person poza funkcją użyteczności |

Zależności biegną do środka: `cli` woła `domain`, a `domain/mcts` woła
`domain/engine`. Silnik nie wie o istnieniu MCTS. Ewentualny adapter (np.
wizualizację) dopisuje się obok domeny, nie pod agentem.

## Jak czytać kod MCTS

Cały algorytm to jedna pętla w `MonteCarloTreeSearch._iterate()`. Reszta
`domain/mcts.py` to dwa protokoły zbudowane na tej pętli, różniące się wyłącznie
warunkiem stopu.

Jedna iteracja, w kolejności:

1. Selekcja — schodź w dół, póki węzeł jest w pełni rozwinięty:
   `node.best_child(policy)` → `policy.select(node)`. Wybór spośród
   `viable_children()`, czyli dzieci jeszcze niewyczerpanych.
2. Ekspansja — jeśli zostały nieprzetestowane akcje i gra trwa,
   `node.expand(rng)` tworzy jedno losowe dziecko na sklonowanym stanie.
3. Symulacja — `rollout()` gra 10 losowych ruchów na kopii i zwraca
   użyteczność persony (`personas.utility`). Stan węzła zostaje zamrożony.
4. Propagacja — `backpropagate()` dolicza wizytę i użyteczność każdemu
   przodkowi aż do korzenia włącznie i odświeża znacznik wyczerpania.

Dwa protokoły nad tą pętlą:

| Metoda | Budżet | Kiedy kończy | Co zwraca |
| --- | --- | --- | --- |
| `search()` | liczba iteracji | wyczerpanie budżetu albo całego drzewa | jedna akcja o najwyższej średniej użyteczności |
| `play_single_tree()` | czas, iteracje albo oba | pierwszy wygrywający węzeł drzewa albo koniec budżetu | metryki całej odegranej partii |

`play_single_tree` to protokół z artykułu: jedno drzewo na mapę, budowane aż do
znalezienia terminalnego węzła z wyjściem, potem odegranie tej sekwencji.
Zwycięstwo napotkane wyłącznie w rolloucie nie kończy szukania — losowe ruchy
symulacji nie są sekwencją do odegrania. Bez wygranej agent odgrywa sekwencję
awaryjną (`_fallback_sequence()`, tryby `utility` / `mean` / `visits`), a
`from_tree` mówi, który z tych dwóch przypadków zaszedł.

### Pojęcia pomocnicze

`TreeSpec` — tree policy deklaruje trzy rzeczy (`needs_terminals`, `pe_mode`,
`terminal_source`), a `TreeSpec.for_policy()` zbiera je raz przy tworzeniu drzewa.
Dzięki temu `Node` nie zna żadnej konkretnej polityki — dostaje gotową
specyfikację i przekazuje ją dzieciom. UCB1 zostawia wartości domyślne i nie płaci
za zmienne Tabeli I ani czasem, ani pamięcią.

`exhausted` — węzeł wyczerpany to terminalny liść albo węzeł w pełni
rozwinięty, którego wszystkie dzieci są wyczerpane. UCB1 wychodzi z martwej
gałęzi sam, dzięki członowi eksploracyjnemu; ewoluowana formuła (eq. 6–9) nie ma
takiego członu i bez tego znacznika potrafiłaby wybierać ten sam martwy liść
w nieskończoność.

`terminal_source` — zmienne Tabeli I dla ewoluowanej polityki biorą się albo
ze stanu zamrożonego w węźle (`"node"`), albo ze średniej po stanach końcowych
symulacji przechodzących przez węzeł (`"rollout"`, ta sama semantyka co `R`).
Domyślne jest `"rollout"`; uzasadnienie w `data/rules/tree_policies.json`.

## Szybki start

Silnik, MCTS i GP nie mają zewnętrznych zależności — wystarczy biblioteka
standardowa. Extras: `gui` (pygame-ce) dla frontendu, `rl` (torch, SB3) dla PPO;
port C++ wymaga `pybind11` i kompilatora C++17.

### Nowa maszyna

Potrzebny Python >= 3.11 (testowane na 3.13) i git. Wyniki z `data/results/` są
poza gitem — żeby zobaczyć raport bez liczenia, trzeba je skopiować osobno.

```powershell
git clone https://github.com/Urteusz/AutomatedPlaytestingMCTS.git
cd AutomatedPlaytestingMCTS
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Na Linuksie/macOS: `python3 -m venv .venv`, a ścieżka interpretera to
`.venv/bin/python`. Karta RTX 50xx wymaga torcha z CUDA 12.8 — przed
`requirements.txt` wykonaj
`pip install torch --index-url https://download.pytorch.org/whl/cu128`.

Sprawdzenie, że wszystko działa:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tools\validate_stage0.py
```

Port C++ jest opcjonalny (przyspiesza ewolucję GP i budżet UCB1). Wymaga
kompilatora: na Windows Visual Studio Build Tools z „Desktop development with
C++”, na Linuksie `g++`. Moduł `*.pyd`/`.so` nie jest w gicie, więc na nowej
maszynie trzeba go zbudować i sprawdzić:

```powershell
.\.venv\Scripts\python.exe native\setup.py build_ext --inplace
.\.venv\Scripts\python.exe native\difftest.py
```

Samo `pip install -e .` nie jest potrzebne — komendy używają `-m src.minidungeons...`.

Losowy agent jako punkt odniesienia:

```powershell
.\.venv\Scripts\python.exe -m src.minidungeons.cli.random_agent --map data\maps\md2\benchmark\map01.txt --trials 10 --quiet
```

Eksperyment MCTS-UCB1 według protokołu Tabeli II z artykułu:

```powershell
.\.venv\Scripts\python.exe -m src.minidungeons.cli.mcts_experiment --trials 50 --time-limit 300 --out data\results\moj_eksperyment.csv
```

Domyślnie liczy wszystkie 11 map i 4 persony; plik wyników wskazuje `--out`.
Eksperyment jest wznawialny: po przerwaniu wystarczy uruchomić identyczną
komendę, a policzone próby zostaną pominięte. `--restart` nadpisuje plik od zera.

## Raport z policzonych wyników

Wszystkie wyniki pracy w jednym pliku, bez liczenia partii od nowa:

```powershell
.\.venv\Scripts\python.exe scripts\wyniki.py
```

Skrypt czyta obowiązujące CSV i pisze `data/results/WYNIKI.md` oraz wykresy
do `data/results/wykresy/`. Każda sekcja raportu odpowiada na jedno pytanie:
Tabela II artykuł vs nasze, GP vs UCB1 i PPO vs MCTS (test Welcha na agregacie
i mapa po mapie, jak Tabele III/IV), odrębność person, mapy treningowe vs
testowe, budżet 3 mln iteracji, korelacje cech map (Pearson), krzywe GP i PPO,
heatmapy wszystkich map. Interaktywna heatmapa:
`python -m src.minidungeons.frontend.heatmap --results data\results\<plik>.csv`.

Sama Tabela II z jednego CSV:

```powershell
.\.venv\Scripts\python.exe -m src.minidungeons.cli.mcts_experiment --report-only --out data\results\ucb1_bfs.csv
```

## Pomiar z konwencjami — obowiązujące wyniki

Wynik zależy od czterech konwencji (PE w tree policy, PE w użyteczności, IC,
sekwencja awaryjna) i od tego, czy BFS do wyjścia zna portale. Wszystkie pliki
w `data/results/` policzył `scripts/final_experiment.py`, który zapisuje je
w kolumnie `search_policy`.

Obowiązujące konwencje (`pe=normalized`, `upe=normalized`, `ic=mean3`,
`fallback=visits`, `pe_portals=off`) są w jednym miejscu, `domain/md2_search.STANDARD`,
i są domyślne we wszystkich narzędziach: `cli/evolve` (a przez to
`native/evolve_native.py`), `final_experiment.py`, `native_budget.py`, `select_runs.py`,
`cli/mcts_experiment` i `rl/train`. Plik formuł niesie komplet konwencji, w których
formuły wyewoluowano, i `mcts_experiment --policy ours` gra właśnie w nich. Wznowienie
ewolucji albo eksperymentu w innych konwencjach niż już zapisane kończy się błędem.
Baseline i ewoluowane GP w tej samej konwencji (flagi są tu domyślne, podane dla
czytelności):

```powershell
.\.venv\Scripts\python.exe scripts\final_experiment.py --tag UCB1_BFS --policy ucb1 --trials 50 --time-limit 300 --pe-mode normalized --utility-pe normalized --ic-mode mean3 --fallback visits --pe-portals off --workers 12 --out data\results\ucb1_bfs.csv
.\.venv\Scripts\python.exe scripts\final_experiment.py --tag OURS_BFS_FIX --policy ours --trials 50 --time-limit 300 --pe-mode normalized --utility-pe normalized --ic-mode mean3 --fallback visits --pe-portals off --workers 12 --out data\results\ours_bfs_fix.csv
```

Formuły GP wybiera `scripts/select_runs.py` (C++, 6 map treningowych × 20
seedów, reguła `fitness`) i zapisuje je do `data/rules/evolved_policies.json`,
z którego domyślnie czyta `--policy ours`. `scripts/native_budget.py` gra UCB1
z budżetem iteracji z artykułu (3 mln).

## Ewolucja tree policy

Formułę zastępującą UCB1 wyłania programowanie genetyczne, protokołem z sekcji
VI-A artykułu: 4 persony × 3 niezależne uruchomienia × 100 generacji × 100
osobników na 5 wyspach, fitness uśredniany po sześciu mapach treningowych
(1, 2, 3, 4, 7, 10).

```powershell
.\.venv\Scripts\python.exe -m src.minidungeons.cli.evolve --workers 12
```

Fitness osobnika to użyteczność persony na koniec partii (`f_R = U_R`), a nie
osobny wzór. Partia idzie budżetem iteracyjnym, nie czasowym — czas nie jest
odtwarzalny, więc fitness liczony na nim zmieniałby się z obciążeniem maszyny.

Ewolucja jest wznawialna na poziomie uruchomienia (persona × run): ukończone
uruchomienia lądują w pliku `gp_runs*.json` w `data/results/` i po restarcie są
pomijane; przerwane liczy się od pierwszej generacji. Uruchomienia idą wszerz —
najpierw run 0 dla wszystkich person, potem run 1 — żeby przerwanie w połowie
zostawiło komplet person, a nie komplet uruchomień dla połowy person.

Dziennik generacji (`gp_generations*.csv`) ma po wierszu na generację:
`best_fitness`, `mean_fitness`, liczba unikalnych chromosomów, rozmiar i postać
najlepszej formuły.

Zwycięskie formuły przepisuje się do pliku polityk osobnym wywołaniem:

```powershell
.\.venv\Scripts\python.exe -m src.minidungeons.cli.evolve --promote
```

Wybór spośród trzech uruchomień idzie po głównej metryce persony, nie po
fitnessie — tak jak w artykule. `--promote` zapisuje formuły razem z konwencjami
ewolucji, a `--policy ours` gra je tym samym eksperymentem co baseline, w tych
konwencjach.

Ewolucja na porcie C++ (te same argumenty, ok. 60× szybciej):
`.venv\Scripts\python.exe native\evolve_native.py --workers 12`.

Mapy z generatora (`domain/mapgen.py`) są dla obu metod zwykłą mapą o nazwie `genN`
(N = ziarno): `engine.read_map` buduje je dla silnika Pythona, portu C++ i PPO.
`--generated K` dokłada do map treningowych K nowych map w każdej generacji, tak jak PPO
z `--generated` dostaje nową mapę w każdym epizodzie; `--maps` przyjmuje też stałe `genN`.
Proporcja PPO (25% benchmark, 75% generator) to `--generated 18` przy 6 mapach.

### Podział map i trening do wypłaszczenia

`domain/splits.py` dzieli mapy tak samo dla GP i PPO: trening to mapy 1, 2, 3, 4, 7, 10
i generator (ziarna od 100 000 wzwyż), walidacja to `gen0…gen29`, test to mapy 5, 6, 8,
9, 11 i `gen50000…`. Obie metody co generację / co `--eval-every` kroków grają na
walidacji, kończą trening, gdy przez `--patience` pomiarów nie poprawi się ona o
`--min-delta`, i zwracają punkt najlepszy na walidacji (`--generations` i
`--timesteps` to tylko górne limity). Ocena końcowa: `--maps map05 map06 map08 map09
map11 --test-generated N` w `mcts_experiment`, `final_experiment` i `rl.evaluate`.

## Port C++ (`native/`)

Silnik MD2, MCTS (UCB1 i formuły GP), parser formuł i fitness w C++, wołane
z Pythona przez pybind11 raz na partię. Budowa i weryfikacja przed użyciem:

```powershell
.\.venv\Scripts\python.exe native\setup.py build_ext --inplace
.\.venv\Scripts\python.exe native\difftest.py
.\.venv\Scripts\python.exe native\bench.py
```

Test różnicowy porównuje z Pythonem generator losowy, stan silnika po każdym
kroku i całe partie akcja w akcję — także `pe_portals=off` i UCB1. Szczegóły
w `native/README.md`. Przebiegi budżetowane czasem (300 s) idą w Pythonie:
szybszy kod dałby tam więcej węzłów, a nie ten sam pomiar szybciej.

## Uczenie ze wzmocnieniem (PPO)

`rl/env.py` to ta sama gra co dla MCTS: nagroda = przyrost użyteczności persony
w konwencji MCTS (+ opcjonalny bonus za wyjście), obserwacja to wycinek 39×39
wokół bohatera, nielegalne akcje maskuje MaskablePPO. Opcje: maska pętli
(`--max-wait`), tarcza przed śmiercią (`--shield`), symetrie map (`--augment`),
mapy z generatora (`--generated`, `domain/mapgen.py`), kompas do potworów, skarbów
i mikstur (`--compass`, kanały odległości BFS jak PE do wyjścia). `model.zip` to punkt
kontrolny z najwyższą użytecznością na mapach walidacyjnych, `--resume` dotrenowuje.

```powershell
.\.venv\Scripts\python.exe -m src.minidungeons.rl.train --persona runner --shield 2 --generated 0.75 --seed 0 --out data\results\ppo_gen_s0
.\.venv\Scripts\python.exe -m src.minidungeons.rl.evaluate --variant ppo_gen --personas runner --deterministic --out data\results\rl_eval\ppo_gen_argmax_runner.csv
```

Obowiązujący model to `data/results/ppo_gen/` (75% map z generatora + 6 map
treningowych GP). Ocena: 11 map × 50 prób, akcje próbkowane i argmax
(`rl_eval/ppo_gen_{sample,argmax}_<persona>.csv`, scalone przez
`scripts/merge_ppo_eval.py` do `ppo_gen_{sample,argmax}.csv`). Pozostałe warianty
(6 map, 11 map, bonus 0,25, kompas) są w `archive/`. Ślady partii obejrzy
`frontend/replay.py`. `domain/mapgen.py` bierze wymiary, gęstość i liczby obiektów tylko
z 6 map treningowych (do 24.11.2026 wymiary i gęstość szły z 11 map — tak uczony jest
`ppo_gen`).

## Koszt w krokach modelu

`model_steps` to liczba wywołań `step` na kopii stanu (zaglądanie w przyszłość, bez ruchów
samej partii). To statystyka opisowa kosztu, a nie budżet porównania metod: równy budżet
nie mówi nic o jakości, dopóki żadna metoda nie jest wypłaszczona. Porównanie metod
w krokach (dawna tabela B) leży w `archive/kod_usuniety/tabela_b_kroki/`, jego wyniki
w `archive/stare-wyniki/porzadki_2026-11-29/budzet_krokow/`.

- **MCTS**: `MonteCarloTreeSearch.model_steps` liczy ekspansje i kroki rolloutów; port C++
  liczy to samo bit w bit (`native/difftest.py`). Kolumna w `native_budget.py`.
- **PPO**: `MiniDungeonsEnv.model_steps` liczy podgląd tarczy i maski pętli; kolumna
  w `rl/evaluate.py`.

Koszt treningu dla porządku: ewolucja GP to ok. 10⁹ kroków na run, trening PPO ok. 7·10⁶.

## Okno: gra, odtwarzacz, heatmapa

Jedno okno z trzema trybami przełączanymi `F1`/`F2`/`F3` albo zakładkami u góry
panelu. Mapa jest wspólna dla trybów: `[` i `]` zmieniają ją wszędzie, więc
z gry na danej mapie przechodzi się od razu do jej heatmapy. Wymaga `pygame-ce`
(`pip install -e .[gui]`). Teksty interfejsu są w `frontend/teksty.json`;
font IBM Plex wystarczy położyć w `frontend/fonts/`, inaczej okno bierze
systemowy Segoe UI i Consolas.

```powershell
.\.venv\Scripts\python.exe -m src.minidungeons.frontend.game_loop --map data\maps\md2\benchmark\map04.txt
.\.venv\Scripts\python.exe -m src.minidungeons.frontend.replay --map map08 --persona completionist
.\.venv\Scripts\python.exe -m src.minidungeons.frontend.heatmap --map map04 --persona completionist --scale sqrt
```

Każda komenda otwiera to samo okno w innym trybie. Bez `--results` odtwarzacz
i heatmapa biorą UCB1 (`ucb1_bfs.csv`), GP (`ours_bfs_fix.csv`) i PPO
(`ppo_gen_sample.csv`) z `data/results/` razem ze śladami `*_paths.jsonl`.
Brak pliku albo partii pokazuje komunikat z następnym krokiem zamiast błędu.

| Tryb | Klawisze |
| --- | --- |
| Gra | WASD albo strzałki: ruch; klik w potwora w zasięgu: rzut oszczepem; `Z` cofa ruch; `R` od nowa; `L` legenda |
| Odtwarzacz | spacja: pauza; ← →: krok; `Home`/`End`; `Tab` agent; `P` persona; `N` próba (`Shift` wstecz); `+`/`-` tempo; klik w oś czasu przewija |
| Heatmapa | `A` agent; `P` persona; `S` skala; `1`–`9`, `0`, `-`: mapa po numerze; klik w kafel przypina odczyt; `E` zapis PNG do `data/results/wykresy/` |

Konwencje heatmapy:

- średnia jest na partię, nie na krok: kafel odwiedzony dwa razy w jednej
  partii liczy się podwójnie, więc heatmapa pokazuje też zawracanie;
- widok zbiorczy (`Śr.`) to średnia średnich po personach, żeby persona
  z dłuższymi partiami nie przesłoniła pozostałych;
- skala jest jednobarwna (wielkość koduje jasność, nie odcień); rozkład wizyt
  ma ciężki ogon, więc do rzadko odwiedzanych rejonów służą `√` i `log`;
- tabela pod skalą to średnie z CSV dla wszystkich person na tej mapie,
  wiersz pokazywanej persony jest podświetlony.

## Użycie z Pythona

```python
from src.minidungeons.domain import MiniDungeon
from src.minidungeons.domain.md2_search import MiniDungeonSearch
from src.minidungeons.domain.mcts import MonteCarloTreeSearch

# samo środowisko
state = MiniDungeon("data/maps/md2/benchmark/map04.txt")
child = state.clone()
child.step(child.legal_actions()[0])

# agent MCTS na jednej mapie
agent = MiniDungeonSearch("data/maps/md2/benchmark/map04.txt")
metrics = agent.play_single_tree("runner", time_limit_s=30.0, seed=0)

# własna gra: obiekt z legal_actions/step/clone/done/won/metric_values
agent = MonteCarloTreeSearch(my_game, utility=lambda persona, state: state.score)
metrics = agent.play_single_tree("gracz", time_limit_s=None, max_iterations=10_000)
```

## Dwie nazwy tego samego pakietu

- `src.minidungeons...` — działa wprost z katalogu repozytorium; tak importują
  testy i tak wygląda uruchamianie przez `python -m src.minidungeons...`;
- `minidungeons...` — nazwa pakietu z `pyproject.toml`, dostępna po
  `pip install -e .`, używana przez skróty `minidungeons-random`,
  `minidungeons-mcts`, `minidungeons-play` i `minidungeons-heatmap`.

Python traktuje je jak dwa osobne moduły o niezależnym stanie, więc nie należy
ich mieszać w jednym procesie; w pracy z repozytorium używa się `src.minidungeons`.

## Najważniejsze katalogi

```text
data/                         niezmienne wejścia eksperymentu
  maps/md2/benchmark/         11 map, manifest i pary portali
  maps/md2/source-images/     obrazy źródłowe i siatki kontrolne
  rules/                      parametry silnika, person i polityk (JSON)
  results/                    obowiązujące wyniki (poza gitem), po jednym na metodę:
                                UCB1  ucb1_bfs.csv (+ ucb1_native_3m.csv, budżet 3 mln)
                                GP    ours_bfs_fix.csv, gp_runs_bfs_fix.json,
                                      gp_generations_bfs_fix.csv
                                PPO   ppo_gen/ (modele, krzywe), rl_eval/ppo_gen_*,
                                      ppo_gen_{sample,argmax}.csv
                              ślady *_paths.jsonl obok CSV; raport WYNIKI.md
                              i wykresy/ ze scripts/wyniki.py
docs/
  rules/                      zasady gry i decyzje rekonstrukcyjne
  project/                    plan pracy inżynierskiej
  reference/articles/         publikacje źródłowe
  benchmark.md                walidacja i niepewności rekonstrukcji map
src/minidungeons/
  domain/                     silnik gry, persony, reguły, MCTS i ewolucja GP
  infrastructure/             ścieżki, ślady partii, runner eksperymentów
  cli/                        programy konsolowe: agent losowy, eksperyment, ewolucja
  rl/                         PPO: środowisko, trening, ocena, generator map
  frontend/                   pygame, wymaga extras `gui`:
                                game_loop.py — ręczna rozgrywka
                                heatmap.py   — heatmapa odwiedzin
                                replay.py    — odtwarzacz partii ze śladów
native/                       port C++ silnika i MCTS, test różnicowy, benchmark
scripts/                      przebiegi, z których pochodzą obowiązujące wyniki
tests/                        testy według warstw
tools/                        walidator zamrożonego benchmarku
archive/                      materiał pomocniczy (poza gitem)
```

## Testy i walidacja

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tools\validate_stage0.py
.\.venv\Scripts\python.exe native\difftest.py
.\.venv\Scripts\ruff.exe check src tests tools scripts native
```

## Dokumentacja

| Dokument | Odpowiada na pytanie |
| --- | --- |
| [Zasady gry](docs/rules/game-rules.md) | jak działa MiniDungeons 2, jakie są metryki i persony |
| [Decyzje rekonstrukcyjne](docs/rules/decisions.md) | co wzięliśmy z publikacji, a co rozstrzygnęliśmy sami i dlaczego |
| [Weryfikacja niejasności](docs/rules/odpowiedz_niejasnosci_md2.md) | które niejasności MD2 potwierdzają się w źródłach |
| [Benchmark map](docs/benchmark.md) | skąd wzięło się 11 map, jak je zwalidowano i czego nie da się ustalić pewnie |
| [Plan pracy](docs/project/roadmap.md) | co jest zrobione, co zostało i w jakim terminie |

Publikacje źródłowe: `docs/reference/articles/`.
