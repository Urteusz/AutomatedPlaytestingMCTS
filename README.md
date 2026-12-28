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
   rozdziela je na procesy i zapisuje wznawialny CSV (`run.py mcts`).
6. `rl/` opakowuje ten sam silnik w środowisko Gymnasium dla PPO, a `native/`
   to port silnika, MCTS i środowiska PPO do C++ dla przebiegów budżetowanych
   iteracjami i treningu PPO (pomiar szybkości: `native/README.md`).

```mermaid
flowchart LR
    Exp[cli/mcts_experiment] --> MCTS[domain/mcts]
    Exp --> Run[infrastructure/experiment_runner]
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
    Play[frontend/app: gra, odtwarzacz, heatmapa] --> Env
    Heat[frontend/heatmap] --> Play
    Heat --> Traces
    Heat --> Results
    RL[rl: env, train, evaluate, lookahead] --> Env
    RL --> Results
    Nat[native: C++ silnik + MCTS + środowisko PPO] -. test różnicowy .-> Env
    RL --> Nat
    Sel[scripts/select_runs, native_budget] --> Nat
    Pot[scripts/czesc_b: potok części B] --> Evl
    Pot --> RL
    Pot --> Sel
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

## Jedno wejście: `run.py`

Wszystko uruchamia się jedną komendą. Bez argumentów wypisuje listę komend,
`KOMENDA --help` pokazuje opcje.

```powershell
.\.venv\Scripts\python.exe run.py
```

| Komenda | Co robi | Co zapisuje |
| --- | --- | --- |
| `gra` | okno: gra ręczna (F1), odtwarzacz partii (F2), heatmapa (F3) | - |
| `testy` | wszystkie testy jednostkowe | - |
| `mapy` | walidacja zamrożonych map benchmarku | - |
| `mcts` | UCB1 albo GP w protokole artykułu (300 s na partię) | `data/results/<--out>.csv` + `_paths.jsonl` |
| `mcts-natywny` | UCB1 albo GP w C++ przy budżecie iteracji | `data/results/<--out>.csv` |
| `ewolucja` | ewolucja tree policy GP (C++), wznawialna | `gp_runs_*.json`, `gp_generations_*.csv` |
| `wybor` | wybór formuły spośród runów ewolucji | `data/rules/<--policies-out>.json` |
| `ppo-trening` | trening MaskablePPO jednej persony | `data/results/<--out>/<persona>/` |
| `ppo-ocena` | ocena modelu PPO | `data/results/rl_eval/*.csv` |
| `lookahead` | PPO z lookaheadem modelem gry | `data/results/lookahead/*.csv` |
| `wrazliwosc` | wpływ założeń rekonstrukcji: wariant reguł kontra bazowe (PPO, UCB1) | `data/results/wrazliwosc.csv`, `wrazliwosc_reguly/` |
| `analiza-gry` | dowody dla rozdziału o grze: mapy wobec artykułu, MD2 Fig. 1, częstość sytuacji z założeń, generator | `data/results/analiza_gry.md` |
| `czesc-b` | cały potok części B: ewolucja GP, treningi PPO, oceny, lookahead, raport; wznawialny, `--status`, `--stop` | pliki części B z tabeli niżej, dzienniki w `data/results/czesc_b/` |
| `raport` | raport ze wszystkich wyników | `data/results/WYNIKI.md`, `wykresy/` |
| `natywny-build`, `natywny-test` | kompilacja portu C++ i test różnicowy C++ == Python | `native/*.pyd` |

Eksperymenty i ewolucja są wznawialne: ta sama komenda pomija policzone próby,
`--restart` liczy od zera. Wznowienie w innych konwencjach niż zapisane jest odrzucane.

## Instalacja

Python >= 3.11 (testowane na 3.13). Silnik, MCTS i GP nie mają zależności poza
biblioteką standardową; `pygame-ce` potrzebne do okna, torch i SB3 do PPO, `pybind11`
i kompilator C++17 do portu C++ (ewolucja, budżet iteracji, trening PPO; bez niego
`ppo-trening --engine python`).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py natywny-build
.\.venv\Scripts\python.exe run.py natywny-test
.\.venv\Scripts\python.exe run.py testy
```

Karta RTX 50xx wymaga torcha z CUDA 12.8 (`pip install torch --index-url
https://download.pytorch.org/whl/cu128` przed `requirements.txt`). Wyniki z
`data/results/` są poza gitem.

## Wyniki: co jest gdzie i skąd pochodzi

Raport `data/results/WYNIKI.md` (`run.py raport`) czyta wyłącznie pliki z tabel niżej.
Konwencje każdego ramienia są w kolumnie `search_policy` CSV; obowiązujące są w
`domain/md2_search.STANDARD` (`pe=normalized`, `upe=normalized`, `ic=mean3`,
`fallback=visits`, `pe_portals=off`) i są domyślne we wszystkich komendach.

**Część A — replikacja artykułu** (11 map benchmarku, protokół artykułu: GP uczone
na mapach 1, 2, 3, 4, 7, 10 i oceniane na wszystkich 11, 50 prób, 300 s):

| Plik | Komenda |
| --- | --- |
| `gp_runs_bfs_fix.json`, `gp_generations_bfs_fix.csv` | `ewolucja --runs 10 --generations 100 --val-maps 0 --patience 0 --workers 14 --out data/results/gp_runs_bfs_fix.json --log data/results/gp_generations_bfs_fix.csv` |
| `data/rules/evolved_policies.json` | `wybor --runs data/results/gp_runs_bfs_fix.json --budget 50000 --policies-out data/rules/evolved_policies.json` |
| `ucb1_bfs.csv` | `mcts --policy ucb1 --workers 8 --out data/results/ucb1_bfs.csv` |
| `ours_bfs_fix.csv` | `mcts --policy ours --workers 12 --out data/results/ours_bfs_fix.csv` |
| `ucb1_native_3m.csv` | `mcts-natywny --iterations 3000000 --trials 50 --out data/results/ucb1_native_3m.csv` |
| `ours_native_3m.csv` | to samo z `--policies data/rules/evolved_policies.json`; przerwane po 465 partiach, raport go nie czyta |
| `*_c_combined*` | to samo dla Completionista z IC w definicji artykułu (`--ic-mode combined` w ewolucji, plik formuł `evolved_policies_c_combined.json` w `mcts --policies`) |

**Część B — mapy niewidziane** (`domain/splits.py`: trening 1, 2, 3, 4, 7, 10 + generator
z ziaren >= 100 000, walidacja `gen0..29`, test 5, 6, 8, 9, 11 + `gen50000..50199`;
trening do wypłaszczenia walidacji, wynik = punkt najlepszy na walidacji).

Wszystkie pliki tej tabeli liczy jedna komenda, `run.py czesc-b`. Pomija gotowe zadania,
więc po przerwaniu uruchamia się ją tak samo; `--status` pokazuje postęp, `--stop`
zatrzymuje, `--dry-run` wypisuje brakujące komendy. Trening w toku leży w
`data/results/_w_toku/` i trafia na miejsce dopiero po regule stopu.

| Plik | Komenda |
| --- | --- |
| `gp_gen_runs.json`, `gp_gen_policies.json` | `ewolucja --runs 10 --generations 500 --generated 18 --val-maps 30 --patience 75 --out data/results/gp_gen_runs.json --log data/results/gp_gen_generations.csv --promote --policies-out data/results/gp_gen_policies.json` (najpierw bez `--promote`) |
| `gp_split_*` | jak wyżej z `--generated 0` |
| `gp_gen_test.csv`, `gp_split_test.csv` | `mcts-natywny --iterations 2000 --policies data/results/gp_gen_policies.json --out ...` dwa razy do tego samego pliku: `--maps --test-generated 200 --trials 1` i `--maps map05 map06 map08 map09 map11 --trials 50` |
| `ucb1_test.csv`, `ucb1_test_2k.csv` | `mcts-natywny` bez `--policies`, `--iterations 3000000` (tylko mapy gen) i `2000` |
| `ppo_genval_s{0,1,2}/` | `ppo-trening --persona P --seed S --generated 0.75 --shield 2 --out data/results/ppo_genval_sS` |
| `ppo_split_s{0,1,2}/` | jak wyżej bez `--generated` |
| `ppo_pbonus_s{0,1}/` | jak `ppo_genval` z `--bonus persona` (MK, TC, C) |
| `rl_eval/<wariant>_test_{gen,bench}.csv` | `ppo-ocena --variant ppo_genval_s0 --maps --test-generated 200 --trials 1` (gen) i `--maps map05 map06 map08 map09 map11 --trials 50` (bench) |
| `lookahead/gen/*.csv` | `lookahead --variants ppo_genval_s0 [ppo_genval_s1 ...] --persona P --test-generated 200 --horizon 40 --out ...`; kontrola bez sieci: `--options-from ppo_genval_s0 --random K` |
| `lookahead/bench/*.csv` | to samo z `--maps map05 map06 map08 map09 map11` |
| `lookahead/eval/*.csv` | `ppo-ocena` z `--shield 4/6`, `--deterministic` i modele `ppo_pbonus` |

**Wrażliwość na założenia rekonstrukcji** (mapy testowe części B, partie sparowane: ten sam
agent i ziarno w regułach bazowych i w wariancie zmieniającym jedno założenie z
`docs/rules/decisions.md`):

| Plik | Komenda |
| --- | --- |
| `wrazliwosc.csv`, `wrazliwosc_reguly/*.json` | `wrazliwosc` (PPO `ppo_genval_s0` i UCB1 w Pythonie, 100 tys. iteracji); tabela: `wrazliwosc --report`. Warianty narożników, remisu, wyjścia i pułapki (20.12) dla MCTS: `wrazliwosc --agents mcts --test-generated 100` |
| `analiza_gry.md` | `analiza-gry`: układ 11 map, ściany i liczebności wobec rysunków artykułu MCTS, poziom z MD2 Fig. 1 w każdym wariancie reguł, odtworzenie zapisanych partii (`*_paths.jsonl`) z częstością sytuacji objętych założeniami, generator `genN`; czyta też `wrazliwosc.csv`; rysuje `docs/inzynierka/rysunki/poziomy_generatora.png` |

`model_steps` (wywołania `step` na kopii stanu: ekspansje i rollouty MCTS, tarcza,
maska pętli i rollouty PPO) to statystyka kosztu, nie budżet porównania metod.

## Okno: gra, odtwarzacz, heatmapa

`run.py gra` otwiera jedno okno z trzema trybami (`F1`/`F2`/`F3`). Mapa jest wspólna
dla trybów: `[` i `]` zmieniają ją wszędzie. Odtwarzacz i heatmapa biorą UCB1
(`ucb1_bfs.csv`), GP (`ours_bfs_fix.csv`) i PPO (`rl_eval/ppo_genval_s0_test_bench.csv`,
tylko mapy testowe) razem ze śladami `*_paths.jsonl`.

| Tryb | Klawisze |
| --- | --- |
| Gra | WASD albo strzałki: ruch; klik w potwora w zasięgu: rzut oszczepem; `Z` cofa ruch; `R` od nowa; `L` legenda |
| Odtwarzacz | spacja: pauza; ← →: krok; `Home`/`End`; `Tab` agent; `P` persona; `N` próba (`Shift` wstecz); `+`/`-` tempo; klik w oś czasu przewija |
| Heatmapa | `A` agent; `P` persona; `S` skala; `1`–`9`, `0`, `-`: mapa po numerze; klik w kafel przypina odczyt; `E` zapis PNG do `data/results/wykresy/` |

## Użycie z Pythona

```python
from src.minidungeons.domain import MiniDungeon
from src.minidungeons.domain.md2_search import MiniDungeonSearch
from src.minidungeons.domain.mcts import MonteCarloTreeSearch

state = MiniDungeon("data/maps/md2/benchmark/map04.txt")
agent = MiniDungeonSearch("data/maps/md2/benchmark/map04.txt")
metrics = agent.play_single_tree("runner", time_limit_s=30.0, seed=0)

# własna gra: obiekt z legal_actions/step/clone/done/won/metric_values
agent = MonteCarloTreeSearch(my_game, utility=lambda persona, state: state.score)
metrics = agent.play_single_tree("gracz", time_limit_s=None, max_iterations=10_000)
```

Z repozytorium importuje się `src.minidungeons`; `minidungeons` (po `pip install -e .`)
to w Pythonie osobny moduł z osobnym stanem — nie mieszać w jednym procesie.

## Katalogi

```text
run.py                  jedno wejście do wszystkich komend
data/maps/md2/          11 map benchmarku, pary portali, obrazy źródłowe
data/rules/             parametry silnika, person i plików formuł GP (JSON)
data/results/           wyniki (poza gitem), tabele wyżej; raport WYNIKI.md, wykresy/
src/minidungeons/
  domain/               silnik, persony, MCTS, GP, generator i podział map
  infrastructure/       ścieżki, ślady partii, wznawialny CSV, pula procesów
  cli/                  eksperyment MCTS, ewolucja GP
  rl/                   PPO: środowisko, trening, ocena, lookahead
  frontend/             okno pygame
native/                 port C++ silnika, MCTS i środowiska PPO, test różnicowy
scripts/                potok części B, budżet iteracji w C++, wybór formuł, analizy, raport
scripts/raport/         moduły raportu: dane, statystyka, tabele, wykresy, część A i B
tools/                  walidator map benchmarku
tests/                  testy według warstw
docs/                   zasady gry, decyzje rekonstrukcyjne, plan pracy, artykuły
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
