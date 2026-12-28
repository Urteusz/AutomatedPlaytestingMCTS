# `native/` — silnik MD2, MCTS i środowisko PPO w C++

Port ścieżek budżetowanych **iteracjami albo krokami**, a nie czasem:
`gp_fitness.evaluate_playthrough` (jedna partia MCTS na jednej mapie) i `rl/env.py`
(krok środowiska PPO). Reguły, persony i mapy czyta z `data/`, niczego nie powiela.

## Zmierzona szybkość (27.12.2026, Ryzen 7 7700, RTX 5070)

Jeden rdzeń, iteracje MCTS na sekundę. „Pierwsza wersja" to port sprzed optymalizacji;
wyniki partii są w obu identyczne.

| Zestaw | pierwsza wersja | obecna | zysk |
| --- | ---: | ---: | ---: |
| formuły GP, 2 tys. iteracji (fitness) | 111 600 | 598 900 | ×5,4 |
| formuły GP części A, 2 tys. iteracji | 121 700 | 624 000 | ×5,1 |
| formuły GP, 50 tys. iteracji | 8 700 | 59 000 | ×6,8 |
| UCB1, 2 tys. iteracji | 238 000 | 874 000 | ×3,7 |
| UCB1, 300 tys. iteracji | 308 000 | 642 000 | ×2,1 |

Python na formułach GP (12 partii po 2 tys. iteracji): 1 057 iteracji/s wobec 384 233 w C++,
czyli ×364 (pomiar przy obciążonej maszynie, obie strony w tych samych warunkach).

Trening PPO: 1 874 kroków/s ze środowiskiem w Pythonie (12 procesów) i 2 818 w C++ (jeden
proces). W C++ resztę czasu bierze PyTorch. Większy zysk daje to, że rdzenie są wolne:
cztery treningi naraz dają razem ok. 4 700 kroków/s, a obok liczy się ewolucja GP.

Skąd zysk: tablice najkrótszych ścieżek i ruchów A\* liczone raz na mapę, stan gry
z maską bitową obiektów, węzły w blokach pamięci bez alokacji na węzeł, zapamiętana ocena
dziecka i wsadowe liczenie formuły (AVX2) w propagacji.

## Budowa

```bash
pip install pybind11 setuptools
```

```bash
python native/setup.py build_ext --inplace
```

Moduł ląduje jako `native/md2native*.pyd` (Windows) albo `.so` (Linux).
Wymaga kompilatora z C++17 — na Windows Visual Studio Build Tools.

## Weryfikacja — uruchom PRZED użyciem wyników

```bash
python native/difftest.py
```

Test różnicowy, od najtańszego do rozstrzygającego:

1. **generator losowy**: `randbelow` z C++ wobec `random.Random(seed)._randbelow`,
2. **silnik**: te same losowe akcje po obu stronach, porównanie stanu po **każdym** kroku
   (14 map × 20 przebiegów),
3. **cała partia**: `evaluate_playthrough` po obu stronach dla GP, UCB1 i budżetu w krokach;
   użyteczność na dokładną równość `float` i **odegrana sekwencja akcji co do akcji**.

Identyczna sekwencja akcji oznacza, że zgadza się losowanie, reguły, selekcja, ekspansja,
rollout i propagacja naraz. Środowisko PPO sprawdza `tests/rl/test_native_vec.py`:
obserwacja, maska, nagroda i koniec epizodu po każdym kroku. Stan na 27.12.2026: wszystko
zgodne.

## Kto z tego korzysta

`run.py ewolucja` (`evolve_native.py`), `mcts-natywny`, `wybor`, `ppo-trening` (`--engine
native`, domyślnie) i `czesc-b`. Wyniki części A przy 300 s na partię liczył Python.

## Co jest w środku

| plik | co |
| --- | --- |
| `src/pyrandom.hpp` | MT19937 z semantyką CPythona (`init_by_array`, `getrandbits`, `_randbelow`) |
| `src/engine.hpp/.cpp` | reguły MD2: ruch, kolizje, potwory, portale, pułapki, LOS, BFS/A\* |
| `src/expr.hpp` | parser formuł z priorytetami Pythona + ewaluator postfiksowy |
| `src/mcts.hpp` | drzewo, selekcja, rollout, backpropagacja, trzy warianty sekwencji awaryjnej |
| `src/rl_env.hpp` | środowisko PPO: obserwacja, nagroda, tarcza, maska pętli |
| `src/module.cpp` | granica pybind11 — **jedno przejście na partię** (PPO: na krok 12 środowisk) |
| `mdnative.py` | wrapper: czyta `data/rules/` i `data/maps/`, buduje `Level` raz na mapę |

Dwie decyzje, które dają większość zysku:

* **granica na poziomie partii, nie iteracji.** Zmierzone w projekcie: przejście
  Python↔C++ kosztuje 29 ns, a iteracja robi ich ~800 — port pojedynczej funkcji
  dawał ×1,19. Tu granica jest przekraczana raz na partię, więc jej koszt znika.
* **tablica LOS liczona raz na mapę.** Widoczność zależy wyłącznie od terenu
  (postacie nie zasłaniają), więc `ncells × ncells` bitów wystarczy policzyć przy
  budowie poziomu. W Pythonie DDA chodzi przy każdym pytaniu o widoczność.

Reguł ani person moduł nie ma u siebie — czyta `data/rules/md2_rules.json`
i `data/rules/personas.json` przez wrapper. Wagi person wchodzą w oryginalnej
kolejności z JSON-a, bo suma zmiennoprzecinkowa nie jest przemienna i inna
kolejność dałaby inny ostatni bit.

## Ograniczenia

* **Mapa do 254 kafli, 24 NPC i 64 obiektów** (`MAX_CELLS`, `MAX_NPCS`, `MAX_OBJECTS`
  w `engine.hpp`). Największa mapa benchmarku ma 220 kafli i 12 NPC. Przy większej mapie
  moduł rzuca wyjątek, nie liczy po cichu źle.
* Wymaga procesora z AVX2 (`setup.py`).
* Środowisko PPO nie ma kompasu ani wariantów reguł; do nich jest `--engine python`.
* Budżet czasowy jest z natury nieodtwarzalny — tak samo jak w Pythonie.
  Fitness GP liczy się na iteracjach właśnie dlatego.
