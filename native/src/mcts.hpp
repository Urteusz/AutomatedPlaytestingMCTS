// MCTS i fitness - port `domain/mcts.py`, `domain/personas.py` i
// `domain/gp_fitness.py`.
//
// Konwencje (`utility_pe`, `ic_mode`) odpowiadaja `engine.Conventions`: wchodza
// i do nagrody propagowanej w drzewie, i do terminali, i do fitnessu na koncu
// partii. Wagi person przychodza z `personas.json` w oryginalnej kolejnosci,
// bo suma zmiennoprzecinkowa nie jest przemienna.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "engine.hpp"
#include "expr.hpp"
#include "pyrandom.hpp"

namespace md2 {

constexpr int MAX_ACTIONS = 4 + MAX_NPCS;

enum MetricId {
    M_PROXIMITY = 0, M_STEPS = 1, M_MONSTER_RATIO = 2, M_TREASURE_RATIO = 3,
    M_POTION_RATIO = 4, M_INTERACTIVE_RATIO = 5, M_HEALTH_LEFT = 6, M_TURNS = 7,
    M_JAVELINS = 8, M_TELEPORTS = 9, M_TRAPS = 10, M_MINITAUR_KNOCKOUTS = 11,
    M_REACHED_EXIT = 12, M_DIED = 13, M_INTERACTIVE_NON_MONSTER = 14,
};

struct Conventions {
    int utility_pe = 0;  // 0 binary, 1 normalized, 2 manhattan
    int ic_mode = 0;     // 0 combined, 1 mean3
    int pe_mode = 0;     // 0 binary, 1 normalized, 2 manhattan, 3 graded
};

struct PersonaSpec {
    std::vector<std::pair<int, double>> weights;  // kolejnosc z personas.json
    double death_penalty = 5.0;
    int core_metric = M_REACHED_EXIT;
};

inline double patched_proximity(const State& state, int utility_pe) {
    if (utility_pe == 1) return state.proximity_normalized();
    if (utility_pe == 2) return state.proximity_manhattan();
    return state.proximity_binary();
}

inline double patched_interactive(const State& state, int ic_mode) {
    if (ic_mode == 1) {
        return (state.monster_ratio() + state.potion_ratio() + state.treasure_ratio()) / 3.0;
    }
    return state.interactive_ratio_combined();
}

inline double resolve_pe(const State& state, int pe_mode) {
    switch (pe_mode) {
        case 1: return state.proximity_normalized();
        case 2: return state.proximity_manhattan();
        case 3: return state.proximity_graded();
        default: return state.proximity_binary();
    }
}

inline double metric_value(const State& state, int metric, const Conventions& conventions) {
    switch (metric) {
        case M_PROXIMITY: return patched_proximity(state, conventions.utility_pe);
        case M_STEPS: return static_cast<double>(state.metrics.steps);
        case M_MONSTER_RATIO: return state.monster_ratio();
        case M_TREASURE_RATIO: return state.treasure_ratio();
        case M_POTION_RATIO: return state.potion_ratio();
        case M_INTERACTIVE_RATIO: return patched_interactive(state, conventions.ic_mode);
        case M_HEALTH_LEFT: return static_cast<double>(state.hero_hp);
        case M_TURNS: return static_cast<double>(state.metrics.turns);
        case M_JAVELINS: return static_cast<double>(state.metrics.javelins);
        case M_TELEPORTS: return static_cast<double>(state.metrics.teleports);
        case M_TRAPS: return static_cast<double>(state.metrics.traps);
        case M_MINITAUR_KNOCKOUTS: return static_cast<double>(state.metrics.minitaur_knockouts);
        case M_REACHED_EXIT: return state.metrics.reached_exit ? 1.0 : 0.0;
        case M_DIED: return state.metrics.died ? 1.0 : 0.0;
        default:
            return State::ratio(state.metrics.potions + state.metrics.treasures,
                                state.level->initial_potions + state.level->initial_treasures);
    }
}

inline double utility(const State& state, const PersonaSpec& persona,
                      const Conventions& conventions) {
    double score = 0.0;
    for (const auto& entry : persona.weights) {
        score += metric_value(state, entry.first, conventions) * entry.second;
    }
    if (state.metrics.died) score -= persona.death_penalty;
    return score;
}

inline void terminal_values(const State& state, const Conventions& conventions, double* out) {
    out[T_ST] = static_cast<double>(state.metrics.steps);
    out[T_PE] = patched_proximity(state, conventions.utility_pe);
    out[T_PD] = state.potion_ratio();
    out[T_TO] = state.treasure_ratio();
    out[T_MTK] = static_cast<double>(state.metrics.minitaur_knockouts);
    out[T_MS] = state.monster_ratio();
    out[T_JT] = static_cast<double>(state.metrics.javelins);
    out[T_HL] = static_cast<double>(state.hero_hp);
    out[T_TU] = static_cast<double>(state.metrics.teleports);
    out[T_TS] = static_cast<double>(state.metrics.traps);
    out[T_IC] = patched_interactive(state, conventions.ic_mode);
    if (conventions.pe_mode != 0) out[T_PE] = resolve_pe(state, conventions.pe_mode);
    out[T_HL] /= static_cast<double>(state.level->rules.hero_max_hp);
}

// Akcje wezla leza w `Tree::slots_`: najpierw numery dzieci, za nimi akcje jeszcze
// nieprzetestowane (rozwiniecie akcji zwalnia miejsce na numer dziecka). Stan gry i sumy
// zmiennych formuly sa osobno, zeby selekcja i propagacja czytaly jak najmniej pamieci.
struct Node {
    double total_utility = 0.0;
    double score = 0.0;  // formula GP dla tego wezla; zmienia sie tylko przy propagacji
    int visits = 0;
    int parent = -1;
    int best_child = -1;  // dziecko o najwyzszym `score` (tylko formula GP)
    std::uint32_t slots = 0;
    ActionCode action = -1;
    bool exhausted = false;
    std::uint8_t untried_count = 0;
    std::uint8_t child_count = 0;
};

// Elementy w blokach: bez kopiowania calego drzewa przy powiekszaniu i ze stalymi adresami.
template <typename Item>
class Pool {
public:
    Item& operator[](int index) { return blocks_[index >> SHIFT][index & MASK]; }
    const Item& operator[](int index) const { return blocks_[index >> SHIFT][index & MASK]; }
    std::size_t size() const { return size_; }
    Item& append() {
        if ((size_ & MASK) == 0) blocks_.push_back(std::make_unique<Item[]>(MASK + 1));
        return (*this)[static_cast<int>(size_++)];
    }

private:
    static constexpr int SHIFT = 10;
    static constexpr int MASK = (1 << SHIFT) - 1;
    std::vector<std::unique_ptr<Item[]>> blocks_;
    std::size_t size_ = 0;
};

struct Outcome {
    Metrics metrics;
    double hero_hp = 0.0;
    long long iterations = 0;
    long long model_steps = 0;  // wywolania step() modelu przy budowie drzewa
    bool from_tree = false;
    std::vector<ActionCode> sequence;
};

class Tree {
public:
    Tree(const Level& level, const Program& program, int policy_kind,
         const PersonaSpec& persona, const Conventions& conventions)
        : level_(level), program_(program), policy_kind_(policy_kind),
          persona_(persona), conventions_(conventions) {
        env_.reset(level);
        bool used[TERMINAL_COUNT] = {false};
        if (policy_kind_ == 0) {
            for (const Instruction& instruction : program.code) {
                if (instruction.op == OP_VAR) used[instruction.var] = true;
            }
        }
        for (int t = 0; t < TERMINAL_COUNT; ++t) {
            if (used[t]) used_terminals_[used_count_++] = t;
        }
        make_node(env_, -1, -1);
    }

    Outcome play_single_tree(long long max_iterations, double time_limit_s, int fallback,
                             long long max_steps = 0) {
        PyRandom rng(static_cast<std::uint64_t>(seed_));
        std::vector<ActionCode> winning;
        bool has_winning = false;
        long long iterations =
            build_tree(rng, max_iterations, time_limit_s, max_steps, winning, has_winning);

        Outcome outcome;
        outcome.iterations = iterations;
        outcome.model_steps = model_steps_;
        outcome.from_tree = has_winning;
        outcome.sequence = has_winning ? winning : fallback_sequence(fallback);
        for (ActionCode action : outcome.sequence) {
            if (env_.done) break;
            env_.step(action);
        }
        outcome.metrics = env_.metrics;
        outcome.hero_hp = env_.hero_hp;
        return outcome;
    }

    void set_seed(int seed) { seed_ = seed; }
    const State& env() const { return env_; }
    std::size_t node_count() const { return nodes_.size(); }

private:
    const Level& level_;
    const Program& program_;
    int policy_kind_;
    PersonaSpec persona_;
    Conventions conventions_;
    State env_;
    Pool<Node> nodes_;
    Pool<State> states_;           // stan gry w wezle o tym samym numerze
    std::vector<double> sums_;     // `used_count_` sum zmiennych formuly na wezel
    std::vector<int> slots_;
    std::vector<int> path_;        // wezly od liscia do korzenia w tej iteracji
    std::vector<double> path_scores_;
    int used_terminals_[TERMINAL_COUNT] = {0};  // zmienne wystepujace w formule
    int used_count_ = 0;
    int seed_ = 0;
    long long model_steps_ = 0;

    int make_node(const State& state, int parent, ActionCode action) {
        Node& node = nodes_.append();
        states_.append() = state;
        sums_.resize(sums_.size() + used_count_, 0.0);
        node.parent = parent;
        node.action = action;
        ActionCode legal[MAX_ACTIONS];
        int count = state.legal_actions(legal);
        node.untried_count = static_cast<std::uint8_t>(count);
        node.exhausted = count == 0;
        node.slots = static_cast<std::uint32_t>(slots_.size());
        slots_.insert(slots_.end(), legal, legal + count);
        return static_cast<int>(nodes_.size()) - 1;
    }

    // nowe oceny wezlow sciezki `path_` do `path_scores_`
    void score_path() {
        path_scores_.resize(path_.size());
        double terminals[TERMINAL_COUNT][EVAL_BATCH];
        double rbar[EVAL_BATCH];
        for (std::size_t begin = 0; begin < path_.size(); begin += EVAL_BATCH) {
            int count = static_cast<int>(
                std::min<std::size_t>(EVAL_BATCH, path_.size() - begin));
            for (int k = 0; k < count; ++k) {
                int index = path_[begin + k];
                const Node& node = nodes_[index];
                const double* sums = sums_of(index);
                for (int i = 0; i < used_count_; ++i) {
                    terminals[used_terminals_[i]][k] = sums[i] / node.visits;
                }
                rbar[k] = node.total_utility / node.visits;
            }
            program_.eval(terminals, rbar, count, &path_scores_[begin]);
        }
    }

    double* sums_of(int node_index) {
        return sums_.data() + static_cast<std::size_t>(node_index) * used_count_;
    }

    // pierwszy z maksymalnych wygrywa - jak `max()` w Pythonie
    template <typename Score>
    int first_best(const Node& parent, Score score_of) const {
        int best = -1, first_viable = -1;
        double best_score = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < parent.child_count; ++i) {
            int child_index = slots_[parent.slots + i];
            const Node& child = nodes_[child_index];
            if (child.exhausted) continue;
            if (first_viable < 0) first_viable = child_index;
            double score = score_of(child);
            if (score > best_score) {
                best_score = score;
                best = child_index;
            }
        }
        return best >= 0 ? best : first_viable;
    }

    int select_child(const Node& parent) const {
        if (policy_kind_ != 1) return parent.best_child;
        double log_visits = std::log(static_cast<double>(parent.visits));
        return first_best(parent, [&](const Node& child) {
            return child.total_utility / child.visits +
                   std::sqrt(2.0) * std::sqrt(log_visits / child.visits);
        });
    }

    int expand(int node_index, PyRandom& rng) {
        Node& node = nodes_[node_index];
        std::uint32_t pick = rng.randbelow(node.untried_count);
        int* untried = &slots_[node.slots + node.child_count];
        ActionCode chosen = static_cast<ActionCode>(untried[pick]);
        for (std::uint32_t i = pick; i > 0; --i) untried[i] = untried[i - 1];
        State child_state = states_[node_index];
        child_state.step(chosen);
        model_steps_ += 1;
        int child_index = make_node(child_state, node_index, chosen);
        node.untried_count -= 1;
        slots_[node.slots + node.child_count++] = child_index;
        return child_index;
    }

    void rollout(const State& start, PyRandom& rng, double& value, double* terminals) {
        State sim = start;
        ActionCode legal[MAX_ACTIONS];
        for (int depth = 0; depth < 10; ++depth) {
            int count = sim.legal_actions(legal);
            if (count == 0) break;
            sim.step(legal[rng.randbelow(static_cast<std::uint32_t>(count))]);
            model_steps_ += 1;
        }
        if (used_count_) terminal_values(sim, conventions_, terminals);
        value = utility(sim, persona_, conventions_);
    }

    void refresh_exhausted(Node& node) const {
        if (node.exhausted || node.untried_count || node.child_count == 0) return;
        for (int i = 0; i < node.child_count; ++i) {
            if (!nodes_[slots_[node.slots + i]].exhausted) return;
        }
        node.exhausted = true;
    }

    void backpropagate(int node_index, double value, const double* terminals) {
        path_.clear();
        for (int current = node_index; current >= 0; current = nodes_[current].parent) {
            path_.push_back(current);
            Node& node = nodes_[current];
            node.visits += 1;
            node.total_utility += value;
            double* sums = sums_of(current);
            for (int i = 0; i < used_count_; ++i) sums[i] += terminals[used_terminals_[i]];
        }
        bool uses_formula = policy_kind_ != 1;
        if (uses_formula) score_path();
        double old_score = 0.0;  // ocena dziecka ze sciezki sprzed tej propagacji
        for (std::size_t step = 0; step < path_.size(); ++step) {
            Node& node = nodes_[path_[step]];
            if (step > 0) {
                int child_index = path_[step - 1];
                const Node& child = nodes_[child_index];
                if (child.exhausted) refresh_exhausted(node);
                // najlepsze dziecko, ktorego ocena nie spadla, zostaje najlepsze
                bool keeps_lead = node.best_child == child_index && !child.exhausted &&
                                  child.score >= old_score;
                if (uses_formula && !keeps_lead) {
                    node.best_child = first_best(node, [](const Node& c) { return c.score; });
                }
            }
            if (uses_formula) {
                old_score = node.score;
                node.score = path_scores_[step];
            }
        }
    }

    int iterate(PyRandom& rng) {
        int node_index = 0;
        // wezel rozwiniety i niewyczerpany ma dziecko, do ktorego mozna zejsc
        while (nodes_[node_index].untried_count == 0 && !nodes_[node_index].exhausted) {
            node_index = select_child(nodes_[node_index]);
        }
        if (nodes_[node_index].untried_count > 0) node_index = expand(node_index, rng);
        double value = 0.0;
        double terminals[TERMINAL_COUNT];
        rollout(states_[node_index], rng, value, terminals);
        backpropagate(node_index, value, terminals);
        return node_index;
    }

    long long build_tree(PyRandom& rng, long long max_iterations, double time_limit_s,
                         long long max_steps, std::vector<ActionCode>& winning,
                         bool& has_winning) {
        long long iterations = 0;
        auto start = std::chrono::steady_clock::now();
        while (!nodes_[0].exhausted) {
            if (time_limit_s > 0.0) {
                std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
                if (elapsed.count() >= time_limit_s) break;
            }
            if (max_iterations > 0 && iterations >= max_iterations) break;
            if (max_steps > 0 && model_steps_ >= max_steps) break;
            iterations += 1;
            int node_index = iterate(rng);
            const State& reached = states_[node_index];
            if (reached.done && reached.metrics.reached_exit) {
                winning = path_to(node_index);
                has_winning = true;
                return iterations;
            }
        }
        has_winning = false;
        return iterations;
    }

    std::vector<ActionCode> path_to(int node_index) const {
        std::vector<ActionCode> actions;
        int current = node_index;
        while (nodes_[current].parent >= 0) {
            actions.push_back(nodes_[current].action);
            current = nodes_[current].parent;
        }
        std::reverse(actions.begin(), actions.end());
        return actions;
    }

    std::vector<ActionCode> fallback_sequence(int fallback) {
        if (fallback == 0) return best_utility_node_sequence();
        std::vector<ActionCode> actions;
        int node_index = 0;
        while (nodes_[node_index].child_count > 0) {
            const Node& node = nodes_[node_index];
            int best = -1;
            double best_score = -std::numeric_limits<double>::infinity();
            for (int i = 0; i < node.child_count; ++i) {
                const Node& child = nodes_[slots_[node.slots + i]];
                double score = fallback == 1 ? child.total_utility / child.visits
                                             : static_cast<double>(child.visits);
                if (score > best_score) {
                    best_score = score;
                    best = slots_[node.slots + i];
                }
            }
            node_index = best;
            actions.push_back(nodes_[node_index].action);
        }
        return actions;
    }

    std::vector<ActionCode> best_utility_node_sequence() {
        int best_node = 0;
        double best_score = utility(states_[0], persona_, conventions_);
        int best_depth = 0;
        std::vector<std::pair<int, int>> stack;
        stack.emplace_back(0, 0);
        while (!stack.empty()) {
            auto entry = stack.back();
            stack.pop_back();
            double score = utility(states_[entry.first], persona_, conventions_);
            if (score > best_score || (score == best_score && entry.second < best_depth)) {
                best_node = entry.first;
                best_score = score;
                best_depth = entry.second;
            }
            const Node& node = nodes_[entry.first];
            for (int i = 0; i < node.child_count; ++i) {
                stack.emplace_back(slots_[node.slots + i], entry.second + 1);
            }
        }
        return path_to(best_node);
    }
};

}  // namespace md2
