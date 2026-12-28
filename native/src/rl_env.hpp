// Srodowisko PPO - port `rl/env.py` (obserwacja, nagroda, tarcza, maska petli).
//
// Losowanie map i generator zostaja w Pythonie: raz na epizod nie kosztuja, a dzieki temu
// oba silniki dostaja te same mapy dla tego samego ziarna.
#pragma once

#include <array>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine.hpp"
#include "mcts.hpp"

namespace md2 {

constexpr int RADIUS = 19;
constexpr int EGO = 2 * RADIUS + 1;
constexpr int PLANE = EGO * EGO;
constexpr int TOP = 255;
constexpr int MOVE_ACTIONS = 4;
constexpr int ACTION_COUNT = MOVE_ACTIONS + PLANE;

// kolejnosc jak `CHANNELS` w `rl/env.py`
enum Channel {
    CH_WALL = 0, CH_EXIT = 1, CH_TREASURE = 2, CH_POTION = 3, CH_PORTAL = 4, CH_TRAP = 5,
    CH_GOBLIN = 6,  // dalej w kolejnosci NpcKind
    CH_STUN = 11, CH_JAVELIN = 12, CH_PROXIMITY = 13, CH_HERO_HP = 14, CH_JAVELIN_HELD = 15,
    CHANNEL_COUNT = 16,
};

struct EnvOptions {
    PersonaSpec persona;
    Conventions conventions;
    int bonus_metric = -1;  // metryka mnozaca `win_bonus`; -1 = stala nagroda
    double win_bonus = 0.0;
    int max_steps = 500;
    int max_wait = -1;  // -1 = maska petli wylaczona
    int shield = 0;
};

class RlEnv {
public:
    explicit RlEnv(const EnvOptions& options) : options_(options) {}

    void reset(std::shared_ptr<Level> level) {
        level_ = std::move(level);
        draw_board();
        state_.reset(*level_);
        utility_ = utility(state_, options_.persona, options_.conventions);
        came_from_ = -1;
        waited_ = 0;
        seen_.clear();
        seen_[world(state_)] = state_.metrics.turns;
        children_.clear();
    }

    // zwraca nagrode; koniec partii czyta sie z `terminated()` i `truncated()`
    double step(int action) {
        int position = state_.hero;
        std::string progress_before = progress(state_);
        int cached = find_child(action);
        if (cached >= 0) {
            state_ = children_[cached].state;
            model_steps_ -= 1;  // ten krok to juz ruch w partii, nie podglad
        } else {
            state_.step(decode(action));
        }
        children_.clear();
        remember_visit(position, progress_before);
        double value = utility(state_, options_.persona, options_.conventions);
        double reward = value - utility_;
        utility_ = value;
        if (state_.metrics.reached_exit) {
            double share = options_.bonus_metric < 0
                ? 1.0 : metric_value(state_, options_.bonus_metric, options_.conventions);
            reward += options_.win_bonus * share;
        }
        return reward;
    }

    bool terminated() const { return state_.done; }
    bool truncated() const {
        return !state_.done && state_.metrics.turns >= options_.max_steps;
    }
    long long model_steps() const { return model_steps_; }
    double current_utility() const { return utility_; }
    const State& state() const { return state_; }

    void write_mask(bool* mask) {
        std::memset(mask, 0, ACTION_COUNT);
        ActionCode legal[MAX_ACTIONS];
        int count = state_.legal_actions(legal);
        std::vector<int> actions;
        for (int i = 0; i < count; ++i) actions.push_back(encode(legal[i]));
        std::sort(actions.begin(), actions.end());
        actions.erase(std::unique(actions.begin(), actions.end()), actions.end());
        if (options_.shield && actions.size() > 1) mask_deaths(actions);
        if (options_.max_wait >= 0 && actions.size() > 1) mask_loops(actions);
        for (int action : actions) mask[action] = true;
    }

    void write_observation(std::uint8_t* out) const {
        std::memset(out, 0, CHANNEL_COUNT * PLANE);
        int hero_row = level_->row_of(state_.hero), hero_col = level_->col_of(state_.hero);
        int stride = level_->width + 2 * RADIUS;
        for (int row = 0; row < EGO; ++row) {
            std::size_t offset = static_cast<std::size_t>(hero_row + row) * stride + hero_col;
            std::memcpy(out + CH_WALL * PLANE + row * EGO, &wall_board_[offset], EGO);
            std::memcpy(out + CH_PROXIMITY * PLANE + row * EGO, &proximity_board_[offset], EGO);
        }
        auto put = [&](int channel, int cell, double value) {
            out[channel * PLANE + ego_index(cell)] = static_cast<std::uint8_t>(value * TOP);
        };
        for (int cell : level_->object_cells) {
            std::uint8_t kind = state_.object_at(cell);
            if (kind != OBJ_NONE) put(CH_WALL + kind, cell, 1.0);
        }
        for (int i = 0; i < state_.npc_count; ++i) {
            const Npc& npc = state_.npcs[i];
            if (!npc.alive) continue;
            double value = 1.0;
            if (npc.kind == NPC_BLOB) value = std::min(npc.power / 3.0, 1.0);
            if (npc.kind == NPC_OGRE) value = std::min(npc.hp / 2.0, 1.0);
            put(CH_GOBLIN + npc.kind, npc.cell, value);
            if (npc.kind == NPC_MINITAUR) {
                put(CH_STUN, npc.cell, std::min(npc.stunned / 3.0, 1.0));
            }
        }
        if (state_.javelin_cell >= 0) put(CH_JAVELIN, state_.javelin_cell, 1.0);
        double health = static_cast<double>(state_.hero_hp) / level_->rules.hero_max_hp * TOP;
        std::memset(out + CH_HERO_HP * PLANE, static_cast<std::uint8_t>(health), PLANE);
        std::memset(out + CH_JAVELIN_HELD * PLANE, state_.javelin_held ? TOP : 0, PLANE);
    }

private:
    struct Child {
        int action;
        State state;
    };

    EnvOptions options_;
    std::shared_ptr<Level> level_;
    State state_;
    double utility_ = 0.0;
    int came_from_ = -1;
    int waited_ = 0;
    std::unordered_map<std::string, int> seen_;  // stan swiata -> tura ostatniej wizyty
    std::vector<Child> children_;                // stany po akcjach policzone przez maski
    long long model_steps_ = 0;
    std::vector<std::uint8_t> wall_board_, proximity_board_;  // z marginesem RADIUS

    void draw_board() {
        int stride = level_->width + 2 * RADIUS;
        std::size_t size = static_cast<std::size_t>(level_->height + 2 * RADIUS) * stride;
        wall_board_.assign(size, TOP);
        proximity_board_.assign(size, 0);
        State probe;
        probe.level = level_.get();
        for (int cell = 0; cell < level_->ncells; ++cell) {
            if (level_->wall[cell]) continue;
            std::size_t index =
                static_cast<std::size_t>(level_->row_of(cell) + RADIUS) * stride +
                level_->col_of(cell) + RADIUS;
            probe.hero = static_cast<std::int16_t>(cell);
            wall_board_[index] = 0;
            proximity_board_[index] =
                static_cast<std::uint8_t>(probe.proximity_normalized() * TOP);
        }
    }

    int ego_index(int cell) const {
        int row = level_->row_of(cell) - level_->row_of(state_.hero) + RADIUS;
        int col = level_->col_of(cell) - level_->col_of(state_.hero) + RADIUS;
        return row * EGO + col;
    }

    int encode(ActionCode action) const {
        if (action < ACTION_THROW_BASE) return action;
        return MOVE_ACTIONS + ego_index(state_.npcs[action - ACTION_THROW_BASE].cell);
    }

    ActionCode decode(int index) const {
        if (index < 0 || index >= ACTION_COUNT) throw std::runtime_error("Akcja poza zakresem");
        if (index < MOVE_ACTIONS) {
            if (level_->neighbors[static_cast<std::size_t>(state_.hero) * 4 + index] < 0) {
                throw std::runtime_error("Ruch w sciane");
            }
            return static_cast<ActionCode>(index);
        }
        for (int i = 0; i < state_.npc_count; ++i) {
            const Npc& npc = state_.npcs[i];
            if (npc.alive && MOVE_ACTIONS + ego_index(npc.cell) == index) {
                if (!state_.javelin_held || !level_->has_los(state_.hero, npc.cell)) break;
                return static_cast<ActionCode>(ACTION_THROW_BASE + i);
            }
        }
        throw std::runtime_error("Niedozwolony rzut");
    }

    int find_child(int action) const {
        for (std::size_t i = 0; i < children_.size(); ++i) {
            if (children_[i].action == action) return static_cast<int>(i);
        }
        return -1;
    }

    const State& child(int action) {
        int index = find_child(action);
        if (index < 0) {
            children_.push_back({action, state_});
            children_.back().state.step(decode(action));
            model_steps_ += 1;
            index = static_cast<int>(children_.size()) - 1;
        }
        return children_[index].state;
    }

    // gdy zginac trzeba w kazdym wariancie, zostaja wszystkie akcje
    void mask_deaths(std::vector<int>& actions) {
        std::vector<int> safe;
        for (int action : actions) {
            if (survives(child(action), options_.shield - 1)) safe.push_back(action);
        }
        if (!safe.empty()) actions = safe;
    }

    bool survives(const State& game, int depth) {
        if (game.metrics.died) return false;
        if (depth == 0 || game.done) return true;
        ActionCode legal[MAX_ACTIONS];
        int count = game.legal_actions(legal);
        for (int i = 0; i < count; ++i) {
            State next = game;
            next.step(legal[i]);
            model_steps_ += 1;
            if (survives(next, depth - 1)) return true;
        }
        return false;
    }

    // zaslania akcje do stanu odwiedzonego od ostatniego postepu (opis w `rl/env.py`)
    void mask_loops(std::vector<int>& actions) {
        std::vector<int> fresh, visited, visit_turn;
        for (int action : actions) {
            const State& next = child(action);
            auto seen = next.done ? seen_.end() : seen_.find(world(next));
            if (seen != seen_.end()) {
                visited.push_back(action);
                visit_turn.push_back(seen->second);
            } else if (waits_too_long(action)) {
                visited.push_back(action);
                visit_turn.push_back(-1);
            } else {
                fresh.push_back(action);
            }
        }
        if (fresh.empty()) {
            int oldest = *std::min_element(visit_turn.begin(), visit_turn.end());
            for (std::size_t i = 0; i < visited.size(); ++i) {
                if (visit_turn[i] == oldest) fresh.push_back(visited[i]);
            }
        }
        actions = fresh;
    }

    bool waits_too_long(int action) const {
        if (action >= MOVE_ACTIONS || waited_ < options_.max_wait) return false;
        return level_->neighbors[static_cast<std::size_t>(state_.hero) * 4 + action] == came_from_;
    }

    void remember_visit(int previous_position, const std::string& progress_before) {
        if (progress_before != progress(state_)) seen_.clear();
        bool stepped_back = state_.hero == came_from_;
        waited_ = stepped_back && !seen_.empty() ? waited_ + 1 : 0;
        came_from_ = previous_position;
        seen_[world(state_)] = state_.metrics.turns;
    }

    template <typename Value>
    static void append(std::string& key, Value value) {
        key.append(reinterpret_cast<const char*>(&value), sizeof(value));
    }

    // stan swiata bez licznikow tur i krokow, ktore rosna zawsze
    static std::string world(const State& game) {
        std::string key;
        append(key, game.hero);
        append(key, game.hero_hp);
        append(key, game.javelin_held);
        append(key, game.javelin_cell);
        append(key, game.taken);
        for (int i = 0; i < game.npc_count; ++i) {
            const Npc& npc = game.npcs[i];
            if (!npc.alive) continue;
            append(key, static_cast<std::uint8_t>(i));
            append(key, npc.cell);
            append(key, npc.hp);
            append(key, npc.power);
            append(key, npc.stunned);
            append(key, npc.fancy);
        }
        return key;
    }

    // zmiana HP, przedmiotow albo potworow
    static std::string progress(const State& game) {
        std::string key;
        append(key, game.hero_hp);
        append(key, game.taken);
        for (int i = 0; i < game.npc_count; ++i) {
            const Npc& npc = game.npcs[i];
            if (!npc.alive) continue;
            append(key, static_cast<std::uint8_t>(i));
            append(key, npc.hp);
            append(key, npc.power);
        }
        return key;
    }
};

}  // namespace md2
