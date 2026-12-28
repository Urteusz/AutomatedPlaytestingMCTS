// Parser i ewaluator formul tree policy - port `domain/expression.py`.
//
// Python parsuje wyrazenie `ast`-em, wiec priorytety i lacznosc sa pythonowe:
// unarny minus wiaze mocniej niz `*`, a `-x` dla stalej zwija sie do stalej,
// dla reszty do `(0.0 - x)`. Odtwarzamy to doslownie, bo od tego zalezy, czy
// wychodza te same liczby zmiennoprzecinkowe.
//
// Drzewo kompilujemy do postfiksu: formula liczy sie dla kazdego wezla na sciezce
// propagacji, wiec chodzenie po wskaznikach byloby tu najdrozszym miejscem.
#pragma once

#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace md2 {

// Kolejnosc jak TERMINAL_ORDER w Pythonie.
constexpr int TERMINAL_COUNT = 11;
enum TerminalIndex {
    T_ST = 0, T_PE = 1, T_PD = 2, T_TO = 3, T_MTK = 4, T_MS = 5,
    T_JT = 6, T_HL = 7, T_TU = 8, T_TS = 9, T_IC = 10,
};

inline int terminal_index(const std::string& name) {
    if (name == "ST") return T_ST;
    if (name == "PE") return T_PE;
    if (name == "PD") return T_PD;
    if (name == "TO") return T_TO;
    if (name == "MTK") return T_MTK;
    if (name == "MS") return T_MS;
    if (name == "JT") return T_JT;
    if (name == "HL") return T_HL;
    if (name == "TU") return T_TU;
    if (name == "TS") return T_TS;
    if (name == "IC") return T_IC;
    if (name == "Rbar") return -1;  // statystyka wezla, nie stan gry
    throw std::runtime_error("Nieznana zmienna w formule: " + name);
}

enum OpCode : std::uint8_t {
    OP_CONST = 0, OP_VAR = 1, OP_RBAR = 2,
    OP_ADD = 3, OP_SUB = 4, OP_MUL = 5, OP_DIV = 6,
};

struct Instruction {
    std::uint8_t op;
    std::int8_t var;
    double value;
};

constexpr int EVAL_BATCH = 64;

// Formula liczona naraz dla wielu wezlow: petle po `count` kompilator zamienia na instrukcje
// wektorowe, a wynik kazdego dzialania jest ten sam co skalarnie (IEEE 754).
class Program {
public:
    std::vector<Instruction> code;

    void finish() {
        int depth = 0;
        for (const Instruction& instruction : code) {
            depth += instruction.op <= OP_RBAR ? 1 : -1;
            if (depth > STACK) throw std::runtime_error("Formula zbyt gleboka");
        }
    }

    // terminals[zmienna][wezel], rbar[wezel] -> out[wezel]
    void eval(const double (*terminals)[EVAL_BATCH], const double* rbar, int count,
              double* out) const {
        double stack[STACK][EVAL_BATCH];
        int top = 0;
        for (const Instruction& instruction : code) {
            if (instruction.op <= OP_RBAR) {
                double* target = stack[top++];
                if (instruction.op == OP_CONST) {
                    for (int i = 0; i < count; ++i) target[i] = instruction.value;
                } else {
                    const double* source =
                        instruction.op == OP_VAR ? terminals[instruction.var] : rbar;
                    for (int i = 0; i < count; ++i) target[i] = source[i];
                }
                continue;
            }
            --top;
            double* a = stack[top - 1];
            const double* b = stack[top];
            switch (instruction.op) {
                case OP_ADD: for (int i = 0; i < count; ++i) a[i] = a[i] + b[i]; break;
                case OP_SUB: for (int i = 0; i < count; ++i) a[i] = a[i] - b[i]; break;
                case OP_MUL: for (int i = 0; i < count; ++i) a[i] = a[i] * b[i]; break;
                default: divide(a, b, count); break;
            }
        }
        for (int i = 0; i < count; ++i) out[i] = stack[0][i];
    }

private:
    static constexpr int STACK = 64;

    // dzielenie przez zero daje 1 (jak w Pythonie)
    static void divide(double* a, const double* b, int count) {
        int i = 0;
#ifdef __AVX2__
        const __m256d zero = _mm256_setzero_pd(), one = _mm256_set1_pd(1.0);
        for (; i + 4 <= count; i += 4) {
            __m256d denominator = _mm256_loadu_pd(b + i);
            __m256d quotient = _mm256_div_pd(_mm256_loadu_pd(a + i), denominator);
            __m256d is_zero = _mm256_cmp_pd(denominator, zero, _CMP_EQ_OQ);
            _mm256_storeu_pd(a + i, _mm256_blendv_pd(quotient, one, is_zero));
        }
#endif
        for (; i < count; ++i) a[i] = b[i] != 0.0 ? a[i] / b[i] : 1.0;
    }
};

class Parser {
public:
    static Program compile(const std::string& text) {
        Parser parser(text);
        Program program;
        parser.parse_expr(program);
        parser.skip_spaces();
        if (parser.position_ != parser.text_.size()) {
            throw std::runtime_error("Nadmiarowe znaki w formule na pozycji " +
                                     std::to_string(parser.position_));
        }
        program.finish();
        return program;
    }

private:
    explicit Parser(const std::string& text) : text_(text) {}

    const std::string& text_;
    std::size_t position_ = 0;

    void skip_spaces() {
        while (position_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[position_]))) {
            ++position_;
        }
    }

    bool consume(char expected) {
        skip_spaces();
        if (position_ < text_.size() && text_[position_] == expected) {
            ++position_;
            return true;
        }
        return false;
    }

    char peek() {
        skip_spaces();
        return position_ < text_.size() ? text_[position_] : '\0';
    }

    void parse_expr(Program& program) {
        parse_term(program);
        for (;;) {
            char symbol = peek();
            if (symbol == '+' || symbol == '-') {
                ++position_;
                parse_term(program);
                program.code.push_back({symbol == '+' ? OP_ADD : OP_SUB, 0, 0.0});
            } else {
                return;
            }
        }
    }

    void parse_term(Program& program) {
        parse_factor(program);
        for (;;) {
            char symbol = peek();
            if (symbol == '*' || symbol == '/') {
                ++position_;
                parse_factor(program);
                program.code.push_back({symbol == '*' ? OP_MUL : OP_DIV, 0, 0.0});
            } else {
                return;
            }
        }
    }

    void parse_factor(Program& program) {
        char symbol = peek();
        if (symbol == '+') {
            ++position_;
            parse_factor(program);
            return;
        }
        if (symbol == '-') {
            ++position_;
            std::size_t mark = program.code.size();
            parse_factor(program);
            // Python zwija -stala do stalej, a reszte do (0.0 - x)
            if (program.code.size() == mark + 1 && program.code[mark].op == OP_CONST) {
                program.code[mark].value = -program.code[mark].value;
            } else {
                program.code.insert(program.code.begin() + static_cast<std::ptrdiff_t>(mark),
                                    {OP_CONST, 0, 0.0});
                program.code.push_back({OP_SUB, 0, 0.0});
            }
            return;
        }
        if (symbol == '(') {
            ++position_;
            parse_expr(program);
            if (!consume(')')) throw std::runtime_error("Brak nawiasu zamykajacego w formule");
            return;
        }
        if (std::isdigit(static_cast<unsigned char>(symbol)) || symbol == '.') {
            const char* start = text_.c_str() + position_;
            char* end = nullptr;
            double value = std::strtod(start, &end);
            if (end == start) throw std::runtime_error("Nieczytelna liczba w formule");
            position_ += static_cast<std::size_t>(end - start);
            program.code.push_back({OP_CONST, 0, value});
            return;
        }
        if (std::isalpha(static_cast<unsigned char>(symbol)) || symbol == '_') {
            std::size_t start = position_;
            while (position_ < text_.size() &&
                   (std::isalnum(static_cast<unsigned char>(text_[position_])) || text_[position_] == '_')) {
                ++position_;
            }
            std::string name = text_.substr(start, position_ - start);
            int index = terminal_index(name);
            if (index < 0) {
                program.code.push_back({OP_RBAR, 0, 0.0});
            } else {
                program.code.push_back({OP_VAR, static_cast<std::int8_t>(index), 0.0});
            }
            return;
        }
        throw std::runtime_error(std::string("Niedozwolony znak w formule: ") + symbol);
    }
};

}  // namespace md2
