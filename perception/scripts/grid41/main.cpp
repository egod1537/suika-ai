// Full first-ply coverage. Two and four ply labels share the same first two levels.
// The real simulator is used only to supply the current board and execute a move.
#include "forecast.hpp"
#include <iomanip>
#include <limits>

namespace grid41 {
constexpr int bins = 41, delay = 28, beam = 3, width = 10;
constexpr int cap = bins + beam * (width + 5 * (3 + 5 * 2));
using Grid = std::array<float, bins>;
struct Node {
    int action;
    double value;
    Outcome board;
};

// Same plain proposal rule as the supplied cpu17 budget.hpp, for 10 NEXT positions.
std::vector<int> replies(const SimulatorConfig &cfg, const Grid &xs, const Pieces &pieces, int kind) {
    std::vector<int> out{0, 10, 20, 30, 40};
    auto contains = [&](int a) { return std::find(out.begin(), out.end(), a) != out.end(); };
    std::vector<std::pair<double, double>> targets;
    for (const auto &o : pieces)
        if (o.type == kind)
            targets.emplace_back(-o.y, o.x);
    std::sort(targets.begin(), targets.end());
    for (auto [y, x] : targets) {
        for (double p : {x, x - cfg.tokens[kind].radius, x + cfg.tokens[kind].radius}) {
            int closest = 0;
            for (int i = 1; i < bins; ++i)
                if (std::abs(xs[i] - p) < std::abs(xs[closest] - p))
                    closest = i;
            if (out.size() < width && !contains(closest))
                out.push_back(closest);
        }
    }
    while (out.size() < width) {
        int chosen = -1, margin = -1;
        for (int i = 0; i < bins; ++i) {
            int gap = bins;
            for (int a : out)
                gap = std::min(gap, std::abs(a - i));
            if (gap > margin) {
                margin = gap;
                chosen = i;
            }
        }
        out.push_back(chosen);
    }
    std::sort(out.begin(), out.end());
    return out;
}

struct Planner {
    const SimulatorConfig &cfg;
    Grid xs;
    Eval eval{cfg};
    std::array<int, 4> calls{};
    Node probe(int depth, int a, int fruit, int preview, const Outcome &base) {
        if (base.terminal)
            throw std::logic_error("branch already ended");
        ++calls.at(depth - 1);
        auto board = predict(cfg, base.objects, fruit, std::max(0, preview), xs.at(a), delay);
        board.points += base.points;
        board.clears += base.clears;
        return {a, eval(board, preview), std::move(board)};
    }

    // No third or fourth fruit is fetched from the live episode. First choose
    // the best local response for each hypothetical type, then value its tail.
    double chance(const Outcome &base, int depth) {
        double total = 0;
        for (int k = 0; k < 5; ++k) {
            int aim = 20;
            float high = -std::numeric_limits<float>::infinity();
            for (const auto &o : base.objects)
                if (o.type == k && o.y > high) {
                    high = o.y;
                    aim = std::clamp(
                        int(std::round(40. * (double(o.x) - xs.front()) / (xs.back() - xs.front()))), 1, 39);
                }
            Node best = probe(depth, aim, k, -1, base);
            for (int a : {0, 40}) {
                if (depth == 4 && a == (aim <= 20 ? 0 : 40))
                    continue;
                auto z = probe(depth, a, k, -1, base);
                if (z.value > best.value)
                    best = std::move(z);
            }
            double value = best.value;
            if (depth == 3 && !best.board.terminal)
                value = .30 * value + .70 * chance(best.board, 4);
            total += value;
        }
        return total / 5.;
    }

    Json choose(const Pieces &pieces, int current, int next, int depth) {
        calls = {};
        std::vector<Node> first;
        Json one = Json::array(), deep = Json::array();
        const Outcome base{pieces};
        for (int a = 0; a < bins; ++a) {
            auto z = probe(1, a, current, next, base);
            one.push_back(z.value);
            first.push_back(std::move(z));
        }
        std::stable_sort(first.begin(), first.end(),
                         [](const auto &a, const auto &b) { return a.value > b.value; });
        int a2 = first.front().action, a4 = a2;
        double prev = 1e30, b2 = -1e30, b4 = -1e30;
        for (const auto &z : first) {
            if (z.board.terminal || deep.size() >= beam)
                break;
            if (std::abs(z.value - prev) < 1e-6)
                continue;
            prev = z.value;
            Node best{-1, -1e30, {}};
            for (int a : replies(cfg, xs, z.board.objects, next)) {
                auto q = probe(2, a, next, -1, z.board);
                if (q.value > best.value)
                    best = std::move(q);
            }
            const double v2 = .15 * z.value + .85 * best.value;
            double v4 = v2;
            if (depth == 4 && !best.board.terminal)
                v4 = .15 * z.value + .85 * (.30 * best.value + .70 * chance(best.board, 3));
            deep.push_back({z.action, best.action, v2, v4});
            if (v2 > b2) {
                a2 = z.action;
                b2 = v2;
            }
            if (v4 > b4) {
                a4 = z.action;
                b4 = v4;
            }
        }
        if (std::accumulate(calls.begin(), calls.end(), 0) > cap)
            throw std::logic_error("probe budget");
        const int action = depth == 4 ? a4 : a2;
        const auto &selected = std::find_if(first.begin(), first.end(), [&](const auto &n) {
                                   return n.action == action;
                               })->board;
        return {{"a", action},
                {"two", a2},
                {"current", current},
                {"next", next},
                {"one", one},
                {"deep", deep},
                {"calls", calls},
                {"predicted_points", selected.points},
                {"predicted_end", selected.terminal}};
    }
};

Json play(const SimulatorConfig &cfg, uint64_t seed, int depth, int limit) {
    Simulator env(cfg);
    env.ResetState(seed);
    Planner search{cfg, {}};
    for (int a = 0; a < bins; ++a)
        search.xs[a] = env.ActionPosition(a);
    Json turns = Json::array();
    double elapsed = 0;
    while (!env.IsFinished() && int(turns.size()) < limit) {
        auto state = env.GetRenderState();
        auto hash = env.StateHash();
        auto start = std::chrono::steady_clock::now();
        auto r = search.choose(state.objects, state.current_token, state.next_token, depth);
        elapsed += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (env.StateHash() != hash)
            throw std::logic_error("search changed environment");
        r["before"] = hash;
        drop(env, r.at("a").get<int>(), delay);
        r["score"] = env.Info().score;
        r["tick"] = env.Info().total_physics_ticks;
        turns.push_back(std::move(r));
    }
    return {{"seed", seed},
            {"depth", depth},
            {"hold", delay},
            {"bins", bins},
            {"cap", cap},
            {"score", env.Info().score},
            {"turns", turns},
            {"x", search.xs},
            {"seconds", elapsed},
            {"end", Name(env.Info().termination_reason)},
            {"final", env.StateHash()}};
}
} // namespace grid41

int main(int argc, char **argv) try {
    if (argc != 5)
        throw std::invalid_argument("usage: grid41-teacher profile seed depth turn-limit");
    auto cfg = sim::SimulatorConfig::Load(argv[1]);
    int depth = std::stoi(argv[3]), limit = std::stoi(argv[4]);
    if (cfg.action_bins != 41 || cfg.physics_hz != 50 || cfg.tokens.size() != 11 ||
        (depth != 2 && depth != 4) || limit < 1 || limit > 200000)
        throw std::invalid_argument("invalid plan");
    if (cfg.spawn_distribution.size() != 5)
        throw std::invalid_argument("unexpected spawn count");
    for (auto p : cfg.spawn_distribution)
        if (std::abs(p - .2) > 1e-6)
            throw std::invalid_argument("unexpected spawn weights");
    std::cout << grid41::play(cfg, std::stoull(argv[2]), depth, limit).dump() << '\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
