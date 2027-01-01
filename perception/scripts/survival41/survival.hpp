// 41-position survival study. The policy only consumes a rendered board, the two
// public offers and the current move number. Real-world RNG never enters a probe.
#pragma once
#include "forecast.hpp"
#include <limits>
#include <random>
#include <tuple>

namespace survival41 {
using namespace grid41;
constexpr int bins = 41, hold = 28, beam = 3, width = 10, start = 1024;
constexpr int depth = 16, horizon = depth - 2, paths = 5, branches = 3;
constexpr int cap = bins + beam * (width + paths * horizon * branches);
using Grid = std::array<float, bins>;
using Offers = std::array<std::array<int, paths>, horizon>;

// Latin hypercube over fruit types, independently permuted at each step.
// All root actions on this turn see the same five scenarios, independent of seed.
Offers offers(unsigned turn) {
    std::mt19937 draw(830953U + turn * 2654435761U);
    Offers result;
    for (auto &col : result) {
        std::iota(col.begin(), col.end(), 0);
        for (unsigned k = paths; k > 1; --k) {
            const auto limit = std::mt19937::max() - std::mt19937::max() % k;
            auto raw = draw();
            while (raw >= limit)
                raw = draw();
            std::swap(col[k - 1], col[raw % k]);
        }
    }
    return result;
}

struct Choice {
    int action = -1;
    double value = -1e30;
    Outcome state;
};

struct Route {
    int first, reply, safe;
    double layout;
    std::array<int, paths> alive{}, gain{};
    auto short_key() const { return std::make_tuple(safe, layout); }
    auto life_key() const {
        return std::make_tuple(std::accumulate(alive.begin(), alive.end(), 0),
                               std::count(alive.begin(), alive.end(), depth), short_key());
    }
    auto gain_key() const {
        return std::make_tuple(safe > 0, std::accumulate(gain.begin(), gain.end(), 0), short_key());
    }
};

struct Search {
    const SimulatorConfig &cfg;
    Grid x;
    Eval eval{cfg};
    int calls = 0;

    Choice probe(const Outcome &base, int kind, int next, int a) {
        if (base.terminal || ++calls > cap)
            throw std::logic_error("invalid branch or search cost");
        auto state = predict(cfg, base.objects, kind, std::max(0, next), x.at(a), hold);
        // Both comparison arms see exactly the same proposals and simulated
        // continuations. Only gain16 can read the point totals to rank the
        // surviving NEXT branches. No direct score or clear bonus in E.
        const int gain = base.points + state.points;
        state.points = state.clears = 0;
        double value = eval(state, next);
        state.points = gain;
        return {a, value, std::move(state)};
    }

    // Project the first touched disk for all 41 positions. Favor two accessible
    // merge targets and retain a low landing away from the selected positions.
    // For NEXT include five fixed positions and fill remaining slots far apart.
    std::vector<int> actions(const Pieces &ps, int kind, int n) const {
        std::vector<Vec> board;
        for (const auto &p : ps)
            board.push_back(circle(cfg, p));
        const auto &fruit = cfg.tokens[kind];
        std::array<double, bins> height{}, contact{};
        std::array<int, bins> hits{};
        hits.fill(-1);
        for (int a = 0; a < bins; ++a) {
            double y = fruit.radius;
            const double cx = x[a] + fruit.center_x * std::cos(classic::initial_angle) -
                              fruit.center_y * std::sin(classic::initial_angle);
            for (size_t i = 0; i < board.size(); ++i) {
                auto &b = board[i];
                double h2 = sq(b.r + fruit.radius) - sq(cx - b.x);
                if (h2 < 0 || b.y + std::sqrt(h2) <= y)
                    continue;
                y = b.y + std::sqrt(h2);
                hits[a] = b.k == kind ? int(i) : -1;
                contact[a] = b.y - std::abs(cx - b.x);
            }
            height[a] = y;
        }
        std::vector<int> result;
        if (n == width)
            result = {0, 10, 20, 30, 40};
        std::vector<int> matched;
        for (auto a : result)
            if (hits[a] >= 0)
                matched.push_back(hits[a]);
        auto missing = [](const auto &v, int k) { return std::find(v.begin(), v.end(), k) == v.end(); };
        while (int(result.size()) < n - 1) {
            int best = -1;
            for (int a = 0; a < bins; ++a)
                if (hits[a] >= 0 && missing(matched, hits[a]) && (best < 0 || contact[a] > contact[best]))
                    best = a;
            if (best < 0)
                break;
            result.push_back(best);
            matched.push_back(hits[best]);
        }
        const size_t targets = result.size();
        while (int(result.size()) < n) {
            int chosen = -1;
            double best = -1e30;
            for (int a = 0; a < bins; ++a) {
                if (!missing(result, a))
                    continue;
                int gap = bins;
                for (auto prior : result)
                    gap = std::min(gap, std::abs(a - prior));
                double value = n == width && result.size() > targets ? gap : -height[a] + .075 * gap;
                if (value > best) {
                    chosen = a;
                    best = value;
                }
            }
            result.push_back(chosen);
        }
        std::sort(result.begin(), result.end());
        return result;
    }

    void extend(Route &r, const Outcome &reply, const Offers &future, bool deep) {
        for (int s = 0; s < paths; ++s) {
            Outcome board = reply;
            r.alive[s] = board.terminal ? 1 : 2;
            if (deep) {
                for (auto &column : future) {
                    if (board.terminal)
                        break;
                    const int k = column[s];
                    Choice best;
                    for (int a : actions(board.objects, k, branches)) {
                        auto candidate = probe(board, k, -1, a);
                        if (candidate.value > best.value)
                            best = std::move(candidate);
                    }
                    board = std::move(best.state);
                    r.alive[s] += int(!board.terminal);
                }
            }
            r.gain[s] = board.points;
        }
    }

    Json choose(const Pieces &pieces, int current, int next, unsigned turn, const std::string &policy) {
        calls = 0;
        const bool deep = policy != "life2";
        auto future = offers(turn);
        std::vector<Choice> first;
        std::vector<double> one;
        Outcome root{pieces};
        for (int a = 0; a < bins; ++a) {
            first.push_back(probe(root, current, next, a));
            one.push_back(first.back().value);
        }
        std::stable_sort(first.begin(), first.end(), [](auto &a, auto &b) { return a.value > b.value; });
        std::vector<Route> routes;
        Json details = Json::array();
        double prev = std::numeric_limits<double>::infinity();
        for (const auto &z : first) {
            if (z.state.terminal || int(routes.size()) == beam)
                break;
            if (std::abs(z.value - prev) < 1e-6)
                continue;
            prev = z.value;
            Choice best;
            int safe = 0;
            for (int a : actions(z.state.objects, next, width)) {
                auto q = probe(z.state, next, -1, a);
                safe += !q.state.terminal;
                if (q.value > best.value)
                    best = std::move(q);
            }
            Route r{z.action, best.action, safe, .15 * z.value + .85 * best.value};
            extend(r, best.state, future, deep);
            routes.push_back(r);
            details.push_back({r.first, r.reply, r.safe, r.layout, r.alive, r.gain});
        }
        auto decide = [&](auto key) {
            if (routes.empty())
                return first.front().action;
            return std::max_element(routes.begin(), routes.end(),
                                    [&](auto &a, auto &b) { return key(a) < key(b); })
                ->first;
        };
        int a2 = decide([](auto &r) { return r.short_key(); });
        int life = decide([](auto &r) { return r.life_key(); });
        int gain = decide([](auto &r) { return r.gain_key(); });
        const int a = policy == "life16" ? life : policy == "gain16" ? gain : a2;
        const auto &board =
            std::find_if(first.begin(), first.end(), [&](auto &z) { return z.action == a; })->state;
        return {{"a", a},
                {"two", a2},
                {"life", deep ? life : -1},
                {"gain", deep ? gain : -1},
                {"one", one},
                {"routes", details},
                {"calls", calls},
                {"predicted_end", board.terminal},
                {"predicted_points", board.points}};
    }
};

// The prefix is ONLY the public actions of the common two-ply opening.
// The first decision after reaching 1024 mass is never part of that prefix.
Json play(const SimulatorConfig &cfg, uint64_t seed, const std::string &policy,
          const std::vector<int> &prefix) {
    Simulator env(cfg);
    env.ResetState(seed);
    Search search{cfg, {}};
    for (int a = 0; a < bins; ++a)
        search.x[a] = env.ActionPosition(a);
    int mass = 0;
    unsigned t = 0;
    for (int a : prefix) {
        if (a < 0 || a >= bins || env.IsFinished() || mass >= start)
            throw std::invalid_argument("invalid common opening");
        mass += 1 << env.GetRenderState().current_token;
        drop(env, a, hold);
        ++t;
    }
    if (mass < start && !env.IsFinished())
        throw std::invalid_argument("incomplete common opening");
    const auto gate = env.StateHash();
    Json turns = Json::array();
    double seconds = 0;
    while (!env.IsFinished()) {
        auto scene = env.GetRenderState();
        const auto before = env.StateHash();
        auto begin = std::chrono::steady_clock::now();
        auto row = search.choose(scene.objects, scene.current_token, scene.next_token, t++, policy);
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        if (env.StateHash() != before)
            throw std::logic_error("search mutated real state");
        row["before"] = before;
        row["current"] = scene.current_token;
        row["next"] = scene.next_token;
        drop(env, row.at("a").get<int>(), hold);
        row["score"] = env.Info().score;
        row["tick"] = env.Info().total_physics_ticks;
        turns.push_back(std::move(row));
    }
    return {{"policy", policy},
            {"seed", seed},
            {"hold", hold},
            {"bins", bins},
            {"cap", cap},
            {"gate", gate},
            {"opening", prefix.size()},
            {"turns", turns},
            {"seconds", seconds},
            {"score", env.Info().score},
            {"end", Name(env.Info().termination_reason)},
            {"final", env.StateHash()}};
}
} // namespace survival41
