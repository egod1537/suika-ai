// Derived from the supplied AI-study cpu17 classic_eval.hpp (9ca91f8d), fixed w1 weights.
// The predictor reconstructs visible bodies at rest. It cannot access an episode RNG.
#pragma once

#include "classic_board.hpp"
#include "sim/simulator.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace grid41 {
using namespace sim;
using Json = nlohmann::json;
using Body = RenderObject;
using Pieces = std::vector<Body>;

// Candidate boards restart the visible bodies at rest. Real moves always use Simulator.
struct SeenWorld final : classic::World {
    std::unique_ptr<World> inner;
    const Pieces &pieces;
    size_t loaded = 0;
    SeenWorld(const SimulatorConfig &cfg, const Pieces &p) : inner(World::Create(cfg)), pieces(p) {}
    void ReserveDrop() override { inner->ReserveDrop(); }
    void Spawn(const ObjectState &body, const TokenConfig &spec, bool drop) override {
        if (loaded < pieces.size()) {
            ObjectState observed = body;
            observed.angle = pieces[loaded++].angle;
            inner->Spawn(observed, spec, false);
        } else
            inner->Spawn(body, spec, drop);
    }
    void Destroy(uint64_t id) override { inner->Destroy(id); }
    void Read(ObjectState &body) const override { inner->Read(body); }
    void Step(float dt) override {
        inner->Step(dt);
        contacts = inner->contacts;
        trigger_stays = inner->trigger_stays;
    }
};
struct Outcome {
    Pieces objects;
    int points = 0;
    int clears = 0;
    bool terminal = false;
};
Outcome predict(const SimulatorConfig &c, const Pieces &pieces, int current, int next, float x, int delay) {
    // Only the next visible token is carried over. Neither seed nor hidden
    // sequence of the live episode can be read by this single-drop simulation.
    detail::Episode episode(c, 0);
    episode.tokens.current = static_cast<uint16_t>(current);
    episode.tokens.next = static_cast<uint16_t>(next);
    classic::Board board(c, episode, std::make_unique<SeenWorld>(c, pieces));
    for (const auto &p : pieces) {
        auto s = episode.NewObject(p.type);
        s.x = p.x;
        s.y = p.y;
        s.has_contacted = p.landed;
        board.Drop(c, s);
    }
    auto fruit = episode.BeginDrop(c, detail::CommandKind::LiveDrop, x, pieces.size());
    if (!fruit)
        throw std::runtime_error("candidate at capacity");
    board.Drop(c, *fruit);
    while (!board.DropReady() && !episode.Finished())
        board.AdvanceFrame(c, 1);
    for (int i = 0; i < delay && !episode.Finished(); ++i)
        board.AdvanceFrame(c, 1);
    Outcome result;
    result.terminal = episode.Finished();
    result.points = static_cast<int>(episode.info.score);
    for (const auto &m : episode.info.merges)
        result.clears += m.result_type == -1;
    for (const auto &o : board.Objects())
        result.objects.push_back({o.id, o.type, o.x, o.y, o.vx, o.vy, o.angle, o.has_contacted});
    return result;
}
void drop(Simulator &env, int action, int delay) {
    env.BeginDesktopDecisionAtPosition(action, env.ActionPosition(action));
    while (!env.CanDrop() && !env.IsFinished())
        env.AdvanceTick();
    for (int i = 0; i < delay && !env.IsFinished(); ++i)
        env.AdvanceTick();
}
struct Vec {
    double x, y, r;
    int k;
};
Vec circle(const SimulatorConfig &cfg, const Body &p) {
    auto &t = cfg.tokens[p.type];
    double u = std::cos(p.angle), v = std::sin(p.angle);
    return {p.x + u * t.center_x - v * t.center_y, p.y + v * t.center_x + u * t.center_y, t.radius, p.type};
}
double sq(double v) { return v * v; }
double pos(double v) { return std::max(0., v); }
using Weights = std::array<double, 16>;
constexpr Weights weights{1.68, .51, .25, .41, .36, .63, .48, .52, .74, .44, -.04, .26, .95, 1.8, .049, .49};
struct Eval {
    const SimulatorConfig &c;
    double operator()(const Outcome &result, int next) const {
        if (result.terminal)
            return -1e6 + result.points;
        int n = int(result.objects.size());
        if (n > 128)
            throw std::runtime_error("expected the classic board capacity");
        std::array<Vec, 128> v;
        double H = 0, rough = 0, buried = 0, linked = 0, twins = 0, layer = 0, edge = 0, small = 0, dis = 0,
               blocked = 0;
        double order1 = 0, order2 = 0;
        int maxk = -1;
        for (int i = 0; i < n; ++i) {
            v[i] = circle(c, result.objects[i]);
            auto &a = v[i];
            H = std::max(H, a.y + a.r);
            maxk = std::max(maxk, a.k);
            layer += a.r * a.r * (a.y - a.r);
            small += pos(5 - a.k) * .28;
            const auto target = std::clamp((6 - a.k) * .83 + .6, a.r, c.board_width - a.r);
            order1 += std::abs(target - a.x);
            order2 += std::abs(target - (c.board_width - a.x));
        }
        std::array<double, 128> path{};
        for (int i = 0; i < n; ++i) {
            auto &a = v[i];
            if (a.k == maxk && maxk >= 5) {
                double floor = pos(a.y - a.r), wall = pos(std::min(a.x, c.board_width - a.x) - a.r);
                edge = std::max(edge, (maxk - 4) / (1. + floor + wall));
            }
            double same = 0, near = 0, g = 0, bur = 0;
            for (int j = 0; j < n; ++j)
                if (i != j) {
                    const auto &b = v[j];
                    double dx = a.x - b.x, dy = a.y - b.y, d = pos(std::sqrt(dx * dx + dy * dy) - a.r - b.r);
                    if (b.k == a.k) {
                        same = std::max(same, 1. / (1. + 3. * d));
                        dis += std::min(1., d) * .5;
                    }
                    if (b.k == a.k + 1 && dy > -.4)
                        g = std::max(g, 1. / (1. + 4. * d));
                    if (b.k > a.k && dy < 0 && std::abs(dx) < b.r + a.r * .75) {
                        bur = std::max(bur, pos(1. - d / .7) * pos(b.k - a.k - .75) * .3);
                        near = std::max(near, pos(1. - std::abs(dx) / (a.r + b.r)) * pos(b.k - a.k) * .3);
                    }
                }
            buried += bur;
            blocked += near;
            twins += same;
            linked += g;
        }
        // Longest soft chain of increasing sizes ending at the largest fruit.
        double chain = 0;
        for (int level = 0; level <= maxk; ++level) {
            for (int j = 0; j < n; ++j)
                if (v[j].k == level) {
                    const auto &b = v[j];
                    path[j] = 1;
                    for (int i = 0; i < n; ++i)
                        if (v[i].k == level - 1 && v[i].y > b.y - .33) {
                            const auto &a = v[i];
                            const double d = pos(std::sqrt(sq(a.x - b.x) + sq(a.y - b.y)) - a.r - b.r);
                            path[j] = std::max(path[j], 1. + path[i] / (1. + 5 * d));
                        }
                    if (level == maxk)
                        chain = std::max(chain, path[j]);
                }
        }
        // Probe vertical first contact for each possible spawn. These are
        // approximate accessibility features, not additional simulated actions.
        double access = 0, avail = 0, open = 0;
        for (int k = 0; k < 5; ++k) {
            double best = 0, room = 0;
            for (int s = 0; s < 20; ++s) {
                double x = .444 + 5.16 * s / 19;
                const double r = c.tokens[k].radius;
                double y = r, hit = 0;
                for (int j = 0; j < n; ++j) {
                    const auto &a = v[j];
                    const double h2 = sq(a.r + r) - sq(a.x - x);
                    if (h2 <= 0)
                        continue;
                    double z = a.y + std::sqrt(h2);
                    if (z > y) {
                        y = z;
                        hit = a.k == k ? 1. : a.k == k + 1 ? .27 : 0.;
                    }
                }
                const double top = y + r;
                room += (top < c.danger_line || hit == 1) * .05;
                rough += sq(pos(top - 4.8)) * .01;
                best = std::max(best, hit);
            }
            avail += best;
            open += room;
            if (k == next)
                access = best;
        }
        if (next < 0)
            access = avail / 5;
        const Weights f{-double(n),
                        -small,
                        -std::min(order1, order2),
                        -layer,
                        -H,
                        -rough,
                        -buried,
                        -blocked,
                        linked,
                        twins,
                        -dis,
                        chain,
                        edge,
                        access,
                        result.points * 1.,
                        avail + .6 * open};
        return 250 * result.clears + std::inner_product(f.begin(), f.end(), weights.begin(), 0.);
    }
};
} // namespace grid41
