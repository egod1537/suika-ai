#include "sim/batch.hpp"
#include "sim/simulator.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #expr); } while (false)
constexpr float center = 3.104f;
bool Near(float a, float b) { return std::abs(a - b) < .00002f; }

void TestDrop(sim::SimulatorConfig c) {
    CHECK(c.IsClassic() && c.physics_hz == 50);
    CHECK(c.TimeStep() < .02f && Near(c.TimeStep(), .02f));
    c.public_opening_tokens = {0, 3, 2};
    sim::Simulator game(c);
    game.Reset(42);
    CHECK(Near(game.ActionPosition(0), center - 2.66f));
    CHECK(Near(game.ActionPosition(63), center + 2.5f));
    CHECK(Near(game.PlayerPosition(center, -1, .25f), center - 1));
    CHECK(Near(game.PlayerPosition(center, 1, 5), game.ActionPosition(63)));
    game.BeginDesktopDecisionAtPosition(32, center);
    CHECK(!game.CanDrop() && !game.GetRenderState().has_current);
    for (int i = 0; i < 30; ++i) CHECK(game.AdvanceTick());
    auto state = game.GetRenderState();
    CHECK(state.objects.size() == 1 && state.objects[0].type == 0);
    CHECK(Near(state.objects[0].y, 4.364343f));
    CHECK(Near(state.objects[0].vy, -11.885997f));
    CHECK(!state.objects[0].landed && state.next_token == 3);
    CHECK(game.AdvanceFrame(14) && !game.CanDrop());
    CHECK(game.AdvanceTick() && game.CanDrop());
    state = game.GetRenderState();
    CHECK(state.has_current && state.current_token == 3 && state.next_token == 2);
    CHECK(state.objects[0].landed && game.Info().physics_ticks == 45);
    CHECK(game.DecisionActive());
    game.BeginDecisionAtPosition(0, game.ActionPosition(0));
    while (game.DecisionActive()) game.AdvanceTick();
    CHECK(game.CanDrop() && game.GetRenderState().objects.size() == 2);
}

void TestMerges(sim::SimulatorConfig c) {
    for (uint16_t type = 0; type < 11; ++type) {
        c.public_opening_tokens = {type, type, 1};
        sim::Simulator env(c);
        env.Reset(8);
        for (int turn = 0; turn < 2; ++turn) {
            env.BeginDesktopDecisionAtPosition(31, center);
            while (env.DecisionActive() && !env.CanDrop()) env.AdvanceTick();
            CHECK(!env.IsFinished());
            if (!turn) env.AdvanceFrame(10);
        }
        const auto state = env.GetRenderState();
        CHECK(state.score == (type + 1) * (type + 2) / 2);
        CHECK(state.objects.size() == (type == 10 ? 0u : 1u));
        CHECK(state.eliminating.size() == 1);
        CHECK(state.eliminating.front().first.type == type);
        CHECK(state.eliminating.front().second.type == type);
        if (type != 10) {
            CHECK(state.objects.front().type == type + 1);
            CHECK(state.eliminating.front().result_id == state.objects.front().id);
        }
        auto fork = env.Clone(sim::SnapshotMode::Fast);
        CHECK(fork->GetRenderState().eliminating.size() == 1);
        CHECK(fork->AdvanceFrame(4) && env.AdvanceFrame(4));
        CHECK(env.GetRenderState().eliminating.empty());
        CHECK(fork->StateHash() == env.StateHash());
    }
}

void TestBatch(sim::SimulatorConfig c) {
    const std::vector<uint64_t> seeds{1, 42, 177, 32768};
    sim::BatchSimulator serial(c, 4, 1, false), parallel(c, 4, 4, false);
    serial.Reset(seeds);
    parallel.Reset(seeds);
    for (uint32_t t = 0; t < 18; ++t) {
        const std::vector<uint32_t> actions{(t * 23) % 64, (t * 7) % 64, 34, 0};
        serial.Step(actions);
        parallel.Step(actions);
        CHECK(serial.StateHashes() == parallel.StateHashes());
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        const auto config = sim::SimulatorConfig::Load(argv[1]);
        TestDrop(config);
        TestMerges(config);
        TestBatch(config);
        std::cout << "Classic tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
