#include "sim/simulator.hpp"
#include "sim/batch.hpp"
#include "physics.hpp"
#include "rules.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #expr); } while (false)

template <typename Function>
void Throws(Function fn) {
    try { fn(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("expected an exception");
}

void TestConfig(const sim::SimulatorConfig& c) {
    CHECK(c.tokens.size() == 11 && c.spawn_distribution.size() == 5);
    CHECK(c.physics_substeps == 4 && c.Ticks(c.minimum_drop_interval) == 36);
    CHECK(c.Ticks(c.settlement_time) == 30 && c.Ticks(c.max_decision_duration) == 600);
    CHECK(c.Hash() == c.Hash());
    auto resisted = c;
    resisted.floor_rolling_resistance = 0.08f;
    CHECK(resisted.Hash() != c.Hash());
    Throws([] { sim::SimulatorConfig::FromJson("{\"board_width\":0}"); });
    const auto reject = [&](auto mutate) {
        auto invalid = c;
        mutate(invalid);
        Throws([&] { invalid.Validate(); });
    };
    reject([](auto& x) { x.board_height = 0; });
    reject([](auto& x) { x.tokens.clear(); });
    reject([](auto& x) { x.tokens[0].radius = 4; });
    reject([](auto& x) { x.tokens[0].density = -1; });
    reject([](auto& x) { x.restitution = 2; });
    reject([](auto& x) { x.floor_rolling_resistance = -0.01f; });
    reject([](auto& x) { x.floor_rolling_resistance = 1.01f; });
    reject([](auto& x) { x.spawn_distribution[0] = 0; });
    reject([](auto& x) { x.action_bins = 1; });
    reject([](auto& x) { x.physics_hz = 0; });
    reject([](auto& x) { x.max_decision_duration = 0.1; });
    reject([](auto& x) { x.max_observed_objects = 0; });
}

void TestPhysics(const sim::SimulatorConfig& c) {
    using sim::detail::PhysicsWorld;
    PhysicsWorld world(c);
    sim::ObjectState ball;
    ball.id = 1;
    ball.x = 1;
    ball.y = 3;
    ball.vx = -5;
    const auto body = world.Spawn(c.tokens[0], ball, false);
    constexpr float pi = 3.14159265f;
    CHECK(std::abs(world.Mass(body) - pi * 0.255f * 0.255f) < 0.00001f);
    world.Step(c.TimeStep(), c.physics_substeps);
    world.Read(body, ball);
    CHECK(ball.y < 3 && ball.vy < 0 && ball.x < 1);
    std::vector<sim::detail::Contact> events;
    bool touched_wall = false;
    bool touched_floor = false;
    for (int i = 0; i < 400; ++i) {
        world.Step(c.TimeStep(), c.physics_substeps);
        world.Read(body, ball);
        world.Collect(events, true);
        for (const auto& event : events) {
            CHECK((event.first == 1 && event.second == 0) || (event.first == 0 && event.second == 1));
            touched_wall |= ball.y > 1;
            touched_floor |= ball.y < 0.3f;
        }
        CHECK(ball.x > 0.20f && ball.y > 0.20f);
    }
    CHECK(touched_wall);
    CHECK(touched_floor);
    CHECK(sim::detail::IsStable(ball, c));
    world.Destroy(body);
    world.Step(c.TimeStep(), c.physics_substeps);
    world.Collect(events, false);
    CHECK(events.empty());

    const auto trial = [c](float friction, float restitution, bool rotation, float resistance = 0) {
        auto cfg = c;
        cfg.friction = friction;
        cfg.restitution = restitution;
        cfg.floor_rolling_resistance = resistance;
        sim::TokenConfig material{0.24f, 1, friction, restitution};
        PhysicsWorld test(cfg);
        sim::ObjectState state;
        state.id = 1;
        state.x = 1;
        state.y = 0.6f;
        state.vx = 2;
        state.vy = -3;
        const auto circle = test.Spawn(material, state, rotation);
        float max_upward = 0;
        for (int i = 0; i < 55; ++i) {
            test.Step(c.TimeStep(), c.physics_substeps);
            test.Read(circle, state);
            max_upward = std::max(max_upward, state.vy);
        }
        return std::pair{state, max_upward};
    };
    const auto [slick, slick_bounce] = trial(0, 0, true);
    const auto [rough, rough_bounce] = trial(0.8f, 0, true);
    const auto resisted = trial(0.8f, 0, true, 0.08f).first;
    const auto [locked, locked_bounce] = trial(0.8f, 0, false);
    const auto [bouncy, max_bounce] = trial(0, 0.9f, true);
    CHECK(slick.vx > rough.vx && std::abs(rough.angular_velocity) > 0.1f);
    CHECK(resisted.vx < rough.vx && resisted.x < rough.x);
    CHECK(std::abs(resisted.angular_velocity) < std::abs(rough.angular_velocity));
    CHECK(locked.angular_velocity == 0 && locked.angle == 0);
    CHECK(max_bounce > 1 && max_bounce > slick_bounce);
    CHECK(sim::detail::CheckObject(ball, c) == sim::TerminationReason::None);
    ball.vy = std::numeric_limits<float>::infinity();
    CHECK(sim::detail::CheckObject(ball, c) == sim::TerminationReason::InvalidPhysicsState);
    ball.vy = 0;
    ball.x = std::numeric_limits<float>::quiet_NaN();
    CHECK(sim::detail::CheckObject(ball, c) == sim::TerminationReason::InvalidPhysicsState);
    ball.x = -100;
    CHECK(sim::detail::CheckObject(ball, c) == sim::TerminationReason::ObjectOutOfBounds);
}

void TestRules(sim::SimulatorConfig c) {
    c.spawn_distribution = {1};
    c.debug_events = true;
    sim::Simulator env(c);
    const auto obs = env.Reset(42);
    CHECK(obs.objects.size() == 128 * (c.tokens.size() + 4) && obs.global.size() == 5 && obs.action_mask.size() == 64);
    CHECK(obs.object_mask[0] == 0 && obs.action_mask[0] == 1 && obs.global[0] == 1 && obs.global[1] == 1);
    CHECK(std::abs(env.ActionPosition(0) - 0.265f) < 0.00001f);
    CHECK(std::abs(env.ActionPosition(63) - 6.935f) < 0.00001f);
    Throws([&] { env.Step(64); });
    CHECK(env.Info().turn == 0);
    const auto first = env.Step(32);
    CHECK(first.reward == 0 && first.observation.object_mask[0] && !first.observation.object_mask[1]);
    CHECK(env.InspectState().objects[0].id == 1);
    const auto second = env.Step(32);
    CHECK(second.reward == 2 && second.info.merges.size() == 1);
    const auto merged = env.InspectState().objects.at(0);
    CHECK(merged.id == 3 && merged.type == 1 && merged.has_contacted);
    const auto third = env.Step(32);
    CHECK(third.reward == 0 && env.InspectState().objects.size() == 2);
    const auto fourth = env.Step(32);
    CHECK(fourth.reward == 6 && fourth.info.merges.size() == 2);
    CHECK(fourth.info.merges[0].tick < fourth.info.merges[1].tick);
    CHECK(env.InspectState().objects.at(0).type == 2);

    sim::Simulator against_wall(c);
    against_wall.RunDecision(0);
    const auto corrected = against_wall.Step(0);
    CHECK(corrected.info.merges[0].position_corrected);
    CHECK(!corrected.info.debug_events.empty());

    c.tokens.resize(1);
    c.score_table = {99};
    sim::Simulator maximum(c);
    maximum.RunDecision(32);
    const auto top = maximum.Step(32);
    CHECK(top.reward == 99 && maximum.InspectState().objects.empty() &&
          top.info.merges.front().result_type == -1);
    c.maximum_type_rule = sim::MaximumTypeRule::Keep;
    sim::Simulator keep(c);
    keep.RunDecision(32);
    CHECK(keep.Step(32).reward == 0 && keep.InspectState().objects.size() == 2);
}

void TestTermination(sim::SimulatorConfig c) {
    c.max_episode_turns = 1;
    sim::Simulator max_turns(c);
    const auto truncated = max_turns.Step(32);
    CHECK(!truncated.terminated && truncated.truncated);
    CHECK(max_turns.Info().termination_reason == sim::TerminationReason::MaxTurns);
    const auto final_mask = max_turns.GetLegalActions();
    CHECK(std::count(final_mask.begin(), final_mask.end(), 1) == 0);
    Throws([&] { max_turns.Step(32); });

    c.max_episode_turns = 5;
    c.danger_line = 0.1f;
    c.danger_line_timeout = 0.05;
    sim::Simulator danger(c);
    const auto ended = danger.Step(32);
    CHECK(ended.terminated && !ended.truncated && ended.info.physics_ticks > 100);
    CHECK(ended.info.termination_reason == sim::TerminationReason::DangerLine);

    c.gravity = {0, 0};
    c.free_fall_timeout = 0.02;
    sim::Simulator free_fall(c);
    CHECK(free_fall.Step(32).terminated);
    CHECK(free_fall.Info().physics_ticks == 8);

    c.gravity = {0, 100};
    c.max_decision_duration = 0.30;
    c.out_of_bounds_margin = 0.02f;
    c.free_fall_timeout = 2.0;
    sim::Simulator escape(c);
    CHECK(escape.Step(32).truncated);
    CHECK(escape.Info().termination_reason == sim::TerminationReason::ObjectOutOfBounds);

    c.gravity = {0, -9.81f};
    c.danger_line = 8;
    c.max_observed_objects = 1;
    sim::Simulator capacity(c);
    const auto timeout = capacity.Step(32);
    CHECK(timeout.info.decision_timeout && timeout.info.physics_ticks == 36);
    CHECK(capacity.InspectState().objects[0].vy < -1);
    CHECK(capacity.Step(32).truncated && capacity.Info().debug_events[0].kind == "object_capacity");
}

void TestSimultaneousPairs(sim::SimulatorConfig c) {
    c.board_width = 4.5f;
    c.drop_height = 4;
    c.gravity = {0, 0};
    c.spawn_distribution = {1};
    c.action_bins = 21;
    c.minimum_drop_interval = 0;
    c.max_decision_duration = 1.0 / c.physics_hz;
    sim::Simulator env(c);
    env.RunDecision(8);
    env.RunDecision(12);
    const auto third = env.Step(10);
    CHECK(third.info.merges.size() == 1);
    CHECK(third.info.merges[0].first == 1 && third.info.merges[0].second == 3);
    CHECK(env.InspectState().objects.size() == 2 && env.InspectState().objects[0].id == 2);
}

void TestSnapshots(const sim::SimulatorConfig& c) {
    sim::Simulator env(c);
    const auto original = env.Reset(18446744073709551615ULL);
    env.BeginDecision(22);
    for (int i = 0; i < 60; ++i) env.AdvanceTick();
    const auto hash = env.StateHash();
    const auto exact = env.CreateSnapshot();
    const auto fast = env.CreateSnapshot(sim::SnapshotMode::Fast);
    while (env.DecisionActive()) env.AdvanceTick();
    const auto next = env.Step(11);
    const auto end_hash = env.StateHash();
    for (const auto& snapshot : {sim::Snapshot::Deserialize(exact.Serialize()), fast}) {
        env.RestoreSnapshot(snapshot);
        CHECK(env.StateHash() == hash && env.DecisionActive());
        while (env.DecisionActive()) env.AdvanceTick();
        CHECK(env.Step(11).reward == next.reward && env.StateHash() == end_hash);
    }
    auto clone = env.Clone();
    clone->ReseedFuture(7);
    CHECK(clone->InspectState().current_token == env.InspectState().current_token);
    CHECK(clone->InspectState().next_token == env.InspectState().next_token);
    CHECK(clone->StateHash() != env.StateHash());
    auto other = c;
    ++other.action_bins;
    sim::Simulator incompatible(other);
    Throws([&] { incompatible.RestoreSnapshot(exact); });
    Throws([] { sim::Snapshot::Deserialize("garbage"); });
    CHECK(original.object_mask[0] == 0);
}

void TestBatch(sim::SimulatorConfig c) {
    c.max_episode_turns = 8;
    const std::vector<uint64_t> seeds{100, 200, 300, 400, 500, 600, 700, 800};
    sim::BatchSimulator serial(c, seeds.size(), 1, true);
    sim::BatchSimulator parallel(c, seeds.size(), 8, true);
    serial.Reset(seeds);
    parallel.Reset(seeds);
    for (uint32_t turn = 0; turn < 80; ++turn) {
        std::vector<uint32_t> actions;
        for (uint32_t i = 0; i < seeds.size(); ++i) actions.push_back((turn * 19 + i * 7) % c.action_bins);
        const auto baseline = serial.Step(actions);
        const auto result = parallel.Step(actions);
        CHECK(serial.StateHashes() == parallel.StateHashes());
        for (size_t i = 0; i < seeds.size(); ++i) {
            CHECK(result[i].reset_seed == baseline[i].reset_seed);
            CHECK(result[i].step.reward == baseline[i].step.reward);
            CHECK(result[i].step.observation.objects == baseline[i].step.observation.objects);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        const auto config = sim::SimulatorConfig::Load(argv[1]);
        TestConfig(config);
        TestPhysics(config);
        TestRules(config);
        TestTermination(config);
        TestSimultaneousPairs(config);
        TestSnapshots(config);
        TestBatch(config);
        std::cout << "C++ simulator tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
