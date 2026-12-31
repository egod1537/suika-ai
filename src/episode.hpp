#pragma once

#include "hash.hpp"
#include "sim/simulator.hpp"

#include <optional>

namespace sim::detail {

// The numeric values are part of the snapshot format.
enum class CommandKind { Drop, Reseed, PositionedDrop, LiveDrop, Frame, TimedDrop, Wait };
struct Command {
    CommandKind kind;
    uint64_t tick, value;
    float position{};
};

inline bool HasPosition(CommandKind kind) {
    return kind == CommandKind::PositionedDrop || kind == CommandKind::LiveDrop;
}

struct Journal {
    explicit Journal(uint64_t seed);
    void Record(uint64_t tick, CommandKind kind, uint64_t value, float position = 0);

    uint64_t seed;
    std::vector<Command> commands;
    Fingerprint hash;
};

struct TokenQueue {
    TokenQueue(const SimulatorConfig& config, uint64_t seed);
    void Reseed(const SimulatorConfig& config, uint64_t seed);
    void Advance(const SimulatorConfig& config, uint32_t turn);

    uint64_t rng{};
    uint16_t current{}, next{};

private:
    uint16_t Draw(const SimulatorConfig& config);
};

// One episode spans many decisions. The physics boards report outcomes here
// so a merge updates the reward, score and event stream in the same operation.
struct Episode {
    Episode(const SimulatorConfig& config, uint64_t seed);
    std::optional<ObjectState> BeginDrop(const SimulatorConfig& config, CommandKind kind,
                                         float position, size_t object_count);
    void BeginWait(uint32_t ticks);
    ObjectState NewObject(uint16_t type);
    uint64_t NextTick();
    void AddMerge(const MergeEvent& event);
    void CheckPhysics(const ObjectState& object, const SimulatorConfig& config);
    void EndDecision(TerminationReason reason, bool timed_out = false);
    void Fail(TerminationReason reason, uint64_t entity, const char* kind, bool timed_out = false);
    bool Finished() const { return info.termination_reason != TerminationReason::None; }
    int64_t Reward() const { return info.score - score_before; }

    TokenQueue tokens;
    StepInfo info;
    uint64_t next_entity{1}, active_entity{};
    int64_t score_before{};
    float drop_x{};
    bool active{}, live{}, timed{};
    uint32_t wait_ticks{}, consecutive_waits{};

private:
    void BeginInterval();
};

struct BoardTimers {
    uint32_t cooldown{}, danger{}, stable{};
};

}  // namespace sim::detail
