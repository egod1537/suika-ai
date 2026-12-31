#pragma once

#include "classic.hpp"
#include "episode.hpp"

namespace sim::classic {

// The scene supplies fixed-step contacts. The board owns the rules that
// interpret them and resolves all pairs once at the end of a player frame.
class Board {
public:
    Board(const SimulatorConfig& config, detail::Episode& episode, std::unique_ptr<World> scene);
    void Drop(const SimulatorConfig& config, ObjectState state);
    void AdvanceFrame(const SimulatorConfig& config, uint32_t ticks);

    bool DropReady() const { return released; }
    const detail::BoardTimers& Timers() const { return timers; }
    const std::vector<ObjectState>& Objects() const { return objects; }
    const std::vector<MergeVisual>& Eliminating() const { return eliminating; }

private:
    struct Pair {
        uint64_t source, target;
        uint16_t type;
    };

    void Spawn(const SimulatorConfig& config, ObjectState state, bool player_drop);
    ObjectState* Lookup(uint64_t id);
    void Destroy(uint64_t id);
    void ReleasePlayer(const SimulatorConfig& config, uint64_t id);
    void Step(const SimulatorConfig& config, uint64_t tick, uint64_t& game_over);
    void Resolve(const SimulatorConfig& config, uint64_t game_over);
    void FinishFrame(const SimulatorConfig& config);

    detail::Episode& game;
    std::unique_ptr<World> world;
    const uint32_t max_duration;
    detail::BoardTimers timers;
    bool released{};
    std::vector<ObjectState> objects;
    std::vector<MergeVisual> eliminating;
    std::vector<Pair> candidates;
};

}  // namespace sim::classic
