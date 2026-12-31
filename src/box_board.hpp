#pragma once

#include "episode.hpp"
#include "physics.hpp"

#include <utility>

namespace sim::detail {

struct BoxEntity {
    ObjectState state;
    Body body;
    uint64_t dynamic_tick{};
    float activation_vx{}, activation_vy{};
    uint64_t scale_start_tick{};
    uint64_t scale_end_tick{};
    float shape_scale{1.0f};
    float pre_step_y{};
    bool pending_drop{};
};

struct PendingMerge {
    uint64_t first, second, lower, resolve_tick;
};

// A fast snapshot copies only persistent data and the native solver image.
// Handles are rebound to the new world before its first tick.
struct BoxState {
    std::vector<BoxEntity> entities;
    std::vector<PendingMerge> pending_merges;
    BoardTimers timers;
};

class BoxBoard {
public:
    BoxBoard(const SimulatorConfig& config, Episode& episode, std::unique_ptr<PhysicsWorld> world);
    void Drop(const SimulatorConfig& config, ObjectState state);
    void AdvanceTick(const SimulatorConfig& config);
    bool DropReady() const { return data.timers.cooldown == 0; }

    const BoxState& State() const { return data; }
    std::vector<uint8_t> Capture() const { return physics->Capture(); }
    void Restore(const BoxState& saved);

private:
    std::vector<BoxEntity>::iterator Find(uint64_t id);
    void Spawn(ObjectState state, const SimulatorConfig& config, bool dynamic = true,
               uint64_t dynamic_tick = 0, float shape_scale = 1.0f,
               uint64_t scale_start_tick = 0, uint64_t scale_end_tick = 0);
    void Destroy(uint64_t id);
    void UpdateGrowingShapes(const SimulatorConfig& config, uint64_t tick);
    void ActivateBodies(const SimulatorConfig& config, uint64_t tick);
    bool PrepareRelease(BoxEntity& drop, const SimulatorConfig& config, uint64_t tick);
    void CancelPendingDrops();
    bool ReadPhysics(const SimulatorConfig& config);
    void Collect(const SimulatorConfig& config, uint64_t tick);
    void ReservePairs(uint64_t tick);
    bool ResolvePairs(const SimulatorConfig& config, uint64_t tick);
    void Merge(const PendingMerge& pair, const SimulatorConfig& config, uint64_t tick);
    bool CorrectPlacement(ObjectState& result, const SimulatorConfig& config, bool merge,
                          bool* crowded = nullptr) const;
    bool RecoverOverlaps(const SimulatorConfig& config, uint64_t tick);
    void UpdateTimers(const SimulatorConfig& config, uint64_t tick, bool changed);
    void FinishTick(const SimulatorConfig& config);

    Episode& game;
    std::unique_ptr<PhysicsWorld> physics;
    BoxState data;
    std::vector<Contact> contacts;
    std::vector<std::pair<uint64_t, uint64_t>> candidates;
    const uint32_t minimum_interval, settlement, max_duration, free_fall, danger_timeout;
    const uint32_t recovery_interval, merge_delay;
};

}  // namespace sim::detail
