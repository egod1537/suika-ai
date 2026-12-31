#pragma once

#include "sim/simulator.hpp"

namespace sim::classic {

constexpr float initial_angle = 0.7853982f;
constexpr float player_min = -2.66f;
constexpr float player_max = 2.50f;
constexpr float player_speed = 4.0f;

// Only a floor or fruit can give control back to the player. A zero second
// ID denotes the floor. Walls and guides participate in the solver only.
struct Contact {
    uint64_t first, second;
    float x, y;
    bool enter;
};

// No SDK handles escape a scene. Its callbacks only enqueue events, the
// director consumes them after fetchResults and can then safely remove actors.
class World {
public:
    static std::unique_ptr<World> Create(const SimulatorConfig& config);
    virtual ~World() = default;
    virtual void ReserveDrop() = 0;
    virtual void Spawn(const ObjectState& state, const TokenConfig& token, bool player_drop) = 0;
    virtual void Destroy(uint64_t id) = 0;
    virtual void Read(ObjectState& state) const = 0;
    virtual void Step(float dt) = 0;
    std::vector<Contact> contacts;
    std::vector<uint64_t> trigger_stays;
};

}  // namespace sim::classic
