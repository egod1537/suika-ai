#pragma once

#include "sim/simulator.hpp"

#include <box2d/box2d.h>

namespace sim::detail {

struct Body {
    b2BodyId id{};
    b2ShapeId shape{};
};

struct Contact {
    uint64_t first{}, second{};
    float x{}, y{};
};

class PhysicsWorld {
public:
    explicit PhysicsWorld(const SimulatorConfig& config);
    explicit PhysicsWorld(const std::vector<uint8_t>& image);
    ~PhysicsWorld();
    PhysicsWorld(const PhysicsWorld&) = delete;
    PhysicsWorld& operator=(const PhysicsWorld&) = delete;

    Body Spawn(const TokenConfig& token, const ObjectState& state, bool rotation, bool bullet = true,
               bool dynamic = true, float shape_scale = 1.0f, bool enabled = true,
               float linear_damping = 0.0f, float angular_damping = 0.0f);
    void SetRadius(Body body, float radius);
    void Activate(Body body, float vx, float vy);
    void Destroy(Body body);
    void Read(Body body, ObjectState& state) const;
    void Reposition(Body body, float x, float y);
    void Step(float dt, uint32_t substeps);
    void Collect(std::vector<Contact>& contacts, bool include_position) const;
    std::vector<uint8_t> Capture() const;
    void Rebind(Body& body, uint64_t entity);
    float Mass(Body body) const;

private:
    void Register(b2ShapeId shape, uint64_t entity);
    uint64_t Entity(b2ShapeId shape) const;
    b2WorldId world_{};
    std::vector<uint64_t> entities_;
};

}  // namespace sim::detail
