#include "physics.hpp"

#include <algorithm>
#include <mutex>
#include <stdexcept>

namespace sim::detail {
namespace {

// Box2D 3.2 allocates world slots in a process-wide table without synchronization.
// A world step touches only its own slot. Serialize slot allocation and release.
std::mutex& RegistryMutex() {
    static std::mutex mutex;
    return mutex;
}

b2WorldId Create(const b2WorldDef& def) {
    const std::lock_guard<std::mutex> lock(RegistryMutex());
    const auto world = b2CreateWorld(&def);
    if (B2_IS_NULL(world)) throw std::runtime_error("Box2D world limit reached");
    return world;
}

}  // namespace

PhysicsWorld::PhysicsWorld(const SimulatorConfig& config) {
    auto def = b2DefaultWorldDef();
    def.gravity = {config.gravity[0], config.gravity[1]};
    def.contactHertz = config.contact_hertz;
    def.contactDampingRatio = config.contact_damping_ratio;
    def.contactSpeed = config.contact_push_speed;
    def.enableSleep = config.sleeping;
    def.workerCount = 0;
    world_ = Create(def);
    b2World_SetContactRecycleDistance(world_, config.contact_recycle_distance);

    const auto wall_def = b2DefaultBodyDef();
    const auto wall = b2CreateBody(world_, &wall_def);
    auto shape = b2DefaultShapeDef();
    // Keep frame friction independent of the token material in the web profile.
    shape.material.friction = config.public_opening_sequence ? 0.2f : config.friction;
    shape.material.restitution = config.public_opening_sequence ? 0.0f : config.restitution;

    const float width = config.board_width;
    const float height = config.board_height;
    const float padding = config.out_of_bounds_margin;
    const auto floor = b2MakeOffsetBox(width / 2 + padding, padding / 2,
                                       {width / 2, -padding / 2}, b2Rot_identity);
    const auto left = b2MakeOffsetBox(padding / 2, height / 2 + padding,
                                      {-padding / 2, height / 2}, b2Rot_identity);
    const auto right = b2MakeOffsetBox(padding / 2, height / 2 + padding,
                                       {width + padding / 2, height / 2}, b2Rot_identity);
    shape.material.rollingResistance = config.floor_rolling_resistance;
    b2CreatePolygonShape(wall, &shape, &floor);
    shape.material.rollingResistance = 0;
    b2CreatePolygonShape(wall, &shape, &left);
    b2CreatePolygonShape(wall, &shape, &right);
}

PhysicsWorld::PhysicsWorld(const std::vector<uint8_t>& image) {
    const std::lock_guard<std::mutex> lock(RegistryMutex());
    world_ = b2CreateWorldFromSnapshot(image.data(), static_cast<int>(image.size()), 0);
    if (B2_IS_NULL(world_)) throw std::runtime_error("Box2D could not restore the native snapshot");
}

PhysicsWorld::~PhysicsWorld() {
    const std::lock_guard<std::mutex> lock(RegistryMutex());
    b2DestroyWorld(world_);
}

Body PhysicsWorld::Spawn(const TokenConfig& token, const ObjectState& state, bool rotation, bool bullet,
                         bool dynamic, float shape_scale, bool enabled,
                         float linear_damping, float angular_damping) {
    auto def = b2DefaultBodyDef();
    def.type = dynamic ? b2_dynamicBody : b2_staticBody;
    def.isEnabled = enabled;
    def.position = {state.x, state.y};
    def.rotation = b2MakeRot(state.angle);
    if (dynamic) def.linearVelocity = {state.vx, state.vy};
    def.linearDamping = linear_damping;
    def.angularDamping = angular_damping;
    def.angularVelocity = rotation ? state.angular_velocity : 0;
    def.motionLocks.angularZ = !rotation;
    def.isBullet = bullet;
    const auto body = b2CreateBody(world_, &def);

    auto shape = b2DefaultShapeDef();
    shape.density = token.density;
    shape.material.friction = token.friction;
    shape.material.restitution = token.restitution;
    shape.enableContactEvents = true;
    const b2Circle circle{{0, 0}, std::max(0.001f, token.radius * shape_scale)};
    const auto circle_id = b2CreateCircleShape(body, &shape, &circle);
    Register(circle_id, state.id);
    return {body, circle_id};
}

void PhysicsWorld::SetRadius(Body body, float radius) {
    auto circle = b2Shape_GetCircle(body.shape);
    circle.radius = std::max(0.001f, radius);
    b2Shape_SetCircle(body.shape, &circle);
}

void PhysicsWorld::Activate(Body body, float vx, float vy) {
    if (!b2Body_IsEnabled(body.id)) b2Body_Enable(body.id);
    else b2Body_SetType(body.id, b2_dynamicBody);
    b2Body_SetLinearVelocity(body.id, {vx, vy});
    b2Body_SetAwake(body.id, true);
}

void PhysicsWorld::Destroy(Body body) {
    entities_[body.shape.index1] = 0;
    b2DestroyBody(body.id);
}

void PhysicsWorld::Read(Body body, ObjectState& state) const {
    const auto position = b2Body_GetPosition(body.id);
    const auto velocity = b2Body_GetLinearVelocity(body.id);
    state.x = position.x;
    state.y = position.y;
    state.vx = velocity.x;
    state.vy = velocity.y;
    state.angle = b2Rot_GetAngle(b2Body_GetRotation(body.id));
    state.angular_velocity = b2Body_GetAngularVelocity(body.id);
    state.sleeping = !b2Body_IsAwake(body.id);
}

float PhysicsWorld::Mass(Body body) const { return b2Body_GetMass(body.id); }

void PhysicsWorld::Reposition(Body body, float x, float y) {
    b2Body_SetTransform(body.id, {x, y}, b2Body_GetRotation(body.id));
    b2Body_SetAwake(body.id, true);
}

void PhysicsWorld::Step(float dt, uint32_t substeps) {
    b2World_Step(world_, dt, static_cast<int>(substeps));
}

void PhysicsWorld::Collect(std::vector<Contact>& contacts, bool include_position) const {
    contacts.clear();
    const auto events = b2World_GetContactEvents(world_);
    for (int i = 0; i < events.beginCount; ++i) {
        const auto& event = events.beginEvents[i];
        Contact contact{Entity(event.shapeIdA), Entity(event.shapeIdB)};
        if (include_position && b2Contact_IsValid(event.contactId)) {
            const auto data = b2Contact_GetData(event.contactId);
            if (data.manifold.pointCount > 0) {
                const auto center = b2Body_GetWorldCenter(b2Shape_GetBody(data.shapeIdA));
                const auto anchor = data.manifold.points[0].anchorA;
                contact.x = center.x + anchor.x;
                contact.y = center.y + anchor.y;
            }
        }
        contacts.push_back(contact);
    }
}

std::vector<uint8_t> PhysicsWorld::Capture() const {
    const int size = b2World_GetSnapshot(world_, nullptr, 0);
    if (size <= 0) throw std::runtime_error("Box2D could not capture the native snapshot");
    std::vector<uint8_t> image(static_cast<size_t>(size));
    if (b2World_GetSnapshot(world_, image.data(), size) != size) {
        throw std::runtime_error("Box2D native snapshot size changed");
    }
    return image;
}

void PhysicsWorld::Rebind(Body& body, uint64_t entity) {
    // Box2D 3.2 preserves the slot index and generation when loading into a new world.
    body.id.world0 = body.shape.world0 = static_cast<uint16_t>(world_.index1 - 1);
    if (!b2Body_IsValid(body.id) || !b2Shape_IsValid(body.shape)) {
        throw std::runtime_error("invalid body handle after Box2D native restore");
    }
    Register(body.shape, entity);
}

void PhysicsWorld::Register(b2ShapeId shape, uint64_t entity) {
    const auto index = static_cast<size_t>(shape.index1);
    if (entities_.size() <= index) entities_.resize(index + 1);
    entities_[index] = entity;
}

uint64_t PhysicsWorld::Entity(b2ShapeId shape) const {
    const auto index = static_cast<size_t>(shape.index1);
    return index < entities_.size() ? entities_[index] : 0;
}

}  // namespace sim::detail
