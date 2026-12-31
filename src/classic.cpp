#include "classic.hpp"

#include <stdexcept>

#ifdef MERGE_SIM_PHYSX
#include <PxPhysicsAPI.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <unordered_map>

namespace sim::classic {
namespace {

using namespace physx;

template<class T>
struct Release {
    void operator()(T* p) const { p->release(); }
};
template<class T>
using Owned = std::unique_ptr<T, Release<T>>;

struct Errors final : PxErrorCallback {
    void reportError(PxErrorCode::Enum, const char* message, const char* file, int line) override {
        std::fprintf(stderr, "PhysX %s (%s %d)\n", message, file, line);
    }
};

// A policy batch already distributes independent scenes over worker threads.
// Dispatch each small scene synchronously, without a second thread pool.
struct Dispatcher final : PxCpuDispatcher {
    void submitTask(PxBaseTask& task) override {
        task.run();
        task.release();
    }
    PxU32 getWorkerCount() const override { return 0; }
};

struct Sdk {
    PxDefaultAllocator allocator;
    Errors errors;
    Dispatcher dispatcher;
    std::mutex creation;
    Owned<PxFoundation> foundation;
    Owned<PxPhysics> physics;

    Sdk() {
        foundation.reset(PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors));
        if (!foundation) throw std::runtime_error("could not initialize PhysX foundation");
        physics.reset(PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), false));
        if (!physics) throw std::runtime_error("could not initialize PhysX");
    }
};

Sdk& Engine() {
    static Sdk sdk;
    return sdk;
}

enum Shape : PxU32 { Fruit, Floor, Wall, Top };

PxFilterFlags Filter(PxFilterObjectAttributes a, PxFilterData da, PxFilterObjectAttributes b,
                     PxFilterData db, PxPairFlags& flags, const void*, PxU32) {
    if (PxFilterObjectIsTrigger(a) || PxFilterObjectIsTrigger(b)) {
        flags = PxPairFlag::eTRIGGER_DEFAULT;
    } else {
        flags = PxPairFlag::eCONTACT_DEFAULT;
        if (da.word0 != Wall && db.word0 != Wall) {
            flags |= PxPairFlag::eNOTIFY_TOUCH_FOUND | PxPairFlag::eNOTIFY_TOUCH_PERSISTS |
                     PxPairFlag::eNOTIFY_TOUCH_LOST | PxPairFlag::eNOTIFY_CONTACT_POINTS;
        }
    }
    return PxFilterFlag::eDEFAULT;
}

class Scene final : public World, private PxSimulationEventCallback {
    // The simulator reports distances from the *inside* left and bottom
    // faces. Keep PhysX in Unity world coordinates, including the Z plane.
    float half_width_, floor_y_, linear_damping_, angular_damping_;
    bool rotation_, sleeping_;
    Owned<PxScene> scene_;
    Owned<PxMaterial> frame_;
    std::vector<Owned<PxMaterial>> materials_;
    std::unordered_map<uint64_t, Owned<PxRigidDynamic>> actors_;
    Owned<PxRigidDynamic> held_;
    std::vector<uint64_t> overlapping_, exits_;

    static uint64_t Id(const PxActor& actor) {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(actor.userData));
    }

    void Box(Shape kind, float x, float y, float w, float h, float angle = 0) {
        const PxTransform pose(PxVec3(x, y, 0), PxQuat(angle, PxVec3(0, 0, 1)));
        auto& physics = *Engine().physics;
        auto* actor = physics.createRigidStatic(pose);
        if (!actor) throw std::runtime_error("could not allocate Classic frame");
        const PxShapeFlags flags = kind == Top ? PxShapeFlag::eTRIGGER_SHAPE : PxShapeFlag::eSIMULATION_SHAPE;
        Owned<PxShape> shape(physics.createShape(PxBoxGeometry(w / 2, h / 2, 0.5f), *frame_, true, flags));
        shape->setSimulationFilterData(PxFilterData(kind, 0, 0, 0));
        shape->setContactOffset(0.01f);
        actor->attachShape(*shape);
        scene_->addActor(*actor);
        walls_.emplace_back(actor);
    }

    std::vector<Owned<PxRigidStatic>> walls_;

    void onContact(const PxContactPairHeader& header, const PxContactPair* pairs, PxU32 count) override {
        if (header.flags & (PxContactPairHeaderFlag::eREMOVED_ACTOR_0 |
                            PxContactPairHeaderFlag::eREMOVED_ACTOR_1)) return;
        auto a = Id(*header.actors[0]);
        auto b = Id(*header.actors[1]);
        if (!a) std::swap(a, b);
        for (PxU32 i = 0; i < count; ++i) {
            const auto& pair = pairs[i];
            if (pair.flags & (PxContactPairFlag::eREMOVED_SHAPE_0 | PxContactPairFlag::eREMOVED_SHAPE_1)) continue;
            if (pair.events & PxPairFlag::eNOTIFY_TOUCH_LOST) {
                if (a && b) {
                    exits_.push_back(a);
                    exits_.push_back(b);
                }
                continue;
            }
            PxContactPairPoint point{};
            if (!pair.extractContacts(&point, 1)) continue;
            contacts.push_back({a, b, point.position.x + half_width_, point.position.y - floor_y_,
                                pair.events.isSet(PxPairFlag::eNOTIFY_TOUCH_FOUND)});
        }
    }

    void onTrigger(PxTriggerPair* pairs, PxU32 count) override {
        for (PxU32 i = 0; i < count; ++i) {
            const auto& pair = pairs[i];
            if (pair.flags & PxTriggerPairFlag::eREMOVED_SHAPE_OTHER) continue;
            auto id = Id(*pair.otherActor);
            if (pair.status == PxPairFlag::eNOTIFY_TOUCH_FOUND) overlapping_.push_back(id);
            else {
                Erase(overlapping_, id);
                Erase(trigger_stays, id);
            }
        }
    }

    static void Erase(std::vector<uint64_t>& ids, uint64_t id) {
        ids.erase(std::remove(ids.begin(), ids.end(), id), ids.end());
    }

    void onConstraintBreak(PxConstraintInfo*, PxU32) override {}
    void onWake(PxActor**, PxU32) override {}
    void onSleep(PxActor**, PxU32) override {}
    void onAdvance(const PxRigidBody* const*, const PxTransform*, const PxU32) override {}

public:
    explicit Scene(const SimulatorConfig& c)
        : half_width_(c.board_width * .5f), floor_y_(-.53f - 4.319f + .5f),
          linear_damping_(c.linear_damping), angular_damping_(c.angular_damping),
          rotation_(c.rotation), sleeping_(c.sleeping) {
        auto& sdk = Engine();
        auto& physics = *sdk.physics;
        const std::lock_guard<std::mutex> lock(sdk.creation);
        PxSceneDesc desc(physics.getTolerancesScale());
        desc.gravity = PxVec3(c.gravity[0], c.gravity[1], 0);
        desc.cpuDispatcher = &sdk.dispatcher;
        desc.filterShader = Filter;
        desc.simulationEventCallback = this;
        desc.bounceThresholdVelocity = 2;
        desc.solverType = PxSolverType::ePGS;
        desc.broadPhaseType = PxBroadPhaseType::eSAP;
        scene_.reset(physics.createScene(desc));
        if (!scene_) throw std::runtime_error("could not create Classic scene");
        frame_.reset(physics.createMaterial(c.friction, c.friction, c.restitution));
        for (const auto& token : c.tokens) {
            materials_.emplace_back(physics.createMaterial(token.friction, token.friction, token.restitution));
            // Recompute the friction arm from the current contact. Reusing
            // an anchor from the first penetration changes the torque of a
            // later impact even after the sphere has settled onto the floor.
            materials_.back()->setFlag(PxMaterialFlag::eDISABLE_STRONG_FRICTION, true);
        }
        // Skins/Classic/Prefabs/Game/Box/GameBox, including both angled GuideBars.
        constexpr float box_y = -.53f;
        Box(Floor, 0, floor_y_ - .5f, 8, 1);
        Box(Wall, -half_width_ - .5f, box_y, 1, 8);
        Box(Wall, half_width_ + .5f, box_y, 1, 8);
        Box(Top, 0, floor_y_ + c.danger_line + .5f, 8, 1);
        const float tilt = 2 * std::asin(.16645895f);
        Box(Wall, -5.11f, box_y + 7.44f, 1, 8, tilt);
        Box(Wall, 5.11f, box_y + 7.44f, 1, 8, -tilt);
    }

    void ReserveDrop() override {
        // PopFromNext owns a kinematic body with its collider disabled. Keep
        // it in the scene while the fruit is held. Recreating it on release
        // changes rigid ID ordering (and thus sphere contact anchors) after
        // the two parents of a merge return to the pool.
        held_.reset(Engine().physics->createRigidDynamic(PxTransform(PxIdentity)));
        if (!held_) throw std::runtime_error("could not allocate held fruit");
        held_->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, true);
        scene_->addActor(*held_);
    }

    void Spawn(const ObjectState& state, const TokenConfig& token, bool player_drop) override {
        auto& physics = *Engine().physics;
        float x = state.x - half_width_;
        if (player_drop) {
            // ScreenPointToRay for the orthographic camera. Keep the
            // intermediate float precision, including subpixel inputs.
            const float screen_x = 960.f + x * 108.f;
            x = (screen_x / 1920.f * 2.f - 1.f) * 5.f * (16.f / 9.f);
            x = std::clamp(x, player_min, player_max);
        }
        const PxTransform pose(PxVec3(x, state.y + floor_y_, 0),
                               PxQuat(state.angle, PxVec3(0, 0, 1)));
        if (player_drop && !held_) ReserveDrop();
        Owned<PxRigidDynamic> body(player_drop ? held_.release() : physics.createRigidDynamic(pose));
        Owned<PxShape> shape(physics.createShape(PxSphereGeometry(token.radius), *materials_[state.type], true));
        if (!body || !shape) throw std::runtime_error("could not create Classic fruit");
        if (player_drop) {
            body->setGlobalPose(pose);
            body->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC, false);
        }
        body->userData = reinterpret_cast<void*>(static_cast<uintptr_t>(state.id));
        const PxTransform center(PxVec3(token.center_x, token.center_y, 0));
        shape->setLocalPose(center);
        shape->setContactOffset(.01f);
        body->attachShape(*shape);
        body->setCMassLocalPose(center);
        body->setMass(1.f);
        // Match PhysX's unit-density sphere followed by rescaling to one
        // kilogram. Collapsing the factors changes rounding in a long roll.
        const float r = token.radius;
        const float mass = (4.f / 3.f) * PxPi * r * r * r;
        const float inertia = mass * r * r * .4f * (1.f / mass);
        body->setMassSpaceInertiaTensor(PxVec3(inertia));
        body->setLinearDamping(linear_damping_);
        body->setAngularDamping(angular_damping_);
        body->setMaxAngularVelocity(7);
        body->setMaxDepenetrationVelocity(10);
        body->setSleepThreshold(sleeping_ ? .005f : 0.f);
        body->setSolverIterationCounts(6, 1);
        auto locks = PxRigidDynamicLockFlag::eLOCK_LINEAR_Z | PxRigidDynamicLockFlag::eLOCK_ANGULAR_X |
                     PxRigidDynamicLockFlag::eLOCK_ANGULAR_Y;
        if (!rotation_) locks |= PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z;
        body->setRigidDynamicLockFlags(locks);
        if (!player_drop) scene_->addActor(*body);
        actors_.emplace(state.id, std::move(body));
    }

    void Destroy(uint64_t id) override {
        Erase(overlapping_, id);
        actors_.erase(id);
    }

    void Read(ObjectState& state) const override {
        const auto& actor = *actors_.at(state.id);
        const auto pose = actor.getGlobalPose();
        const auto velocity = actor.getLinearVelocity();
        state.x = pose.p.x + half_width_;
        state.y = pose.p.y - floor_y_;
        state.vx = velocity.x;
        state.vy = velocity.y;
        state.angle = 2.f * std::atan2(pose.q.z, pose.q.w);
        state.angular_velocity = actor.getAngularVelocity().z;
        state.sleeping = actor.isSleeping();
    }

    void Step(float dt) override {
        contacts.clear();
        exits_.clear();
        trigger_stays = overlapping_;
        // Fruit.FixedUpdate uses Vector3.down * 10, in addition to gravity.
        for (const auto& actor : actors_) actor.second->addForce(PxVec3(0, -10, 0));
        scene_->simulate(dt);
        if (!scene_->fetchResults(true)) throw std::runtime_error("Classic physics step failed");
        // OnCollisionExit runs on each surviving fruit and clears the other's Y/Z velocity.
        for (auto id : exits_) {
            auto& actor = *actors_.at(id);
            actor.setLinearVelocity(PxVec3(actor.getLinearVelocity().x, 0, 0));
        }
    }
};
}  // namespace

std::unique_ptr<World> World::Create(const SimulatorConfig& config) {
    return std::make_unique<Scene>(config);
}
}  // namespace sim::classic
#else
std::unique_ptr<sim::classic::World> sim::classic::World::Create(const SimulatorConfig&) {
    throw std::runtime_error("Classic requires a build with MERGE_SIM_PHYSX=ON");
}
#endif
