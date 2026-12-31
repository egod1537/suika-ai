#pragma once

#include "sim/config.hpp"

#include <memory>
#include <string_view>
#include <variant>
#include <vector>

namespace sim {

enum class TerminationReason { None, DangerLine, MaxTurns, InvalidPhysicsState, ObjectOutOfBounds };
const char* Name(TerminationReason reason);

struct ObjectState {
    uint64_t id{};
    uint16_t type{};
    float x{}, y{}, vx{}, vy{}, angle{}, angular_velocity{};
    bool sleeping{}, has_contacted{};
    uint64_t birth_tick{};
};

struct MergeEvent {
    uint64_t tick{}, first{}, second{}, result_id{};
    uint16_t input_type{};
    int32_t result_type{-1};
    int64_t points{};
    bool position_corrected{};
    float x{}, y{};
};

struct ContactEvent {
    uint64_t tick{}, first{}, second{};
    float x{}, y{};
};

struct DebugEvent {
    uint64_t tick{}, entity{};
    std::string kind;
};

// Independent timing protocol. A timed drop returns at the next release
// opportunity. A wait advances the same world without consuming a token.
struct DropAction { uint32_t bin; };
struct WaitAction { uint32_t ticks; };
struct ClassicDrop { uint32_t bin, hold_ticks; bool training_labels{}; };
using TimedAction = std::variant<DropAction, WaitAction>;
using ClassicInterval = std::variant<ClassicDrop, WaitAction>;

struct RemovalBoard {
    uint64_t tick{};
    std::vector<std::array<float, 3>> objects;  // World x, y and visible tier, after resolution.
};

struct StepInfo {
    int64_t score{};
    uint32_t turn{}, physics_ticks{};
    uint64_t total_physics_ticks{};
    bool decision_timeout{};
    TerminationReason termination_reason{};
    uint32_t cancelled_drops{};
    std::vector<MergeEvent> merges;
    // Multi-step Classic updates as (tick offset in this turn, step count).
    std::vector<std::array<uint32_t, 2>> frame_steps;
    std::vector<ContactEvent> contacts;
    std::vector<DebugEvent> debug_events;
    bool classic_interval{};
    std::vector<RemovalBoard> removals;
    // Optional two-tick motion labels in observation order. No identifiers.
    std::vector<std::array<float, 7>> training_motion;
};

struct ObservationSchema {
    size_t max_objects, object_features, global_features, actions, token_types, spawnable_types;
};

struct Observation {
    std::vector<float> objects, global;
    std::vector<uint8_t> object_mask, action_mask;
    float danger_timer{};
};

struct StepResult {
    Observation observation;
    int64_t reward{};
    bool terminated{}, truncated{};
    StepInfo info;
};

struct RenderObject {
    uint64_t id;
    uint16_t type;
    float x, y, vx, vy, angle;
    bool landed{};
};

struct MergeVisual {
    uint64_t tick, result_id;
    RenderObject first, second;
};

struct RenderState {
    std::vector<RenderObject> objects;
    std::vector<MergeVisual> eliminating;
    std::vector<ContactEvent> contacts;
    float board_width{}, board_height{}, drop_height{}, danger_line{}, drop_x{};
    std::vector<float> radii;
    uint16_t current_token{}, next_token{};
    int64_t score{};
    uint32_t turn{};
    bool can_drop{};
    bool has_current{true};
    TerminationReason termination_reason{};
};

struct InternalState {
    std::vector<ObjectState> objects;
    uint64_t tick{}, seed{}, rng_state{}, next_entity{};
    uint32_t turn{}, cooldown{}, danger_ticks{}, stable_ticks{};
    int64_t score{};
    uint16_t current_token{}, next_token{};
    float drop_x{};
    bool decision_active{};
    TerminationReason termination_reason{};
};

struct BuildInfo {
    const char* engine;
    const char* version;
    const char* build;
    const char* compiler;
};

enum class SnapshotMode { Exact, Fast };

class Snapshot {
public:
    // The serialized representation is the replayable journal. Native images stay in memory.
    std::string Serialize() const;
    static Snapshot Deserialize(std::string_view bytes);
    SnapshotMode Mode() const;

private:
    struct Data;
    explicit Snapshot(std::shared_ptr<const Data> data);
    std::shared_ptr<const Data> data_;
    friend class Simulator;
};

class Simulator {
public:
    explicit Simulator(const SimulatorConfig& config);
    ~Simulator();

    Observation Reset(uint64_t seed);
    StepResult Step(uint32_t action);
    void ValidateClassic(const ClassicDrop& action) const;
    StepResult StepClassic(const ClassicDrop& action);
    void ValidateClassicInterval(const ClassicInterval& action) const;
    StepResult StepClassicInterval(const ClassicInterval& action);
    // Replay an existing 512-bin command with the recording's exact rounding.
    StepResult ReplayClassicDrop(uint32_t bin, float recorded_position);
    void ValidateTimed(const TimedAction& action) const;
    void BeginTimed(const TimedAction& action);
    StepResult StepTimed(const TimedAction& action);
    bool CanWait() const;
    Observation Observe() const;
    Snapshot CreateSnapshot(SnapshotMode mode = SnapshotMode::Exact) const;
    void RestoreSnapshot(const Snapshot& snapshot);
    std::unique_ptr<Simulator> Clone(SnapshotMode mode = SnapshotMode::Exact) const;
    void ReseedFuture(uint64_t seed);
    void SetPublicOpeningTokens(std::vector<uint16_t> tokens);
    std::vector<uint8_t> GetLegalActions() const;
    bool IsTerminated() const;
    bool IsTruncated() const;
    bool IsFinished() const;
    bool CanDrop() const;
    bool DecisionActive() const;
    InternalState InspectState() const;
    RenderState GetRenderState() const;
    ObservationSchema GetSchema() const;
    const SimulatorConfig& Config() const { return config_; }
    const std::string& ConfigHash() const { return config_hash_; }
    static BuildInfo GetBuildInfo();
    const char* Engine() const;
    std::string StateHash() const;

    // These operations are also used by Step so the viewer runs the same tick pipeline.
    void ValidateAction(uint32_t action) const;
    float ActionPosition(uint32_t action) const;
    float PlayerPosition(float position, float axis, float seconds) const;
    void BeginDecision(uint32_t action);
    void BeginDecisionAtPosition(uint32_t action, float position);
    void BeginDesktopDecisionAtPosition(uint32_t action, float position);
    bool AdvanceTick();
    // Run one interactive player update, including all fixed steps due in
    // that frame. The Classic director processes the collision queue once.
    bool AdvanceFrame(uint32_t ticks);
    StepResult LastResult() const;
    int64_t Reward() const;
    const StepInfo& Info() const;

    // State-only operations for C++ callers that do not need a policy tensor.
    void ResetState(uint64_t seed);
    void RunDecision(uint32_t action);

private:
    friend class BatchSimulator;
    struct Runtime;
    Simulator(const SimulatorConfig& config, bool initialize);
    enum class DropMode { Discrete, Positioned, Live, Timed };
    void StartDrop(uint32_t action, float position, DropMode mode);
    StepResult AdvanceClassicInterval(const ClassicInterval& action, float position);
    SimulatorConfig config_;
    std::string config_hash_;
    std::unique_ptr<Runtime> run_;
};

}  // namespace sim
