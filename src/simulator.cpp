#include "sim/simulator.hpp"
#include "rules.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace sim {

using detail::CommandKind;

const char* Name(TerminationReason reason) {
    switch (reason) {
    case TerminationReason::None: return "none";
    case TerminationReason::DangerLine: return "danger_line";
    case TerminationReason::MaxTurns: return "max_turns";
    case TerminationReason::InvalidPhysicsState: return "invalid_physics_state";
    case TerminationReason::ObjectOutOfBounds: return "object_out_of_bounds";
    }
    return "unknown";
}

Simulator::Simulator(const SimulatorConfig& config) : Simulator(config, true) {}

Simulator::Simulator(const SimulatorConfig& config, bool initialize) : config_(config) {
    config_.Validate();
    config_hash_ = config_.Hash();
    if (initialize) ResetState(0);
}

Simulator::~Simulator() = default;

void Simulator::ResetState(uint64_t seed) {
    run_ = std::make_unique<Runtime>(config_, seed);
}

void Simulator::SetPublicOpeningTokens(std::vector<uint16_t> tokens) {
    // A rejected script must leave both the running stream and hash intact.
    auto updated = config_;
    updated.public_opening_tokens = std::move(tokens);
    updated.Validate();
    auto hash = updated.Hash();
    config_ = std::move(updated);
    config_hash_ = std::move(hash);
}

Observation Simulator::Reset(uint64_t seed) {
    ResetState(seed);
    return Observe();
}

void Simulator::ValidateAction(uint32_t action) const {
    if (action >= config_.action_bins) throw std::out_of_range("action is outside the configured bins");
    if (IsFinished()) throw std::logic_error("episode has finished; reset before stepping");
    if (!CanDrop()) throw std::logic_error("a decision is already active");
}

float Simulator::ActionPosition(uint32_t action) const {
    if (action >= config_.action_bins) throw std::out_of_range("action is outside the configured bins");
    const float fraction = static_cast<float>(action) / static_cast<float>(config_.action_bins - 1);
    if (config_.IsClassic()) {
        return PlayerPosition(config_.board_width / 2 + classic::player_min +
                              fraction * (classic::player_max - classic::player_min), 0, 0);
    }
    const float minimum = config_.tokens[run_->game.tokens.current].radius + config_.drop_epsilon;
    return std::min(config_.board_width - minimum, minimum + fraction * (config_.board_width - 2 * minimum));
}

float Simulator::PlayerPosition(float position, float axis, float seconds) const {
    if (!config_.IsClassic() || !std::isfinite(position) || !std::isfinite(axis) || std::abs(axis) > 1 ||
        !std::isfinite(seconds) || seconds < 0) throw std::invalid_argument("invalid Classic player input");
    return std::clamp(position + axis * classic::player_speed * seconds,
                      config_.board_width / 2 + classic::player_min, config_.board_width / 2 + classic::player_max);
}

void Simulator::ValidateClassic(const ClassicDrop& action) const {
    if (!config_.IsClassic()) throw std::logic_error("Classic web profile required");
    if (action.hold_ticks > config_.physics_hz) throw std::invalid_argument("aiming duration exceeds one second");
    ValidateAction(action.bin);
}

StepResult Simulator::StepClassic(const ClassicDrop& action) {
    ValidateClassic(action);
    // Identical to a web drop at the selected bin followed by single-tick
    // advances. Keep the live decision open while the player aims for the next.
    BeginDesktopDecisionAtPosition(action.bin, ActionPosition(action.bin));
    while (!CanDrop() && !IsFinished()) AdvanceTick();
    for (uint32_t i = 0; i < action.hold_ticks && !IsFinished(); ++i) AdvanceTick();
    return LastResult();
}

bool Simulator::CanWait() const {
    const auto& game = run_->game;
    return game.timed && !game.active && !IsFinished() && game.consecutive_waits < 2;
}

void Simulator::ValidateTimed(const TimedAction& action) const {
    if (config_.IsClassic() || config_.public_opening_sequence || !config_.public_opening_tokens.empty())
        throw std::logic_error("timed actions require the independent stochastic environment");
    if (DecisionActive()) throw std::logic_error("an interval is still active");
    if (const auto* drop = std::get_if<DropAction>(&action)) {
        ValidateAction(drop->bin);
    } else {
        const auto ticks = std::get<WaitAction>(action).ticks;
        if (!ticks || ticks > config_.physics_hz) throw std::invalid_argument("wait requires 1 tick to 1 second");
        if (!CanWait()) throw std::logic_error("wait requires a timed drop and at most two consecutive waits");
    }
}

void Simulator::BeginTimed(const TimedAction& action) {
    ValidateTimed(action);
    if (const auto* drop = std::get_if<DropAction>(&action)) {
        StartDrop(drop->bin, ActionPosition(drop->bin), DropMode::Timed);
    } else {
        const auto ticks = std::get<WaitAction>(action).ticks;
        run_->journal.Record(Info().total_physics_ticks, CommandKind::Wait, ticks);
        run_->game.BeginWait(ticks);
    }
}

StepResult Simulator::StepTimed(const TimedAction& action) {
    BeginTimed(action);
    while (DecisionActive()) AdvanceTick();
    return LastResult();
}

void Simulator::BeginDecision(uint32_t action) {
    StartDrop(action, ActionPosition(action), DropMode::Discrete);
}

void Simulator::BeginDecisionAtPosition(uint32_t action, float position) {
    StartDrop(action, position, DropMode::Positioned);
}

void Simulator::BeginDesktopDecisionAtPosition(uint32_t action, float position) {
    StartDrop(action, position, DropMode::Live);
}

void Simulator::StartDrop(uint32_t action, float position, DropMode mode) {
    ValidateAction(action);
    auto& game = run_->game;
    if (!std::isfinite(position) || position < ActionPosition(0) || position > ActionPosition(config_.action_bins - 1)) {
        throw std::out_of_range("drop position is outside the configured board");
    }
    const auto kind = mode == DropMode::Timed ? CommandKind::TimedDrop :
                      mode == DropMode::Discrete ? CommandKind::Drop :
                      mode == DropMode::Live ? CommandKind::LiveDrop : CommandKind::PositionedDrop;
    run_->journal.Record(game.info.total_physics_ticks, kind, action, position);
    const auto drop = game.BeginDrop(config_, kind, position, run_->ObjectCount());
    if (!drop) return;
    std::visit([&](auto& board) { board.Drop(config_, *drop); }, run_->board);
}

bool Simulator::AdvanceFrame(uint32_t ticks) {
    auto& game = run_->game;
    if (!config_.IsClassic()) throw std::logic_error("frame updates require the Classic engine");
    if (!game.active) throw std::logic_error("begin a decision before advancing physics");
    // At most 1/3 second of fixed steps can accumulate in one Unity frame.
    if (ticks == 0 || ticks > (config_.physics_hz + 2) / 3 || (!game.live && ticks != 1)) {
        throw std::invalid_argument("invalid Classic frame duration");
    }
    if (ticks > 1) {
        run_->journal.Record(game.info.total_physics_ticks, CommandKind::Frame, ticks);
        game.info.frame_steps.push_back({game.info.physics_ticks, ticks});
    }
    std::get<classic::Board>(run_->board).AdvanceFrame(config_, ticks);
    return game.active;
}

bool Simulator::AdvanceTick() {
    if (config_.IsClassic()) return AdvanceFrame(1);
    if (!DecisionActive()) throw std::logic_error("begin a decision before advancing physics");
    std::get<detail::BoxBoard>(run_->board).AdvanceTick(config_);
    return DecisionActive();
}

void Simulator::RunDecision(uint32_t action) {
    BeginDecision(action);
    while (DecisionActive()) AdvanceTick();
}

StepResult Simulator::Step(uint32_t action) {
    RunDecision(action);
    return LastResult();
}

StepResult Simulator::LastResult() const {
    return {Observe(), Reward(), IsTerminated(), IsTruncated(), Info()};
}

int64_t Simulator::Reward() const { return run_->game.Reward(); }

const StepInfo& Simulator::Info() const { return run_->game.info; }

bool Simulator::IsTerminated() const { return Info().termination_reason == TerminationReason::DangerLine; }

bool Simulator::IsTruncated() const {
    const auto reason = Info().termination_reason;
    return reason == TerminationReason::MaxTurns || detail::IsError(reason);
}

bool Simulator::IsFinished() const { return run_->game.Finished(); }

bool Simulator::DecisionActive() const { return run_->game.active; }

bool Simulator::CanDrop() const {
    if (IsFinished()) return false;
    if (!DecisionActive()) return true;
    if (!run_->game.live) return false;
    return std::visit([](const auto& board) { return board.DropReady(); }, run_->board);
}

void Simulator::ReseedFuture(uint64_t seed) {
    if (DecisionActive()) throw std::logic_error("reseed between decisions");
    run_->journal.Record(Info().total_physics_ticks, CommandKind::Reseed, seed);
    run_->game.tokens.Reseed(config_, seed);
}

BuildInfo Simulator::GetBuildInfo() {
    return {MERGE_SIM_ENGINE, MERGE_SIM_VERSION, MERGE_SIM_BUILD, MERGE_SIM_COMPILER};
}

const char* Simulator::Engine() const {
    return config_.IsClassic() ? "PhysX 4.1.2" : GetBuildInfo().engine;
}

}  // namespace sim
