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
    if (action.training_labels && action.hold_ticks < 2)
        throw std::invalid_argument("motion labels require at least two hold ticks");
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

void Simulator::ValidateClassicInterval(const ClassicInterval& action) const {
    if (const auto* drop = std::get_if<ClassicDrop>(&action)) {
        ValidateClassic(*drop);
        return;
    }
    if (!config_.IsClassic() || !DecisionActive() || !CanDrop())
        throw std::logic_error("waiting requires a live Classic board after release");
    const auto ticks = std::get<WaitAction>(action).ticks;
    if (!ticks || ticks > config_.physics_hz)
        throw std::invalid_argument("wait requires 1 tick to 1 second");
}

StepResult Simulator::StepClassicInterval(const ClassicInterval& action) {
    ValidateClassicInterval(action);
    const auto* drop = std::get_if<ClassicDrop>(&action);
    return AdvanceClassicInterval(action, drop ? ActionPosition(drop->bin) : 0.0f);
}

StepResult Simulator::ReplayClassicDrop(uint32_t bin, float position) {
    const ClassicDrop drop{bin, 0};
    ValidateClassic(drop);
    // Browser actors interpolate the two calibrated float endpoints in double
    // precision before conversion to the recorded float. Do not round a second
    // time via the native float fraction, or allow any new aiming positions.
    if (config_.action_bins != 512) throw std::invalid_argument("expected 512 Classic bins");
    const double lo = ActionPosition(0), hi = ActionPosition(511);
    const float web = static_cast<float>(lo + (hi - lo) * (static_cast<double>(bin) / 511.0));
    if (position != ActionPosition(bin) && position != web)
        throw std::invalid_argument("recorded position does not match bin");
    return AdvanceClassicInterval(drop, position);
}

StepResult Simulator::AdvanceClassicInterval(const ClassicInterval& action, float position) {
    // A wait just lets the open aiming interval run. The existing command
    // journal already represents such a pause by the exact number of ticks.
    const auto score = Info().score;
    const auto tick = Info().total_physics_ticks;
    const auto* drop = std::get_if<ClassicDrop>(&action);
    if (drop) BeginDesktopDecisionAtPosition(drop->bin, position);
    const auto merges = Info().merges.size();
    const auto contacts = Info().contacts.size();
    const auto debug = Info().debug_events.size();
    std::vector<RemovalBoard> residual;
    const auto advance = [&] {
        const auto before = Info().merges.size();
        AdvanceTick();
        const auto& events = Info().merges;
        for (size_t i = before; i < events.size(); ++i) {
            if (events[i].result_type >= 0 ||
                    size_t(events[i].input_type) + 1 != config_.tokens.size()) continue;
            // Record the residual at the end of this physics tick, even when
            // the interval continues. Only observed geometry leaves the core.
            RemovalBoard board;
            board.tick = events[i].tick;
            for (size_t k = 0; k < run_->ObjectCount(); ++k) {
                const auto& o = run_->ObjectAt(k);
                board.objects.push_back({o.x, o.y, static_cast<float>(o.type)});
            }
            residual.push_back(std::move(board));
        }
    };
    if (drop) while (!CanDrop() && !IsFinished()) advance();
    const auto ticks = drop ? drop->hold_ticks : std::get<WaitAction>(action).ticks;
    std::vector<ObjectState> previous;
    uint64_t at{};
    const bool observe = drop && drop->training_labels;
    for (uint32_t i = 0; i < ticks && !IsFinished(); ++i) {
        if (observe && i + 2 == ticks) {
            at = Info().total_physics_ticks;
            previous.reserve(run_->ObjectCount());
            for (size_t k = 0; k < run_->ObjectCount(); ++k) previous.push_back(run_->ObjectAt(k));
        }
        advance();
    }

    // Slice a copy, never reset the open turn's score, timeout or event log.
    auto result = LastResult();
    auto& info = result.info;
    info.merges.erase(info.merges.begin(), info.merges.begin() + merges);
    info.contacts.erase(info.contacts.begin(), info.contacts.begin() + contacts);
    info.debug_events.erase(info.debug_events.begin(), info.debug_events.begin() + debug);
    info.frame_steps.clear();
    info.physics_ticks = static_cast<uint32_t>(info.total_physics_ticks - tick);
    info.classic_interval = true;
    info.removals = std::move(residual);
    if (observe) {
        // Training-only diagnostics on the returned copy. Physics, flags and
        // the replay journal are identical whether enabled or disabled.
        const float inv_dt = static_cast<float>(config_.physics_hz) / 2;
        info.training_motion.reserve(run_->ObjectCount());
        for (size_t k = 0; k < run_->ObjectCount(); ++k) {
            const auto& o = run_->ObjectAt(k);
            const auto prior = std::find_if(previous.begin(), previous.end(), [&](const auto& p) {
                return p.id == o.id && p.type == o.type;
            });
            std::array<float, 7> values{};
            if (prior != previous.end() && info.total_physics_ticks == at + 2 && o.birth_tick < at) {
                values = {std::sin(o.angle), std::cos(o.angle), o.angular_velocity,
                          (o.vx - prior->vx) * inv_dt, (o.vy - prior->vy) * inv_dt,
                          (o.angular_velocity - prior->angular_velocity) * inv_dt, 1.f};
            }
            info.training_motion.push_back(values);
        }
    }
    result.reward = info.score - score;
    return result;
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
    // A released Classic live drop is still active while the player aims.
    // Permit independent chance samples only at a new decision boundary.
    if (DecisionActive() && !(config_.IsClassic() && CanDrop()))
        throw std::logic_error("reseed between decisions");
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
