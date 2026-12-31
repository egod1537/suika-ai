#include "episode.hpp"
#include "rules.hpp"

namespace sim::detail {
namespace {

uint32_t SteamClassicSeed(uint64_t seed) {
    uint32_t x = static_cast<uint32_t>(seed) + 0x3Eu;
    // FruitsDirectorAbstract..ctor, build 27277319. The XOR with 0x3d0000
    // belongs only to the operand that is shifted right.
    x ^= (x ^ 0x003D0000u) >> 16;
    x = 9u * x;
    x ^= x >> 4;
    x *= 0x27D4EB2Du;
    x ^= x >> 15;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

}  // namespace

Journal::Journal(uint64_t initial_seed) : seed(initial_seed) {
    hash.Integer(seed);
}

void Journal::Record(uint64_t tick, CommandKind kind, uint64_t value, float position) {
    commands.push_back({kind, tick, value, position});
    hash.Integer(static_cast<uint64_t>(kind));
    hash.Integer(tick);
    hash.Integer(value);
    if (HasPosition(kind)) hash.Float(position);
}

TokenQueue::TokenQueue(const SimulatorConfig& config, uint64_t seed) {
    Reseed(config, seed);
    // Consume a draw even for scripted slots so the rest of the stream
    // stays aligned with an episode without an opening sequence.
    current = Draw(config);
    next = Draw(config);
    const auto& opening = config.public_opening_tokens;
    if (config.IsClassic()) {
        if (!opening.empty()) current = opening.front();
        if (opening.size() > 1) next = opening[1];
    } else if (config.public_opening_sequence && config.tokens.size() >= 11) {
        current = 0;
        next = opening.empty() ? 0 : opening.front();
    }
}

void TokenQueue::Reseed(const SimulatorConfig& config, uint64_t seed) {
    rng = config.IsClassic() ? SteamClassicSeed(seed) : seed;
}

void TokenQueue::Advance(const SimulatorConfig& config, uint32_t turn) {
    current = next;
    next = Draw(config);
    // Classic scripts both preview slots. The web opening starts after
    // the fixed first fruit, so its scripted indices are one slot earlier.
    const bool classic = config.IsClassic();
    if (!classic && !(config.public_opening_sequence && config.tokens.size() >= 11)) return;
    const size_t index = static_cast<size_t>(turn) + (classic ? 1 : 0);
    if (index < config.public_opening_tokens.size()) next = config.public_opening_tokens[index];
}

uint16_t TokenQueue::Draw(const SimulatorConfig& config) {
    if (config.IsClassic()) {
        const uint32_t old_state = static_cast<uint32_t>(rng);
        uint32_t state = old_state;
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        rng = state;
        return static_cast<uint16_t>((static_cast<uint64_t>(old_state) * 5u) >> 32);
    }
    const auto& distribution = config.spawn_distribution;
    // SplitMix64 and an explicit 53-bit conversion avoid library-specific distributions.
    uint64_t random = (rng += 0x9e3779b97f4a7c15ULL);
    random = (random ^ (random >> 30)) * 0xbf58476d1ce4e5b9ULL;
    random = (random ^ (random >> 27)) * 0x94d049bb133111ebULL;
    random ^= random >> 31;
    const double sample = static_cast<double>(random >> 11) * 0x1.0p-53;
    double cumulative = 0;
    uint16_t last_nonzero = 0;
    for (uint16_t i = 0; i < distribution.size(); ++i) {
        if (distribution[i] > 0) last_nonzero = i;
        cumulative += distribution[i];
        if (sample < cumulative) return i;
    }
    return last_nonzero;
}

Episode::Episode(const SimulatorConfig& config, uint64_t seed)
    : tokens(config, seed), drop_x(config.board_width / 2) {}

void Episode::BeginInterval() {
    active = true;
    score_before = info.score;
    info.physics_ticks = 0;
    info.decision_timeout = false;
    info.merges.clear();
    info.frame_steps.clear();
    info.contacts.clear();
    info.debug_events.clear();
}

void Episode::BeginWait(uint32_t ticks) {
    BeginInterval();
    wait_ticks = ticks;
    ++consecutive_waits;
}

std::optional<ObjectState> Episode::BeginDrop(const SimulatorConfig& config, CommandKind kind,
                                              float position, size_t object_count) {
    BeginInterval();
    live = kind == CommandKind::LiveDrop;
    timed = kind == CommandKind::TimedDrop;
    wait_ticks = 0;
    consecutive_waits = 0;
    drop_x = position;
    ++info.turn;
    if (object_count == config.max_observed_objects) {
        Fail(TerminationReason::InvalidPhysicsState, 0, "object_capacity");
        return std::nullopt;
    }
    auto drop = NewObject(tokens.current);
    active_entity = drop.id;
    drop.x = position;
    drop.y = config.drop_height;
    // Web training and interactive drops must start with the same velocity.
    drop.vy = (config.public_opening_sequence || HasPosition(kind)) ? -config.drop_speed : 0.0f;
    return drop;
}

ObjectState Episode::NewObject(uint16_t type) {
    ObjectState state;
    state.id = next_entity++;
    state.type = type;
    state.birth_tick = info.total_physics_ticks;
    return state;
}

uint64_t Episode::NextTick() {
    ++info.physics_ticks;
    return ++info.total_physics_ticks;
}

void Episode::AddMerge(const MergeEvent& event) {
    info.score += event.points;
    info.merges.push_back(event);
}

void Episode::CheckPhysics(const ObjectState& object, const SimulatorConfig& config) {
    // Read all bodies, but keep the first failure as the diagnostic for this tick.
    if (Finished()) return;
    const auto reason = CheckObject(object, config);
    if (reason != TerminationReason::None) Fail(reason, object.id, Name(reason));
}

void Episode::EndDecision(TerminationReason reason, bool timed_out) {
    active = false;
    info.decision_timeout = timed_out;
    info.termination_reason = reason;
}

void Episode::Fail(TerminationReason reason, uint64_t entity, const char* kind, bool timed_out) {
    EndDecision(reason, timed_out);
    info.debug_events.push_back({info.total_physics_ticks, entity, kind});
}

}  // namespace sim::detail
