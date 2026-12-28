#include "sim/simulator.hpp"
#include "hash.hpp"
#include "physics.hpp"
#include "rules.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace sim {
namespace {

using Json = nlohmann::json;
using detail::Fingerprint;
using detail::PhysicsWorld;

enum class CommandKind { Drop, Reseed };
struct Command {
    CommandKind kind;
    uint64_t tick, value;
};
struct Entity {
    ObjectState state;
    detail::Body body;
    uint64_t dynamic_tick{};
    float activation_vx{}, activation_vy{};
    uint64_t scale_start_tick{};
    uint64_t scale_end_tick{};
    float shape_scale{1.0f};
};

struct Game {
    std::vector<Entity> entities;
    std::vector<Command> commands;
    StepInfo info;
    uint64_t seed{}, rng{}, next_entity{1};
    uint16_t current{}, next{};
    uint32_t cooldown{}, danger{}, stable{};
    int64_t score_before{};
    float drop_x{};
    bool active{};
    Fingerprint history_hash;
};

constexpr uint32_t snapshot_version = 1;

uint16_t Draw(Game& game, const std::vector<double>& distribution) {
    // SplitMix64 and an explicit 53-bit conversion avoid library-specific distributions.
    uint64_t random = (game.rng += 0x9e3779b97f4a7c15ULL);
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

void Record(Game& game, CommandKind kind, uint64_t value) {
    const auto tick = game.info.total_physics_ticks;
    game.commands.push_back({kind, tick, value});
    game.history_hash.Integer(static_cast<uint64_t>(kind));
    game.history_hash.Integer(tick);
    game.history_hash.Integer(value);
}

auto Find(Game& game, uint64_t id) {
    return std::lower_bound(game.entities.begin(), game.entities.end(), id,
                            [](const Entity& entity, uint64_t key) { return entity.state.id < key; });
}

bool IsError(TerminationReason reason) {
    return reason == TerminationReason::InvalidPhysicsState ||
           reason == TerminationReason::ObjectOutOfBounds;
}

uint64_t ReadUnsigned(const Json& value) {
    if (!value.is_number_unsigned()) throw std::invalid_argument("invalid snapshot integer");
    return value.get<uint64_t>();
}

}  // namespace

struct Simulator::Runtime {
    std::unique_ptr<PhysicsWorld> physics;
    Game game;
    std::vector<detail::Contact> contacts;
    std::vector<std::pair<uint64_t, uint64_t>> candidates;
    uint32_t minimum_interval{}, settlement{}, max_duration{}, free_fall{}, danger_timeout{}, recovery_interval{};

    explicit Runtime(const SimulatorConfig& config)
        : minimum_interval(config.Ticks(config.minimum_drop_interval)),
          settlement(config.Ticks(config.settlement_time)),
          max_duration(config.Ticks(config.max_decision_duration)),
          free_fall(config.Ticks(config.free_fall_timeout)),
          danger_timeout(config.Ticks(config.danger_line_timeout)),
          recovery_interval(config.Ticks(config.overlap_recovery_interval)) {
        game.entities.reserve(config.max_observed_objects);
        contacts.reserve(config.max_observed_objects);
        candidates.reserve(config.max_observed_objects);
    }

    void Spawn(ObjectState state, const SimulatorConfig& config, bool dynamic = true,
               uint64_t dynamic_tick = 0, float shape_scale = 1.0f,
               uint64_t scale_start_tick = 0, uint64_t scale_end_tick = 0) {
        state.id = game.next_entity++;
        auto body = physics->Spawn(config.tokens[state.type], state, config.rotation, config.bullet_tokens,
                                   dynamic, shape_scale);
        game.entities.push_back({state, body, dynamic ? 0 : dynamic_tick, state.vx, state.vy,
                                 scale_start_tick, scale_end_tick, shape_scale});
    }

    static float BackOut(float progress) {
        const float t = progress - 1.0f;
        constexpr float c1 = 1.70158f;
        constexpr float c3 = c1 + 1.0f;
        return 1.0f + c3 * t * t * t + c1 * t * t;
    }

    void UpdateGrowingShapes(const SimulatorConfig& config, uint64_t tick) {
        for (auto& entity : game.entities) {
            if (!entity.scale_end_tick) continue;
            const uint64_t duration = std::max<uint64_t>(1, entity.scale_end_tick - entity.scale_start_tick);
            const float progress = std::clamp(
                static_cast<float>(tick - entity.scale_start_tick) / static_cast<float>(duration), 0.0f, 1.0f);
            const float scale = progress >= 1.0f ? 1.0f : BackOut(progress);
            if (scale != entity.shape_scale) {
                physics->SetRadius(entity.body, config.tokens[entity.state.type].radius * scale);
                entity.shape_scale = scale;
            }
            if (tick >= entity.scale_end_tick) entity.scale_end_tick = 0;
        }
    }

    void Destroy(uint64_t id) {
        const auto it = Find(game, id);
        physics->Destroy(it->body);
        game.entities.erase(it);
    }

    void Fail(TerminationReason reason, uint64_t entity, uint64_t tick, const char* kind) {
        game.info.termination_reason = reason;
        game.info.debug_events.push_back({tick, entity, kind});
    }

    bool ReadPhysics(const SimulatorConfig& config, uint64_t tick) {
        bool valid = true;
        for (auto& entity : game.entities) {
            physics->Read(entity.body, entity.state);
            const auto reason = detail::CheckObject(entity.state, config);
            if (reason != TerminationReason::None && valid) {
                Fail(reason, entity.state.id, tick, Name(reason));
                valid = false;
            }
        }
        return valid;
    }

    void Collect(const SimulatorConfig& config, uint64_t tick) {
        physics->Collect(contacts, config.debug_events);
        candidates.clear();
        for (const auto& contact : contacts) {
            const auto a = Find(game, contact.first);
            const auto b = Find(game, contact.second);
            const bool token_a = contact.first && a != game.entities.end() && a->state.id == contact.first;
            const bool token_b = contact.second && b != game.entities.end() && b->state.id == contact.second;
            if (token_a) a->state.has_contacted = true;
            if (token_b) b->state.has_contacted = true;
            if (config.debug_events) {
                game.info.contacts.push_back({tick, contact.first, contact.second, contact.x, contact.y});
            }
            if (!token_a || !token_b || a->state.type != b->state.type) continue;
            const bool maximum = static_cast<size_t>(a->state.type) + 1 == config.tokens.size();
            if (maximum && config.maximum_type_rule == MaximumTypeRule::Keep) continue;
            candidates.emplace_back(std::min(contact.first, contact.second),
                                    std::max(contact.first, contact.second));
        }

        std::sort(candidates.begin(), candidates.end());
    }

    bool CorrectPlacement(ObjectState& result, const SimulatorConfig& config, bool merge) const {
        const float radius = config.tokens[result.type].radius;
        const float x = std::clamp(result.x, radius, config.board_width - radius);
        const float y = std::max(result.y, radius);
        const float search = merge ? config.merge_search_radius : config.overlap_recovery_radius;
        const float limit = merge ? config.merge_overlap_limit : config.overlap_recovery_limit;
        float best_x = x;
        float best_y = y;

        if (search > 0 && limit < 1) {
            const bool can_chain = static_cast<size_t>(result.type) + 1 < config.tokens.size() ||
                                   config.maximum_type_rule == MaximumTypeRule::Remove;
            const auto overlap = [&](float cx, float cy) {
                float worst = 0;
                for (const auto& entity : game.entities) {
                    const auto& other = entity.state;
                    if (other.id == result.id || (can_chain && other.type == result.type)) continue;
                    const float separation = radius + config.tokens[other.type].radius;
                    const float dx = cx - other.x;
                    const float dy = cy - other.y;
                    const float distance_sq = dx * dx + dy * dy;
                    if (distance_sq < separation * separation) {
                        worst = std::max(worst, 1 - std::sqrt(distance_sq) / separation);
                    }
                }
                return worst;
            };
            const float original_overlap = merge ? 1 : overlap(result.x, result.y);
            if (!merge && original_overlap <= limit) return false;
            float best_overlap = overlap(x, y);
            // Test a bounded neighborhood only when growth would deeply embed a different token.
            // Same-type contacts remain available for normal chain merges on later physics ticks.
            constexpr std::array<std::array<float, 2>, 16> directions{{
                {0, 1}, {0.383f, 0.924f}, {-0.383f, 0.924f}, {0.707f, 0.707f},
                {-0.707f, 0.707f}, {0.924f, 0.383f}, {-0.924f, 0.383f}, {1, 0}, {-1, 0},
                {0.924f, -0.383f}, {-0.924f, -0.383f}, {0.707f, -0.707f},
                {-0.707f, -0.707f}, {0.383f, -0.924f}, {-0.383f, -0.924f}, {0, -1}
            }};
            constexpr int rings = 8;
            const float ceiling = std::max(y, config.board_height);
            for (int ring = 1; ring <= rings && best_overlap > limit; ++ring) {
                const float distance = (radius * search / rings) * ring;
                float nearest_legal = std::numeric_limits<float>::infinity();
                for (const auto& direction : directions) {
                    const float cx = std::clamp(x + direction[0] * distance, radius, config.board_width - radius);
                    const float cy = std::clamp(y + direction[1] * distance, radius, ceiling);
                    const float depth = overlap(cx, cy);
                    const float dx = cx - x;
                    const float dy = cy - y;
                    const float movement = dx * dx + dy * dy;
                    if (depth <= limit) {
                        if (movement >= nearest_legal) continue;
                        nearest_legal = movement;
                    } else if (depth >= best_overlap) {
                        continue;
                    }
                    best_overlap = depth;
                    best_x = cx;
                    best_y = cy;
                }
            }
            if (!merge && best_overlap >= original_overlap) return false;
        } else if (!merge) return false;
        const bool corrected = best_x != result.x || best_y != result.y;
        result.x = best_x;
        result.y = best_y;
        return corrected;
    }

    bool RecoverOverlaps(const SimulatorConfig& config, uint64_t tick) {
        if (!recovery_interval || tick % recovery_interval != 0) return false;
        bool repaired = false;
        for (auto& entity : game.entities) {
            if (!detail::IsStable(entity.state, config) || !CorrectPlacement(entity.state, config, false)) continue;
            physics->Reposition(entity.body, entity.state.x, entity.state.y);
            entity.state.sleeping = false;
            repaired = true;
            if (config.debug_events) game.info.debug_events.push_back({tick, entity.state.id, "overlap_recovered"});
        }
        return repaired;
    }

    void Merge(const SimulatorConfig& config, uint64_t tick) {
        for (const auto& [first, second] : candidates) {
            const auto a = Find(game, first);
            const auto b = Find(game, second);
            // A previous pair may already have consumed either input.
            if (a == game.entities.end() || b == game.entities.end() ||
                a->state.id != first || b->state.id != second) continue;
            const uint16_t type = a->state.type;
            MergeEvent event{tick, first, second, 0, type, -1, detail::MergeScore(config, type)};
            const bool create = static_cast<size_t>(type) + 1 < config.tokens.size();
            ObjectState result;
            if (create) {
                result.type = static_cast<uint16_t>(type + 1);
                if (config.public_opening_sequence) {
                    // Cocos creates the next level at the lower fruit's node
                    // position, then gives it a small downward velocity while
                    // the .5 s scale tween is running.  The callback only
                    // enables its dynamic body after that tween completes.
                    const auto& lower = a->state.y <= b->state.y ? a->state : b->state;
                    result.x = lower.x;
                    result.y = lower.y;
                    result.vx = 0.0f;
                    result.vy = -1.0f;
                    result.has_contacted = false;
                } else {
                    const float mass_a = physics->Mass(a->body);
                    const float mass_b = physics->Mass(b->body);
                    const auto average = [mass_a, mass_b](float x, float y) {
                        return (x * mass_a + y * mass_b) / (mass_a + mass_b);
                    };
                    result.x = average(a->state.x, b->state.x);
                    result.y = average(a->state.y, b->state.y);
                    result.vx = average(a->state.vx, b->state.vx);
                    result.vy = average(a->state.vy, b->state.vy);
                    result.has_contacted = true;
                }
                result.birth_tick = tick;
            }
            Destroy(first);
            Destroy(second);
            if (create) {
                event.position_corrected = config.public_opening_sequence
                    ? false : CorrectPlacement(result, config, true);
                event.result_id = game.next_entity;
                event.result_type = result.type;
                // The reference keeps the result dynamic while its .5 s
                // backOut node tween grows the collider with the rendered
                // scale. Mirror that radius growth in the physics world.
                const auto grow_end_tick = config.public_opening_sequence
                    ? tick + config.Ticks(0.5f) : 0;
                Spawn(result, config, true, 0,
                      config.public_opening_sequence ? 0.001f : 1.0f,
                      config.public_opening_sequence ? tick : 0, grow_end_tick);
                if (event.position_corrected && config.debug_events) {
                    game.info.debug_events.push_back({tick, event.result_id, "merge_position_corrected"});
                }
            }
            game.info.score += event.points;
            game.info.merges.push_back(event);
        }
    }

    void UpdateTimers(const SimulatorConfig& config, uint64_t tick, bool merged) {
        bool danger = false;
        bool stable = !merged;
        for (const auto& entity : game.entities) {
            const auto& object = entity.state;
            const bool eligible = object.has_contacted || tick - object.birth_tick >= free_fall;
            danger |= eligible && object.y + config.tokens[object.type].radius >= config.danger_line;
            stable &= detail::IsStable(object, config);
        }
        game.danger = danger ? game.danger + 1 : 0;
        game.stable = stable ? game.stable + 1 : 0;
        if (game.cooldown) --game.cooldown;
        if (game.danger >= danger_timeout) game.info.termination_reason = TerminationReason::DangerLine;
    }
};

struct Snapshot::Data {
    std::string config_hash, engine, build, state_hash;
    uint64_t seed{}, tick{};
    std::vector<Command> commands;
    std::unique_ptr<Game> native_game;
    std::vector<uint8_t> native_image;
};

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
    auto runtime = std::make_unique<Runtime>(config_);
    runtime->physics = std::make_unique<PhysicsWorld>(config_);
    auto& game = runtime->game;
    game.rng = game.seed = seed;
    game.history_hash.Integer(seed);
    // The public Suika board always opens with two cherries; subsequent
    // pieces are drawn from the configured spawn distribution.
    if (config_.public_opening_sequence && config_.tokens.size() >= 11) {
        game.current = 0;
        game.next = config_.public_opening_tokens.empty()
            ? 0 : config_.public_opening_tokens.front();
    } else {
        game.current = Draw(game, config_.spawn_distribution);
        game.next = Draw(game, config_.spawn_distribution);
    }
    game.drop_x = config_.board_width / 2;
    run_ = std::move(runtime);
}

void Simulator::SetPublicOpeningTokens(std::vector<uint16_t> tokens) {
    config_.public_opening_tokens = std::move(tokens);
    config_.Validate();
    config_hash_ = config_.Hash();
}

Observation Simulator::Reset(uint64_t seed) {
    ResetState(seed);
    return Observe();
}

void Simulator::ValidateAction(uint32_t action) const {
    if (action >= config_.action_bins) throw std::out_of_range("action is outside the configured bins");
    if (IsFinished()) throw std::logic_error("episode has finished; reset before stepping");
    if (DecisionActive()) throw std::logic_error("a decision is already active");
}

float Simulator::ActionPosition(uint32_t action) const {
    if (action >= config_.action_bins) throw std::out_of_range("action is outside the configured bins");
    const float minimum = config_.tokens[run_->game.current].radius + config_.drop_epsilon;
    const float fraction = static_cast<float>(action) / static_cast<float>(config_.action_bins - 1);
    return minimum + fraction * (config_.board_width - 2 * minimum);
}

void Simulator::BeginDecision(uint32_t action) {
    BeginDecisionAtPosition(action, ActionPosition(action), false, false);
}

void Simulator::BeginDecisionAtPosition(uint32_t action, float position) {
    BeginDecisionAtPosition(action, position, true, false);
}

void Simulator::BeginDesktopDecisionAtPosition(uint32_t action, float position) {
    BeginDecisionAtPosition(action, position, true, true);
}

void Simulator::BeginDecisionAtPosition(uint32_t action, float position, bool initial_impulse,
                                        bool allow_active) {
    if (allow_active) {
        if (action >= config_.action_bins) throw std::out_of_range("action is outside the configured bins");
        if (IsFinished()) throw std::logic_error("episode has finished; reset before stepping");
    } else {
        ValidateAction(action);
    }
    auto& game = run_->game;
    const float minimum = config_.tokens[game.current].radius + config_.drop_epsilon;
    if (!std::isfinite(position) || position < minimum || position > config_.board_width - minimum) {
        throw std::out_of_range("drop position is outside the configured board");
    }
    Record(game, CommandKind::Drop, action);
    game.score_before = game.info.score;
    ++game.info.turn;
    game.info.physics_ticks = 0;
    game.info.decision_timeout = false;
    game.info.merges.clear();
    game.info.contacts.clear();
    game.info.debug_events.clear();
    game.drop_x = position;
    game.stable = 0;
    if (game.entities.size() == config_.max_observed_objects) {
        run_->Fail(TerminationReason::InvalidPhysicsState, 0, game.info.total_physics_ticks, "object_capacity");
        return;
    }
    ObjectState state;
    state.type = game.current;
    state.x = game.drop_x;
    state.y = config_.drop_height;
    // The public game releases a fruit with a downward impulse.  Its Cocos
    // rigid body starts at -800 px/s; the desktop board maps 100 Cocos pixels
    // to one simulator unit, so the equivalent velocity is -8 units/s.
    state.vy = initial_impulse ? -8.0f : 0.0f;
    state.birth_tick = game.info.total_physics_ticks;
    run_->Spawn(state, config_);
    if (config_.public_opening_sequence && config_.tokens.size() >= 11 &&
        !config_.public_opening_tokens.empty() &&
        game.info.turn < config_.public_opening_tokens.size()) {
        // The observed target line is one slot ahead of the just-spawned
        // fruit. Keep the internal drop order aligned to that future slot.
        game.current = game.next;
        game.next = config_.public_opening_tokens[game.info.turn];
    } else {
        game.current = game.next;
        if (config_.public_opening_sequence && config_.tokens.size() >= 11) {
            // Keep a useful default for the normal local game when no target
            // trace has been injected yet.
            switch (game.info.turn) {
                case 1: game.next = 0; break;
                case 2: game.next = 1; break;
                case 3: game.next = 2; break;
                case 4: game.next = 2; break;
                case 5: game.next = 6; break;
                case 6: game.next = 0; break;
                case 7: game.next = 2; break;
                case 8: game.next = 1; break;
                case 9: game.next = 3; break;
                case 10: game.next = 0; break;
                default: game.next = Draw(game, config_.spawn_distribution); break;
            }
        }
        else {
            game.next = Draw(game, config_.spawn_distribution);
        }
    }
    game.cooldown = run_->minimum_interval;
    game.active = true;
}

bool Simulator::AdvanceTick() {
    auto& game = run_->game;
    if (!game.active) throw std::logic_error("begin a decision before advancing physics");
    const auto tick = game.info.total_physics_ticks + 1;
    run_->UpdateGrowingShapes(config_, tick);
    for (auto& entity : game.entities) {
        if (entity.dynamic_tick && tick >= entity.dynamic_tick) {
            run_->physics->Activate(entity.body, entity.activation_vx, entity.activation_vy);
            entity.dynamic_tick = 0;
        }
    }
    run_->physics->Step(config_.TimeStep(), config_.physics_substeps);
    if (run_->ReadPhysics(config_, tick)) {
        run_->Collect(config_, tick);
        const size_t previous_merges = game.info.merges.size();
        run_->Merge(config_, tick);
        const bool repaired = game.info.physics_ticks + 1 < run_->max_duration &&
                              run_->RecoverOverlaps(config_, tick);
        const bool changed = repaired || game.info.merges.size() != previous_merges;
        // World mutations can wake bodies whose state was read before merge resolution.
        if (!changed || run_->ReadPhysics(config_, tick)) run_->UpdateTimers(config_, tick, changed);
    }
    ++game.info.physics_ticks;

    const bool settled = game.cooldown == 0 && game.stable >= run_->settlement;
    const bool deadline = game.info.physics_ticks >= run_->max_duration;
    const bool continuous_web = config_.public_opening_sequence;
    if (IsFinished() || deadline || (!continuous_web && settled)) {
        game.info.decision_timeout = deadline && !settled && !IsFinished();
        game.active = false;
        if (!IsFinished() && game.info.turn >= config_.max_episode_turns) {
            game.info.termination_reason = TerminationReason::MaxTurns;
        }
    }
    game.info.total_physics_ticks = tick;
    return game.active;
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
    const auto& game = run_->game;
    return {Observe(), game.info.score - game.score_before, IsTerminated(), IsTruncated(), game.info};
}

const StepInfo& Simulator::Info() const { return run_->game.info; }

bool Simulator::IsTerminated() const { return Info().termination_reason == TerminationReason::DangerLine; }

bool Simulator::IsTruncated() const {
    const auto reason = Info().termination_reason;
    return reason == TerminationReason::MaxTurns || IsError(reason);
}

bool Simulator::IsFinished() const { return Info().termination_reason != TerminationReason::None; }

bool Simulator::DecisionActive() const { return run_->game.active; }

std::vector<uint8_t> Simulator::GetLegalActions() const {
    return std::vector<uint8_t>(config_.action_bins, !IsFinished() && !DecisionActive());
}

ObservationSchema Simulator::GetSchema() const {
    return {config_.max_observed_objects, config_.tokens.size() + 4,
            2 * config_.spawn_distribution.size() + 3, config_.action_bins,
            config_.tokens.size(), config_.spawn_distribution.size()};
}

Observation Simulator::Observe() const {
    const auto schema = GetSchema();
    const auto& game = run_->game;
    Observation observation;
    observation.objects.resize(schema.max_objects * schema.object_features);
    observation.object_mask.resize(schema.max_objects);
    for (size_t i = 0; i < game.entities.size(); ++i) {
        const auto& state = game.entities[i].state;
        auto* row = observation.objects.data() + i * schema.object_features;
        row[0] = state.x / config_.board_width;
        row[1] = state.y / config_.board_height;
        row[2] = state.vx / config_.velocity_reference;
        row[3] = state.vy / config_.velocity_reference;
        row[4 + state.type] = 1;
        observation.object_mask[i] = 1;
    }
    observation.action_mask = GetLegalActions();
    observation.global.resize(schema.global_features);
    observation.global[game.current] = 1;
    observation.global[schema.spawnable_types + game.next] = 1;
    observation.global[schema.global_features - 3] = game.drop_x / config_.board_width;
    observation.global[schema.global_features - 2] = observation.action_mask[0];
    observation.global.back() = static_cast<float>(game.cooldown) / config_.physics_hz;
    observation.danger_timer = static_cast<float>(game.danger) / run_->danger_timeout;
    return observation;
}

InternalState Simulator::InspectState() const {
    const auto& game = run_->game;
    InternalState state;
    state.objects.reserve(game.entities.size());
    for (const auto& entity : game.entities) state.objects.push_back(entity.state);
    state.tick = game.info.total_physics_ticks;
    state.turn = game.info.turn;
    state.score = game.info.score;
    state.seed = game.seed;
    state.rng_state = game.rng;
    state.next_entity = game.next_entity;
    state.current_token = game.current;
    state.next_token = game.next;
    state.cooldown = game.cooldown;
    state.danger_ticks = game.danger;
    state.stable_ticks = game.stable;
    state.drop_x = game.drop_x;
    state.decision_active = game.active;
    state.termination_reason = game.info.termination_reason;
    return state;
}

RenderState Simulator::GetRenderState() const {
    const auto& game = run_->game;
    RenderState state;
    state.objects.reserve(game.entities.size());
    for (const auto& entity : game.entities) {
        const auto& object = entity.state;
        state.objects.push_back({object.id, object.type, object.x, object.y, object.vx, object.vy, object.angle});
    }
    state.contacts = game.info.contacts;
    state.board_width = config_.board_width;
    state.board_height = config_.board_height;
    state.drop_height = config_.drop_height;
    state.danger_line = config_.danger_line;
    state.drop_x = game.drop_x;
    for (const auto& token : config_.tokens) state.radii.push_back(token.radius);
    state.current_token = game.current;
    state.next_token = game.next;
    state.score = game.info.score;
    state.turn = game.info.turn;
    const bool settled = game.cooldown == 0 && game.stable >= run_->settlement;
    state.can_drop = !IsFinished() && (!DecisionActive() ||
        (config_.public_opening_sequence && settled));
    state.termination_reason = game.info.termination_reason;
    return state;
}

void Simulator::ReseedFuture(uint64_t seed) {
    if (DecisionActive()) throw std::logic_error("reseed between decisions");
    auto& game = run_->game;
    Record(game, CommandKind::Reseed, seed);
    game.rng = seed;
}

BuildInfo Simulator::GetBuildInfo() {
    return {MERGE_SIM_ENGINE, MERGE_SIM_VERSION, MERGE_SIM_BUILD, MERGE_SIM_COMPILER};
}

std::string Simulator::StateHash() const {
    const auto& game = run_->game;
    Fingerprint hash;
    hash.Text(config_hash_);
    // Given this build and the recorded input/tick schedule, Box2D's hidden state is derived.
    hash.Integer(game.history_hash.Value());
    hash.Integer(game.rng);
    hash.Integer(game.info.total_physics_ticks);
    hash.Integer(game.info.turn);
    hash.Integer(game.info.physics_ticks);
    hash.Integer(game.info.score);
    hash.Integer(game.score_before);
    hash.Integer(game.current);
    hash.Integer(game.next);
    hash.Float(game.drop_x);
    hash.Integer(game.next_entity);
    hash.Integer(game.cooldown);
    hash.Integer(game.danger);
    hash.Integer(game.stable);
    hash.Integer(game.active);
    hash.Integer(game.info.decision_timeout);
    hash.Integer(static_cast<uint64_t>(game.info.termination_reason));
    hash.Integer(game.entities.size());
    for (const auto& entity : game.entities) {
        const auto& state = entity.state;
        hash.Integer(state.id);
        hash.Integer(state.type);
        hash.Float(state.x);
        hash.Float(state.y);
        hash.Float(state.vx);
        hash.Float(state.vy);
        hash.Float(state.angle);
        hash.Float(state.angular_velocity);
        hash.Integer(state.sleeping);
        hash.Integer(state.has_contacted);
        hash.Integer(state.birth_tick);
        hash.Integer(entity.dynamic_tick);
        hash.Float(entity.activation_vx);
        hash.Float(entity.activation_vy);
        hash.Integer(entity.scale_start_tick);
        hash.Integer(entity.scale_end_tick);
        hash.Float(entity.shape_scale);
    }
    return hash.Hex();
}

Snapshot::Snapshot(std::shared_ptr<const Data> data) : data_(std::move(data)) {}

SnapshotMode Snapshot::Mode() const {
    return data_->native_game ? SnapshotMode::Fast : SnapshotMode::Exact;
}

std::string Snapshot::Serialize() const {
    Json commands = Json::array();
    const auto& history = data_->native_game ? data_->native_game->commands : data_->commands;
    for (const auto& command : history) {
        commands.push_back({static_cast<uint64_t>(command.kind), command.tick, command.value});
    }
    return Json{{"snapshot_version", snapshot_version}, {"engine", data_->engine}, {"build", data_->build},
                {"config_hash", data_->config_hash}, {"state_hash", data_->state_hash},
                {"seed", data_->seed}, {"tick", data_->tick}, {"commands", std::move(commands)}}.dump();
}

Snapshot Snapshot::Deserialize(std::string_view bytes) {
    try {
        const auto data = std::make_shared<Data>();
        const auto json = Json::parse(bytes);
        if (ReadUnsigned(json.at("snapshot_version")) != snapshot_version) {
            throw std::invalid_argument("incompatible snapshot format version");
        }
        data->config_hash = json.at("config_hash").get<std::string>();
        data->engine = json.at("engine").get<std::string>();
        data->build = json.at("build").get<std::string>();
        data->state_hash = json.at("state_hash").get<std::string>();
        data->seed = ReadUnsigned(json.at("seed"));
        data->tick = ReadUnsigned(json.at("tick"));
        const auto& commands = json.at("commands");
        if (!commands.is_array()) throw std::invalid_argument("invalid snapshot commands");
        uint64_t previous_tick = 0;
        for (const auto& row : commands) {
            if (!row.is_array() || row.size() != 3) throw std::invalid_argument("invalid snapshot command");
            const auto kind = ReadUnsigned(row[0]);
            const auto tick = ReadUnsigned(row[1]);
            const auto value = ReadUnsigned(row[2]);
            if (kind > static_cast<uint64_t>(CommandKind::Reseed) || tick > data->tick ||
                tick < previous_tick || (kind == 0 && value > UINT32_MAX)) {
                throw std::invalid_argument("invalid snapshot command range");
            }
            data->commands.push_back({static_cast<CommandKind>(kind), tick, value});
            previous_tick = tick;
        }
        return Snapshot(data);
    } catch (const Json::exception& e) {
        throw std::invalid_argument(std::string("invalid snapshot: ") + e.what());
    }
}

Snapshot Simulator::CreateSnapshot(SnapshotMode mode) const {
    auto data = std::make_shared<Snapshot::Data>();
    const auto build = GetBuildInfo();
    data->config_hash = config_hash_;
    data->engine = build.engine;
    data->build = build.build;
    data->seed = run_->game.seed;
    data->tick = Info().total_physics_ticks;
    data->state_hash = StateHash();
    if (mode == SnapshotMode::Fast) {
        data->native_game = std::make_unique<Game>(run_->game);
        data->native_image = run_->physics->Capture();
    } else {
        data->commands = run_->game.commands;
    }
    return Snapshot(std::move(data));
}

void Simulator::RestoreSnapshot(const Snapshot& snapshot) {
    const auto& data = *snapshot.data_;
    const auto build = GetBuildInfo();
    if (data.config_hash != config_hash_ || data.engine != build.engine || data.build != build.build) {
        throw std::invalid_argument("incompatible snapshot configuration, engine, or build");
    }

    Simulator restored(config_, false);
    if (data.native_game) {
        restored.run_ = std::make_unique<Runtime>(config_);
        restored.run_->physics = std::make_unique<PhysicsWorld>(data.native_image);
        restored.run_->game = *data.native_game;
        for (auto& entity : restored.run_->game.entities) {
            restored.run_->physics->Rebind(entity.body, entity.state.id);
            restored.run_->physics->Read(entity.body, entity.state);
        }
    } else {
        restored.ResetState(data.seed);
        const auto advance_to = [&restored](uint64_t tick) {
            while (restored.Info().total_physics_ticks < tick) {
                if (!restored.DecisionActive()) throw std::invalid_argument("snapshot tick outside a decision");
                restored.AdvanceTick();
            }
        };
        for (const auto& command : data.commands) {
            advance_to(command.tick);
            if (command.kind == CommandKind::Drop) restored.BeginDecision(static_cast<uint32_t>(command.value));
            else restored.ReseedFuture(command.value);
        }
        advance_to(data.tick);
    }
    if (restored.StateHash() != data.state_hash) throw std::runtime_error("snapshot state hash mismatch");
    run_.swap(restored.run_);
}

std::unique_ptr<Simulator> Simulator::Clone(SnapshotMode mode) const {
    auto branch = std::unique_ptr<Simulator>(new Simulator(config_, false));
    branch->RestoreSnapshot(CreateSnapshot(mode));
    return branch;
}

}  // namespace sim
