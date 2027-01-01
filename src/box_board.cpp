#include "box_board.hpp"
#include "rules.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace sim::detail {
namespace {

float BackOut(float progress) {
    const float t = progress - 1.0f;
    constexpr float c1 = 1.70158f;
    constexpr float c3 = c1 + 1.0f;
    return 1.0f + c3 * t * t * t + c1 * t * t;
}

}  // namespace

BoxBoard::BoxBoard(const SimulatorConfig& config, Episode& episode, std::unique_ptr<PhysicsWorld> world)
    : game(episode), physics(std::move(world)),
      minimum_interval(config.Ticks(config.minimum_drop_interval)),
      settlement(config.Ticks(config.settlement_time)),
      max_duration(config.Ticks(config.max_decision_duration)),
      free_fall(config.Ticks(config.free_fall_timeout)),
      danger_timeout(config.Ticks(config.danger_line_timeout)),
      recovery_interval(config.Ticks(config.overlap_recovery_interval)),
      merge_delay(config.Ticks(config.merge_delay)) {
    data.entities.reserve(config.max_observed_objects);
    contacts.reserve(config.max_observed_objects);
    candidates.reserve(config.max_observed_objects);
}

void BoxBoard::Restore(const BoxState& saved) {
    data = saved;
    for (auto& entity : data.entities) {
        physics->Rebind(entity.body, entity.state.id);
        physics->Read(entity.body, entity.state);
    }
}

void BoxBoard::Drop(const SimulatorConfig& config, ObjectState state) {
    const auto delay = config.Ticks(config.drop_release_delay);
    Spawn(state, config, true, delay ? state.birth_tick + delay + 1 : 0);
    game.tokens.Advance(config, game.info.turn);
    data.timers.stable = 0;
    data.timers.cooldown = minimum_interval;
}

void BoxBoard::AdvanceTick(const SimulatorConfig& config) {
    const auto tick = game.NextTick();
    UpdateGrowingShapes(config, tick);
    ActivateBodies(config, tick);
    physics->Step(config.TimeStep(), config.physics_substeps);
    if (ReadPhysics(config)) {
        Collect(config, tick);
        ReservePairs(tick);
        const bool merged = ResolvePairs(config, tick);
        const bool repaired = game.info.physics_ticks < max_duration && RecoverOverlaps(config, tick);
        // Removing or repositioning bodies may wake others in the pile.
        const bool changed = merged || repaired;
        if (!changed || ReadPhysics(config)) UpdateTimers(config, tick, changed);
    }
    FinishTick(config);
}

std::vector<BoxEntity>::iterator BoxBoard::Find(uint64_t id) {
    return std::lower_bound(data.entities.begin(), data.entities.end(), id,
                            [](const BoxEntity& entity, uint64_t key) { return entity.state.id < key; });
}

void BoxBoard::Spawn(ObjectState state, const SimulatorConfig& config, bool dynamic,
                     uint64_t dynamic_tick, float shape_scale, uint64_t scale_start_tick,
                     uint64_t scale_end_tick) {
    // Drops waiting for release have no contacts. Growing merge results,
    // in contrast, must already support other fruit as static bodies.
    const bool pending = dynamic && dynamic_tick != 0;
    const float launch_vy = state.vy;
    if (pending) state.vy = 0;
    auto body = physics->Spawn(config.tokens[state.type], state, config.rotation, config.bullet_tokens,
                               dynamic, shape_scale, !pending, config.linear_damping,
                               config.angular_damping);
    data.entities.push_back({state, body, dynamic_tick, state.vx, launch_vy,
                             scale_start_tick, scale_end_tick, shape_scale, state.y, pending});
}

void BoxBoard::Destroy(uint64_t id) {
    const auto it = Find(id);
    physics->Destroy(it->body);
    data.entities.erase(it);
}

void BoxBoard::UpdateGrowingShapes(const SimulatorConfig& config, uint64_t tick) {
    for (auto& entity : data.entities) {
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

void BoxBoard::ActivateBodies(const SimulatorConfig& config, uint64_t tick) {
    for (auto& entity : data.entities) {
        if (entity.dynamic_tick && tick >= entity.dynamic_tick) {
            if (entity.pending_drop) {
                if (!PrepareRelease(entity, config, tick)) continue;
                entity.state.birth_tick = tick - 1;
                entity.pending_drop = false;
            }
            physics->Activate(entity.body, entity.activation_vx, entity.activation_vy);
            entity.dynamic_tick = 0;
        }
        entity.pre_step_y = entity.state.y;
    }
}

bool BoxBoard::PrepareRelease(BoxEntity& drop, const SimulatorConfig& config, uint64_t tick) {
    // A pile can move into the release point during the input delay.
    // Keep the chosen x and rest the fruit on the first clear surface.
    auto& state = drop.state;
    const float radius = config.tokens[state.type].radius;
    float y = state.y;
    for (size_t pass = 0; pass < data.entities.size(); ++pass) {
        const float before = y;
        for (const auto& other : data.entities) {
            if (other.pending_drop) continue;
            const float separation = radius + config.tokens[other.state.type].radius;
            const float dx = state.x - other.state.x;
            const float dy = y - other.state.y;
            if (dx * dx + dy * dy >= separation * separation) continue;
            y = std::max(y, other.state.y + std::sqrt(separation * separation - dx * dx));
        }
        if (y == before) break;
    }
    if (y > state.y) {
        // A tall column can extend beyond the side walls. Leave the drop
        // disabled until there is room, while the pile and danger clock
        // keep running. Never clamp the new body inside another fruit.
        if (y + radius > config.board_height + config.out_of_bounds_margin) return false;
        state.y = y;
        drop.activation_vy = 0;
        physics->Reposition(drop.body, state.x, y);
        if (config.debug_events) game.info.debug_events.push_back({tick, state.id, "drop_position_corrected"});
    }
    return true;
}

void BoxBoard::CancelPendingDrops() {
    // Disabled bodies have never entered the solver. If the game ends
    // before release, they must not appear inside the terminal pile.
    auto& entities = data.entities;
    entities.erase(std::remove_if(entities.begin(), entities.end(), [&](const BoxEntity& entity) {
        if (!entity.pending_drop) return false;
        physics->Destroy(entity.body);
        ++game.info.cancelled_drops;
        return true;
    }), entities.end());
}

bool BoxBoard::ReadPhysics(const SimulatorConfig& config) {
    for (auto& entity : data.entities) {
        physics->Read(entity.body, entity.state);
        game.CheckPhysics(entity.state, config);
    }
    return !game.Finished();
}

void BoxBoard::Collect(const SimulatorConfig& config, uint64_t tick) {
    physics->Collect(contacts, config.debug_events);
    candidates.clear();
    for (const auto& contact : contacts) {
        const auto a = Find(contact.first);
        const auto b = Find(contact.second);
        const bool token_a = contact.first && a != data.entities.end() && a->state.id == contact.first;
        const bool token_b = contact.second && b != data.entities.end() && b->state.id == contact.second;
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

void BoxBoard::ReservePairs(uint64_t tick) {
    auto& pending = data.pending_merges;
    // Reserve each fruit at the first eligible contact. Keep both bodies
    // in the solver until the impact has propagated through the pile.
    for (const auto& candidate : candidates) {
        const auto first = candidate.first, second = candidate.second;
        const auto overlaps = [&](const PendingMerge& pair) {
            return pair.first == first || pair.second == first ||
                   pair.first == second || pair.second == second;
        };
        if (std::any_of(pending.begin(), pending.end(), overlaps)) continue;
        const auto a = Find(first);
        const auto b = Find(second);
        const auto lower = a->pre_step_y <= b->pre_step_y ? first : second;
        pending.push_back({first, second, lower, tick + merge_delay});
    }
}

bool BoxBoard::ResolvePairs(const SimulatorConfig& config, uint64_t tick) {
    auto& pending = data.pending_merges;
    // The delay is constant within an episode. Pairs are ordered by
    // resolution tick and then by the contact IDs sorted in Collect().
    size_t completed = 0;
    for (const auto& pair : pending) {
        if (pair.resolve_tick > tick) break;
        Merge(pair, config, tick);
        ++completed;
    }
    if (completed) pending.erase(pending.begin(), pending.begin() + completed);
    return completed != 0;
}

void BoxBoard::Merge(const PendingMerge& pair, const SimulatorConfig& config, uint64_t tick) {
    const auto first = pair.first, second = pair.second;
    const auto a = Find(first);
    const auto b = Find(second);
    const uint16_t type = a->state.type;
    MergeEvent event{tick, first, second, 0, type, -1, MergeScore(config, type)};
    const bool create = static_cast<size_t>(type) + 1 < config.tokens.size();
    ObjectState result;
    if (create) {
        result = game.NewObject(static_cast<uint16_t>(type + 1));
        if (config.public_opening_sequence) {
            // A glancing hit can carry the falling fruit below the
            // resting one within a single step. Pick the lower body
            // before impact, then use its resolved contact position.
            const auto& lower = pair.lower == first ? a->state : b->state;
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
    }
    Destroy(first);
    Destroy(second);
    if (create) {
        // Apply the larger radius before the collider enters the world,
        // including the interval when a web merge is held static.
        bool crowded = false;
        event.position_corrected = CorrectPlacement(result, config, true, &crowded);
        event.result_id = result.id;
        event.result_type = result.type;
        // A fixed collider inside a compressed pile can eject its
        // neighbors. Let the solver move both sides in that case.
        if (config.public_opening_sequence && !crowded) {
            Spawn(result, config, false, tick + config.Ticks(0.5f), 1.0f);
        } else {
            Spawn(result, config);
        }
        if (event.position_corrected && config.debug_events) {
            game.info.debug_events.push_back({tick, event.result_id, "merge_position_corrected"});
        }
    }
    game.AddMerge(event);
}

bool BoxBoard::CorrectPlacement(ObjectState& result, const SimulatorConfig& config, bool merge,
                                bool* crowded) const {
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
            for (const auto& entity : data.entities) {
                if (entity.pending_drop) continue;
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
        if (crowded) *crowded = best_overlap > limit;
    } else if (!merge) return false;
    const bool corrected = best_x != result.x || best_y != result.y;
    result.x = best_x;
    result.y = best_y;
    return corrected;
}

bool BoxBoard::RecoverOverlaps(const SimulatorConfig& config, uint64_t tick) {
    if (!recovery_interval || tick % recovery_interval != 0) return false;
    bool repaired = false;
    for (auto& entity : data.entities) {
        // A growing result is a fixed collider until its activation tick.
        if (entity.dynamic_tick) continue;
        if (!IsStable(entity.state, config) || !CorrectPlacement(entity.state, config, false)) continue;
        physics->Reposition(entity.body, entity.state.x, entity.state.y);
        entity.state.sleeping = false;
        repaired = true;
        if (config.debug_events) game.info.debug_events.push_back({tick, entity.state.id, "overlap_recovered"});
    }
    return repaired;
}

void BoxBoard::UpdateTimers(const SimulatorConfig& config, uint64_t tick, bool changed) {
    bool danger = false;
    bool stable = !changed && data.pending_merges.empty();
    bool release_blocked = false;
    for (const auto& entity : data.entities) {
        if (entity.pending_drop) {
            release_blocked |= tick >= entity.dynamic_tick;
            stable = false;
            continue;
        }
        const auto& object = entity.state;
        const bool eligible = object.has_contacted || tick - object.birth_tick >= free_fall;
        danger |= eligible && object.y + config.tokens[object.type].radius >= config.danger_line;
        stable &= IsStable(object, config);
    }
    data.timers.danger = danger ? data.timers.danger + 1 : 0;
    data.timers.stable = stable ? data.timers.stable + 1 : 0;
    if (data.timers.cooldown) --data.timers.cooldown;
    if (release_blocked && !data.timers.cooldown) data.timers.cooldown = 1;
    if (data.timers.danger >= danger_timeout) game.EndDecision(TerminationReason::DangerLine);
}

void BoxBoard::FinishTick(const SimulatorConfig& config) {
    const bool settled = DropReady() && data.timers.stable >= settlement;
    const bool deadline = !game.wait_ticks && game.info.physics_ticks >= max_duration;
    // Return control to a web policy at the first legal drop tick. Live play
    // keeps simulating while the player waits, without forcing a new drop.
    const bool last_turn = game.info.turn >= config.max_episode_turns;
    const bool regular = config.public_opening_sequence
        ? DropReady() && (!game.live || last_turn)
        : settled;
    const bool complete = game.wait_ticks ? game.info.physics_ticks >= game.wait_ticks
                         : game.timed ? DropReady() : regular;
    if (!game.Finished() && (deadline || complete)) {
        const auto reason = last_turn ? TerminationReason::MaxTurns : TerminationReason::None;
        game.EndDecision(reason, deadline && !complete && !settled);
    }
    if (game.Finished() && !IsError(game.info.termination_reason)) CancelPendingDrops();
}

}  // namespace sim::detail
