#include "classic_board.hpp"
#include "rules.hpp"

#include <algorithm>
#include <utility>

namespace sim::classic {
namespace {

auto Find(std::vector<ObjectState>& objects, uint64_t id) {
    return std::lower_bound(objects.begin(), objects.end(), id,
                            [](const ObjectState& object, uint64_t key) { return object.id < key; });
}

}  // namespace

Board::Board(const SimulatorConfig& config, detail::Episode& episode, std::unique_ptr<World> scene)
    : game(episode), world(std::move(scene)), max_duration(config.Ticks(config.max_decision_duration)) {
    objects.reserve(config.max_observed_objects);
    candidates.reserve(config.max_observed_objects);
}

void Board::Drop(const SimulatorConfig& config, ObjectState state) {
    Spawn(config, state, true);
    released = false;
}

void Board::AdvanceFrame(const SimulatorConfig& config, uint32_t ticks) {
    uint64_t game_over = 0;
    candidates.clear();
    for (uint32_t i = 0; i < ticks && !game.Finished(); ++i) {
        Step(config, game.NextTick(), game_over);
    }
    // The parents keep moving until the last fixed step of the frame.
    if (!game.Finished()) Resolve(config, game_over);
    FinishFrame(config);
}

void Board::Spawn(const SimulatorConfig& config, ObjectState state, bool player_drop) {
    state.angle = initial_angle;
    world->Spawn(state, config.tokens[state.type], player_drop);
    objects.push_back(state);
}

ObjectState* Board::Lookup(uint64_t id) {
    const auto it = Find(objects, id);
    return it != objects.end() && it->id == id ? &*it : nullptr;
}

void Board::Destroy(uint64_t id) {
    world->Destroy(id);
    objects.erase(Find(objects, id));
}

void Board::ReleasePlayer(const SimulatorConfig& config, uint64_t id) {
    if (id != game.active_entity || released) return;
    // Reserve before removing either parent. The order of actors matters
    // to subsequent solver steps, even when a merge is the first contact.
    world->ReserveDrop();
    released = true;
    game.tokens.Advance(config, game.info.turn);
}

void Board::Step(const SimulatorConfig& config, uint64_t tick, uint64_t& game_over) {
    world->Step(config.TimeStep());
    for (auto& object : objects) {
        world->Read(object);
        game.CheckPhysics(object, config);
    }
    if (game.Finished()) return;
    // OnTriggerStay only has a listener after the first valid landing.
    for (auto id : world->trigger_stays) {
        const auto* body = Lookup(id);
        if (body && body->has_contacted) game_over = id;
    }
    for (const auto& contact : world->contacts) {
        auto* a = Lookup(contact.first);
        auto* b = Lookup(contact.second);
        if (!a || (contact.second && !b)) continue;
        if (config.debug_events && contact.enter) {
            game.info.contacts.push_back({tick, a->id, contact.second, contact.x, contact.y});
        }
        // The other fruit must itself have landed. Stay callbacks allow a
        // falling pair to gain support once the lower fruit touches down.
        if (!a->has_contacted && (!b || b->has_contacted)) {
            a->has_contacted = true;
            ReleasePlayer(config, a->id);
        }
        if (!b) continue;
        if (!b->has_contacted && a->has_contacted) {
            b->has_contacted = true;
            ReleasePlayer(config, b->id);
        }
        if (contact.enter && a->type == b->type) candidates.push_back({a->id, b->id, a->type});
    }
}

void Board::Resolve(const SimulatorConfig& config, uint64_t game_over) {
    const auto tick = game.info.total_physics_ticks;
    // Fruit.Eliminate masks the old sprites over 1/15 second after the
    // collision bodies have been removed. Never include them in Observe.
    eliminating.erase(std::remove_if(eliminating.begin(), eliminating.end(), [&](const auto& m) {
        return (tick - m.tick) * 15 >= config.physics_hz;
    }), eliminating.end());

    // LocalFruitsDirector resolves by source level, keeping callback order
    // for ties. Earlier pairs can invalidate either side of a later pair.
    std::stable_sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        return a.type < b.type;
    });
    for (const auto& [source, target, type] : candidates) {
        const auto* a = Lookup(source);
        const auto* b = Lookup(target);
        if (!a || !b || a->type != b->type) continue;
        const bool create = static_cast<size_t>(type) + 1 < config.tokens.size();
        if (!create && config.maximum_type_rule == MaximumTypeRule::Keep) continue;
        if (target == game_over) game_over = 0;
        MergeEvent event{tick, source, target, 0, type, -1, detail::MergeScore(config, type)};
        event.x = (a->x + b->x) * .5f;
        event.y = (a->y + b->y) * .5f;
        // A same-level collision can consume the dropping fruit before
        // either fruit has support. Advance the queue exactly once.
        ReleasePlayer(config, source);
        ReleasePlayer(config, target);
        ObjectState result;
        if (create) {
            result = game.NewObject(static_cast<uint16_t>(type + 1));
            result.x = event.x;
            result.y = event.y;
            event.result_id = result.id;
            event.result_type = result.type;
        }
        eliminating.push_back({tick, event.result_id, detail::RenderBody(*a), detail::RenderBody(*b)});
        Destroy(source);
        Destroy(target);
        if (create) Spawn(config, result, false);
        game.AddMerge(event);
    }
    if (game_over) {
        timers.danger = 1;
        game.EndDecision(TerminationReason::DangerLine);
        if (config.debug_events) game.info.debug_events.push_back({tick, game_over, "trigger_stay"});
    }
}

void Board::FinishFrame(const SimulatorConfig& config) {
    if (game.Finished()) return;
    if (!released) {
        if (game.info.physics_ticks >= max_duration) {
            game.Fail(TerminationReason::InvalidPhysicsState, game.active_entity, "no_landing", true);
        }
        return;
    }
    // Policy steps end on landing. Live play continues while aiming.
    if (game.info.turn >= config.max_episode_turns) game.EndDecision(TerminationReason::MaxTurns);
    else if (!game.live) game.EndDecision(TerminationReason::None);
}

}  // namespace sim::classic
