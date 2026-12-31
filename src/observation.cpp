#include "rules.hpp"
#include "runtime.hpp"

namespace sim {

std::vector<uint8_t> Simulator::GetLegalActions() const {
    return std::vector<uint8_t>(config_.action_bins, CanDrop());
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
    for (size_t i = 0; i < run_->ObjectCount(); ++i) {
        const auto& state = run_->ObjectAt(i);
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
    // A scripted opening can include types outside the random spawn distribution.
    if ((!config_.IsClassic() || CanDrop()) && game.tokens.current < schema.spawnable_types) observation.global[game.tokens.current] = 1;
    if (game.tokens.next < schema.spawnable_types) observation.global[schema.spawnable_types + game.tokens.next] = 1;
    observation.global[schema.global_features - 3] = game.drop_x / config_.board_width;
    observation.global[schema.global_features - 2] = observation.action_mask[0];
    observation.global.back() = static_cast<float>(run_->Timers().cooldown) / config_.physics_hz;
    observation.danger_timer = static_cast<float>(run_->Timers().danger) / config_.Ticks(config_.danger_line_timeout);
    return observation;
}

InternalState Simulator::InspectState() const {
    const auto& game = run_->game;
    InternalState state;
    state.objects.reserve(run_->ObjectCount());
    for (size_t i = 0; i < run_->ObjectCount(); ++i) state.objects.push_back(run_->ObjectAt(i));
    state.tick = game.info.total_physics_ticks;
    state.turn = game.info.turn;
    state.score = game.info.score;
    state.seed = run_->journal.seed;
    state.rng_state = game.tokens.rng;
    state.next_entity = game.next_entity;
    state.current_token = game.tokens.current;
    state.next_token = game.tokens.next;
    state.cooldown = run_->Timers().cooldown;
    state.danger_ticks = run_->Timers().danger;
    state.stable_ticks = run_->Timers().stable;
    state.drop_x = game.drop_x;
    state.decision_active = game.active;
    state.termination_reason = game.info.termination_reason;
    return state;
}

RenderState Simulator::GetRenderState() const {
    const auto& game = run_->game;
    RenderState state;
    state.objects.reserve(run_->ObjectCount());
    for (size_t i = 0; i < run_->ObjectCount(); ++i) state.objects.push_back(detail::RenderBody(run_->ObjectAt(i)));
    if (auto* scene = std::get_if<classic::Board>(&run_->board)) state.eliminating = scene->Eliminating();
    state.contacts = game.info.contacts;
    state.board_width = config_.board_width;
    state.board_height = config_.board_height;
    state.drop_height = config_.drop_height;
    state.danger_line = config_.danger_line;
    state.drop_x = game.drop_x;
    for (const auto& token : config_.tokens) state.radii.push_back(token.radius);
    state.current_token = game.tokens.current;
    state.next_token = game.tokens.next;
    state.score = game.info.score;
    state.turn = game.info.turn;
    state.can_drop = CanDrop();
    state.has_current = !config_.IsClassic() || state.can_drop;
    state.termination_reason = game.info.termination_reason;
    return state;
}

}  // namespace sim
