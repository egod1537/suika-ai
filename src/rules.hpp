#pragma once

#include "sim/simulator.hpp"

#include <cmath>

namespace sim::detail {

inline TerminationReason CheckObject(const ObjectState& state, const SimulatorConfig& config) {
    if (!(std::isfinite(state.x) && std::isfinite(state.y) &&
          std::isfinite(state.vx) && std::isfinite(state.vy) &&
          std::isfinite(state.angle) && std::isfinite(state.angular_velocity))) {
        return TerminationReason::InvalidPhysicsState;
    }
    const auto margin = config.out_of_bounds_margin;
    if (state.x < -margin || state.x > config.board_width + margin ||
        state.y < -margin || state.y > config.board_height + margin) {
        return TerminationReason::ObjectOutOfBounds;
    }
    return TerminationReason::None;
}

inline int64_t MergeScore(const SimulatorConfig& config, uint16_t type) {
    if (!config.score_table.empty()) return config.score_table[type];
    const int64_t level = type + 1;
    return config.score_scale * level * level;
}

inline bool IsStable(const ObjectState& state, const SimulatorConfig& config) {
    const float limit = config.linear_velocity_threshold;
    return state.vx * state.vx + state.vy * state.vy <= limit * limit &&
           std::abs(state.angular_velocity) <= config.angular_velocity_threshold;
}

}  // namespace sim::detail
