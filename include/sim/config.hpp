#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace sim {

struct TokenConfig {
    float radius, density, friction, restitution;
};

enum class MaximumTypeRule { Remove, Keep };

struct SimulatorConfig {
    float board_width{}, board_height{}, drop_height{}, danger_line{};
    std::array<float, 2> gravity{};
    uint32_t physics_hz{}, physics_substeps{};
    float contact_hertz{}, contact_damping_ratio{}, contact_push_speed{}, contact_recycle_distance{};
    float friction{}, restitution{};
    bool rotation{}, sleeping{}, bullet_tokens{}, debug_events{}, public_opening_sequence{};
    std::vector<TokenConfig> tokens;
    std::vector<uint16_t> public_opening_tokens;
    std::vector<double> spawn_distribution;
    uint32_t action_bins{}, max_episode_turns{}, max_observed_objects{};
    double minimum_drop_interval{}, settlement_time{}, max_decision_duration{};
    double danger_line_timeout{}, free_fall_timeout{};
    float drop_epsilon{}, linear_velocity_threshold{}, angular_velocity_threshold{};
    float out_of_bounds_margin{}, velocity_reference{};
    MaximumTypeRule maximum_type_rule{};
    float merge_overlap_limit{}, merge_search_radius{};
    double overlap_recovery_interval{};
    float overlap_recovery_limit{}, overlap_recovery_radius{};
    uint32_t score_scale{};
    std::vector<uint32_t> score_table;

    static SimulatorConfig Load(const std::filesystem::path& path);
    static SimulatorConfig FromJson(std::string_view json);
    void Validate() const;
    std::string Hash() const;
    uint32_t Ticks(double seconds) const;
    float TimeStep() const { return 1.0f / static_cast<float>(physics_hz); }
};

}  // namespace sim
