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
    float center_x{}, center_y{};
};

enum class MaximumTypeRule { Remove, Keep };
enum class RandomMode { SplitMix64, SteamClassic };

struct SimulatorConfig {
    float board_width{}, board_height{}, drop_height{}, danger_line{};
    std::array<float, 2> gravity{};
    float linear_damping{}, angular_damping{};
    uint32_t physics_hz{}, physics_substeps{};
    float contact_hertz{}, contact_damping_ratio{}, contact_push_speed{}, contact_recycle_distance{};
    float friction{}, restitution{}, floor_rolling_resistance{};
    bool rotation{}, sleeping{}, bullet_tokens{}, debug_events{}, public_opening_sequence{};
    std::vector<TokenConfig> tokens;
    std::vector<uint16_t> public_opening_tokens;
    std::vector<double> spawn_distribution;
    uint32_t action_bins{}, max_episode_turns{}, max_observed_objects{};
    double minimum_drop_interval{}, settlement_time{}, max_decision_duration{};
    double drop_release_delay{};
    float drop_speed{8.0f};
    double danger_line_timeout{}, free_fall_timeout{};
    float drop_epsilon{}, linear_velocity_threshold{}, angular_velocity_threshold{};
    float out_of_bounds_margin{}, velocity_reference{};
    MaximumTypeRule maximum_type_rule{};
    RandomMode random_mode{RandomMode::SplitMix64};
    float merge_overlap_limit{}, merge_search_radius{};
    double merge_delay{};
    double overlap_recovery_interval{};
    float overlap_recovery_limit{}, overlap_recovery_radius{};
    uint32_t score_scale{};
    std::vector<uint32_t> score_table;

    static SimulatorConfig Load(const std::filesystem::path& path);
    static SimulatorConfig FromJson(std::string_view json);
    void Validate() const;
    std::string Hash() const;
    uint32_t Ticks(double seconds) const;
    bool IsClassic() const { return random_mode == RandomMode::SteamClassic; }
    float TimeStep() const {
        // TimeManager stores the recovered fixed step as a rational time.
        if (IsClassic() && physics_hz == 50) return static_cast<float>(2822399.0 / 141120000.0);
        return 1.0f / static_cast<float>(physics_hz);
    }
};

}  // namespace sim
