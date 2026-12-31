#include "sim/config.hpp"
#include "hash.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace sim {
namespace {

using Json = nlohmann::json;

void Require(bool valid, const char* field) {
    if (!valid) throw std::invalid_argument(std::string("invalid configuration: ") + field);
}

bool InRange(double value, double minimum, double maximum) {
    return std::isfinite(value) && minimum <= value && value <= maximum;
}

uint32_t ReadUnsigned(const Json& value, const char* field) {
    Require(value.is_number_integer() && value >= 0 && value <= UINT32_MAX, field);
    return value.get<uint32_t>();
}

}  // namespace

SimulatorConfig SimulatorConfig::Load(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        const auto utf8 = path.u8string();
        throw std::invalid_argument("cannot open configuration: " + std::string(utf8.begin(), utf8.end()));
    }
    const std::string text{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    return FromJson(text);
}

SimulatorConfig SimulatorConfig::FromJson(std::string_view text) {
    SimulatorConfig c;
    try {
        const auto j = Json::parse(text);
        const auto read_float = [&](const char* key) { return j.at(key).get<float>(); };
        const auto read_double = [&](const char* key) { return j.at(key).get<double>(); };
        const auto read_uint = [&](const char* key) { return ReadUnsigned(j.at(key), key); };

        c.board_width = read_float("board_width");
        c.board_height = read_float("board_height");
        c.drop_height = read_float("drop_height");
        c.drop_release_delay = j.value("drop_release_delay", 0.0);
        c.drop_speed = j.value("drop_speed", 8.0f);
        c.danger_line = read_float("danger_line");
        const auto& gravity = j.at("gravity");
        Require(gravity.is_array() && gravity.size() == 2, "gravity");
        c.gravity = {gravity.at(0).get<float>(), gravity.at(1).get<float>()};
        c.linear_damping = j.value("linear_damping", 0.0f);
        c.angular_damping = j.value("angular_damping", 0.0f);
        c.physics_hz = read_uint("physics_hz");
        c.physics_substeps = read_uint("physics_substeps");
        c.contact_hertz = read_float("contact_hertz");
        c.contact_damping_ratio = read_float("contact_damping_ratio");
        c.contact_push_speed = read_float("contact_push_speed");
        c.contact_recycle_distance = read_float("contact_recycle_distance");
        c.bullet_tokens = j.at("bullet_tokens").get<bool>();
        c.friction = read_float("friction");
        c.restitution = read_float("restitution");
        c.floor_rolling_resistance = j.value("floor_rolling_resistance", 0.0f);
        const float density = read_float("density");
        Require(InRange(density, 0.0001, 10000), "density");
        c.rotation = j.at("rotation").get<bool>();
        c.sleeping = j.at("sleeping").get<bool>();
        c.debug_events = j.at("debug_events").get<bool>();
        c.public_opening_sequence = j.value("public_opening_sequence", false);
        const auto& tokens = j.at("tokens");
        Require(tokens.is_array(), "tokens");
        for (const auto& token : tokens) {
            c.tokens.push_back({token.at("radius").get<float>(), token.value("density", density),
                                token.value("friction", c.friction),
                                token.value("restitution", c.restitution),
                                token.value("center_x", 0.f), token.value("center_y", 0.f)});
        }
        if (j.contains("public_opening_tokens")) {
            Require(j.at("public_opening_tokens").is_array(), "public_opening_tokens");
            for (const auto& token : j.at("public_opening_tokens")) {
                const auto value = ReadUnsigned(token, "public_opening_tokens");
                Require(value < c.tokens.size(), "public_opening_tokens");
                c.public_opening_tokens.push_back(static_cast<uint16_t>(value));
            }
        }
        c.spawn_distribution = j.at("spawn_distribution").get<std::vector<double>>();
        c.action_bins = read_uint("action_bins");
        c.drop_epsilon = read_float("drop_epsilon");
        c.minimum_drop_interval = read_double("minimum_drop_interval");
        c.settlement_time = read_double("settlement_time");
        c.linear_velocity_threshold = read_float("linear_velocity_threshold");
        c.angular_velocity_threshold = read_float("angular_velocity_threshold");
        c.max_decision_duration = read_double("max_decision_duration");
        c.danger_line_timeout = read_double("danger_line_timeout");
        c.free_fall_timeout = read_double("free_fall_timeout");
        c.out_of_bounds_margin = read_float("out_of_bounds_margin");
        c.max_episode_turns = read_uint("max_episode_turns");
        c.max_observed_objects = read_uint("max_observed_objects");
        c.velocity_reference = read_float("velocity_reference");
        const auto rule = j.at("maximum_type_rule").get<std::string>();
        Require(rule == "remove" || rule == "keep", "maximum_type_rule");
        c.maximum_type_rule = rule == "remove" ? MaximumTypeRule::Remove : MaximumTypeRule::Keep;
        const auto random_mode = j.value("random_mode", std::string("splitmix64"));
        Require(random_mode == "splitmix64" || random_mode == "steam_classic", "random_mode");
        c.random_mode = random_mode == "steam_classic" ? RandomMode::SteamClassic : RandomMode::SplitMix64;
        c.merge_overlap_limit = read_float("merge_overlap_limit");
        c.merge_delay = j.value("merge_delay", 0.0);
        c.merge_search_radius = read_float("merge_search_radius");
        c.overlap_recovery_interval = read_double("overlap_recovery_interval");
        c.overlap_recovery_limit = read_float("overlap_recovery_limit");
        c.overlap_recovery_radius = read_float("overlap_recovery_radius");
        c.score_scale = read_uint("score_scale");
        if (j.contains("score_table")) {
            Require(j.at("score_table").is_array(), "score_table");
            for (const auto& score : j.at("score_table")) {
                c.score_table.push_back(ReadUnsigned(score, "score_table"));
            }
        }
    } catch (const Json::exception& e) {
        throw std::invalid_argument(std::string("invalid configuration: ") + e.what());
    }
    c.Validate();
    return c;
}

void SimulatorConfig::Validate() const {
    Require(InRange(board_width, 0.05, 1000) && InRange(board_height, 0.05, 1000), "board size");
    Require(InRange(drop_height, 0.01, board_height), "drop_height");
    Require(InRange(drop_speed, 0, 1000), "drop_speed");
    Require(InRange(danger_line, 0.01, board_height), "danger_line");
    Require(InRange(gravity[0], -1000, 1000) && InRange(gravity[1], -1000, 1000), "gravity");
    Require(InRange(linear_damping, 0, 1000) && InRange(angular_damping, 0, 1000), "body damping");
    Require(physics_hz >= 30 && physics_hz <= 2000 && physics_substeps >= 1 &&
            physics_substeps <= 64, "physics_hz / physics_substeps");
    Require(InRange(contact_hertz, 1, 1000) && InRange(contact_damping_ratio, 0, 100) &&
            InRange(contact_push_speed, 0.01, 100) && InRange(contact_recycle_distance, 0, 1),
            "contact solver parameters");
    Require(InRange(friction, 0, 10) && InRange(restitution, 0, 1), "wall material");
    Require(InRange(floor_rolling_resistance, 0, 1), "floor_rolling_resistance");
    Require(InRange(drop_epsilon, 0, board_width / 2), "drop_epsilon");
    Require(!tokens.empty() && tokens.size() <= 256, "token type count");
    for (const auto& token : tokens) {
        Require(InRange(token.radius, 0.01, board_height) &&
                token.radius + drop_epsilon < board_width / 2, "token radius");
        Require(InRange(token.density, 0.0001, 10000) && InRange(token.friction, 0, 10) &&
                InRange(token.restitution, 0, 1), "token material");
        Require(std::hypot(token.center_x, token.center_y) <= token.radius &&
                (IsClassic() || (token.center_x == 0 && token.center_y == 0)), "token center");
    }
    Require(public_opening_tokens.size() <= max_episode_turns, "public_opening_tokens");
    for (const auto token : public_opening_tokens) {
        Require(token < tokens.size(), "public_opening_tokens");
    }
    Require(!spawn_distribution.empty() && spawn_distribution.size() <= tokens.size(), "spawn types");
    double probability_sum = 0;
    for (size_t i = 0; i < spawn_distribution.size(); ++i) {
        const double probability = spawn_distribution[i];
        Require(InRange(probability, 0, 1), "spawn probability");
        Require(tokens[i].radius + drop_epsilon <= drop_height, "spawn token height");
        probability_sum += probability;
    }
    Require(std::abs(probability_sum - 1) <= 1e-9, "spawn probabilities must sum to 1");
    Require(action_bins >= 2 && action_bins <= 65536, "action_bins");
    Require(InRange(minimum_drop_interval, 0, 60) && InRange(settlement_time, 0, 60) &&
            InRange(max_decision_duration, 1.0 / physics_hz, 60) &&
            max_decision_duration >= minimum_drop_interval, "decision timing");
    Require(InRange(drop_release_delay, 0, max_decision_duration) &&
            Ticks(drop_release_delay) < Ticks(max_decision_duration), "drop_release_delay");
    Require(InRange(danger_line_timeout, 1.0 / physics_hz, 60) &&
            InRange(free_fall_timeout, 1.0 / physics_hz, 60), "danger/free fall timeout");
    Require(InRange(linear_velocity_threshold, 0, 1000) &&
            InRange(angular_velocity_threshold, 0, 1000), "settlement thresholds");
    Require(InRange(out_of_bounds_margin, 0.01, 1000), "out_of_bounds_margin");
    Require(InRange(velocity_reference, 0.0001, 10000), "velocity_reference");
    Require(max_episode_turns >= 1 && max_episode_turns <= 1000000, "max_episode_turns");
    Require(max_observed_objects >= 1 && max_observed_objects <= 4096, "max_observed_objects");
    Require(maximum_type_rule == MaximumTypeRule::Remove || maximum_type_rule == MaximumTypeRule::Keep,
            "maximum_type_rule");
    Require(random_mode == RandomMode::SplitMix64 || random_mode == RandomMode::SteamClassic, "random_mode");
    if (IsClassic()) {
        Require(tokens.size() == 11 && spawn_distribution.size() == 5, "Classic fruit definitions");
        Require(board_width > 5.32f && physics_substeps == 1 && drop_speed == 0 &&
                drop_release_delay == 0 && minimum_drop_interval == 0 && merge_delay == 0,
                "Classic board and timing");
    }
    Require(InRange(merge_overlap_limit, 0, 1) && InRange(merge_search_radius, 0, 4),
            "merge placement parameters");
    Require(InRange(merge_delay, 0, max_decision_duration), "merge_delay");
    Require(InRange(overlap_recovery_interval, 0, 60) && InRange(overlap_recovery_limit, 0, 1) &&
            InRange(overlap_recovery_radius, 0, 4), "overlap recovery parameters");
    // A site-specific score table may retain entries when a smaller custom
    // token set is used by a simulator test or replay.
    Require(score_table.empty() || score_table.size() >= tokens.size(), "score_table");
    const auto levels = static_cast<uint64_t>(tokens.size());
    Require(!score_table.empty() || score_scale <=
            static_cast<uint64_t>(INT64_MAX) / levels / levels / max_episode_turns, "score_scale");
}

uint32_t SimulatorConfig::Ticks(double seconds) const {
    return static_cast<uint32_t>(std::ceil(seconds * physics_hz));
}

std::string SimulatorConfig::Hash() const {
    Json token_data = Json::array();
    for (const auto& t : tokens) {
        token_data.push_back({t.radius, t.density, t.friction, t.restitution});
        if (IsClassic()) {
            token_data.back().push_back(t.center_x);
            token_data.back().push_back(t.center_y);
        }
    }
    Json data = {board_width, board_height, drop_height, danger_line, gravity, physics_hz,
        physics_substeps, contact_hertz, contact_damping_ratio, contact_push_speed,
        contact_recycle_distance, bullet_tokens,
        friction, restitution, rotation, sleeping, token_data, public_opening_tokens, spawn_distribution,
        action_bins, drop_epsilon, minimum_drop_interval, settlement_time, linear_velocity_threshold,
        angular_velocity_threshold, max_decision_duration, danger_line_timeout, free_fall_timeout,
        out_of_bounds_margin, max_episode_turns, max_observed_objects, velocity_reference,
        static_cast<int>(maximum_type_rule), merge_overlap_limit, merge_search_radius,
        static_cast<int>(random_mode), overlap_recovery_interval, overlap_recovery_limit, overlap_recovery_radius,
        score_scale, score_table, debug_events, public_opening_sequence};
    if (floor_rolling_resistance != 0) data.push_back(floor_rolling_resistance);
    if (linear_damping != 0 || angular_damping != 0) {
        data.push_back({"body_damping", linear_damping, angular_damping});
    }
    if (merge_delay != 0) data.push_back({"merge_delay", merge_delay});
    if (drop_release_delay != 0 || drop_speed != 8.0f) {
        data.push_back({drop_release_delay, drop_speed});
    }
    detail::Fingerprint hash;
    hash.Text(data.dump());
    return hash.Hex();
}

}  // namespace sim
