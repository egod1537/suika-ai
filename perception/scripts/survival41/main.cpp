#include "survival.hpp"

int main(int argc, char **argv) try {
    if (argc != 4)
        throw std::invalid_argument("usage: survival41 profile seed policy < opening.json");
    const auto cfg = sim::SimulatorConfig::Load(argv[1]);
    const std::string policy = argv[3];
    if (cfg.action_bins != 41 || cfg.physics_hz != 50 || cfg.tokens.size() != 11 ||
        cfg.spawn_distribution.size() != 5 || cfg.max_episode_turns != 200000 ||
        (policy != "life2" && policy != "life16" && policy != "gain16"))
        throw std::invalid_argument("wrong game or search");
    for (auto p : cfg.spawn_distribution)
        if (std::abs(p - .2) > 1e-6)
            throw std::invalid_argument("unexpected spawn weights");
    const auto prefix = grid41::Json::parse(std::cin).get<std::vector<int>>();
    std::cout << survival41::play(cfg, std::stoull(argv[2]), policy, prefix).dump() << '\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
