// Offline audit for completed Classic training records. No simulator or actor binding.
// Each input row describes an observed prefix. Emit only its mass and crossing turns.
#include "episode.hpp"

#include <array>
#include <cstdint>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const auto config = sim::SimulatorConfig::Load(argv[1]);
    if (!config.IsClassic() || !config.public_opening_tokens.empty()) return 1;
    constexpr std::array<unsigned, 3> thresholds{1024, 1536, 2048};
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    uint64_t id, seed;
    unsigned drops;
    while (std::cin >> id) {
        if (!(std::cin >> seed >> drops) || !drops || drops > 200000) return 1;
        sim::detail::TokenQueue queue(config, seed);
        unsigned total = 0, before = 0;
        std::array<unsigned, thresholds.size()> first{};
        for (unsigned i = 1; i <= drops; ++i) {
            before = total;
            if (queue.current >= 5) return 1;
            total += 1u << queue.current;
            for (size_t j = 0; j < first.size(); ++j) {
                if (!first[j] && total >= thresholds[j]) first[j] = i;
            }
            if (i < drops) queue.Advance(config, i);
        }
        std::cout << id << ' ' << total << ' ' << before;
        for (auto turn : first) std::cout << ' ' << turn;
        std::cout << '\n';
    }
    return std::cin.eof() && std::cout ? 0 : 1;
}
