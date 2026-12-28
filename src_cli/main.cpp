#include "sim/simulator.hpp"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

namespace {

uint64_t Number(const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("expected an unsigned integer");
    }
    return std::stoull(value);
}

void Check(const sim::Simulator& env) {
    if (env.IsTruncated() && env.Info().termination_reason != sim::TerminationReason::MaxTurns) {
        throw std::runtime_error(sim::Name(env.Info().termination_reason));
    }
}

double PeakRssMiB() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS info{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &info, sizeof(info))) {
        throw std::runtime_error("could not read peak working set");
    }
    return static_cast<double>(info.PeakWorkingSetSize) / (1024 * 1024);
#else
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) throw std::runtime_error("could not read peak RSS");
#ifdef __APPLE__
    return static_cast<double>(usage.ru_maxrss) / (1024 * 1024);
#else
    return static_cast<double>(usage.ru_maxrss) / 1024;
#endif
#endif
}

}  // namespace

int main(int argc, char** argv) {
    using Json = nlohmann::json;
    using Clock = std::chrono::steady_clock;
    try {
        if (argc < 4) {
            std::cerr << "Usage: merge-sim CONFIG SEED ACTION [ACTION ...]\n"
                      << "       merge-sim CONFIG SEED --benchmark STEPS [WARMUP]\n";
            return 2;
        }
        const auto config = sim::SimulatorConfig::Load(argv[1]);
        const auto seed = Number(argv[2]);
        sim::Simulator env(config);
        env.ResetState(seed);
        if (std::string(argv[3]) == "--benchmark") {
            if (argc < 5 || argc > 6) throw std::invalid_argument("expected --benchmark STEPS [WARMUP]");
            const auto count = Number(argv[4]);
            const auto warmup = argc == 6 ? Number(argv[5]) : 100;
            if (!count) throw std::invalid_argument("expected a positive step count");
            std::vector<double> latency;
            latency.reserve(static_cast<size_t>(count));
            std::mt19937_64 rng(seed);
            std::uniform_int_distribution<uint32_t> action(0, config.action_bins - 1);
            uint64_t ticks = 0, timeouts = 0, episodes = 0;
            for (uint64_t i = 0; i < warmup; ++i) {
                env.RunDecision(action(rng));
                Check(env);
                if (env.IsFinished()) env.ResetState(seed + i + 1);
            }

            env.ResetState(seed);
            rng.seed(seed);
            const auto start = Clock::now();
            for (uint64_t i = 0; i < count; ++i) {
                const auto before = Clock::now();
                env.RunDecision(action(rng));
                latency.push_back(std::chrono::duration<double, std::milli>(Clock::now() - before).count());
                Check(env);
                ticks += env.Info().physics_ticks;
                timeouts += env.Info().decision_timeout;
                if (env.IsFinished()) env.ResetState(seed + ++episodes);
            }
            const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
            double sum = 0;
            for (const auto ms : latency) sum += ms;
            std::sort(latency.begin(), latency.end());
            const auto build = env.GetBuildInfo();
            std::cout << Json{{"config_hash", env.ConfigHash()}, {"engine", build.engine},
                {"build", build.build}, {"compiler", build.compiler}, {"steps", count},
                {"workers", 1}, {"batch_size", 1}, {"peak_rss_mb", PeakRssMiB()},
                {"physics_ticks_per_second", ticks / elapsed}, {"decision_steps_per_second", count / elapsed},
                {"episodes_per_second", episodes / elapsed}, {"timeout_rate", double(timeouts) / count},
                {"step_latency_ms", {{"mean", sum / count}, {"p50", latency[(count - 1) / 2]},
                                    {"p95", latency[(count - 1) * 95 / 100]}}}}.dump() << '\n';
            return 0;
        }

        for (int i = 3; i < argc && !env.IsFinished(); ++i) {
            const auto action = Number(argv[i]);
            if (action >= config.action_bins) throw std::out_of_range("action is outside the configured bins");
            const auto before = env.Info().score;
            env.RunDecision(static_cast<uint32_t>(action));
            const auto& info = env.Info();
            std::cout << Json{{"turn", info.turn}, {"action", action}, {"score", info.score},
                              {"reward", info.score - before}, {"ticks", info.physics_ticks},
                              {"merge_count", info.merges.size()}, {"state_hash", env.StateHash()},
                              {"decision_timeout", info.decision_timeout},
                              {"termination_reason", sim::Name(info.termination_reason)}}.dump() << '\n';
            Check(env);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
