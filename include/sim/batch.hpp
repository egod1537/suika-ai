#pragma once

#include "sim/simulator.hpp"

#include <optional>

namespace sim {

struct ResetResult {
    Observation observation;
    StepInfo info;
};

struct BatchStepResult {
    StepResult step;
    std::optional<Observation> final_observation;
    std::optional<uint64_t> reset_seed;
};

class BatchSimulator {
public:
    BatchSimulator(const SimulatorConfig& config, size_t num_envs, size_t workers = 1,
                   bool auto_reset = false);
    ~BatchSimulator();

    std::vector<ResetResult> Reset(const std::vector<uint64_t>& seeds);
    std::vector<ResetResult> ResetAt(const std::vector<size_t>& indices,
                                     const std::vector<uint64_t>& seeds);
    std::vector<ResetResult> RestoreAt(const std::vector<size_t>& indices,
                                       const std::vector<Snapshot>& snapshots);
    std::vector<BatchStepResult> Step(const std::vector<uint32_t>& actions);
    std::vector<BatchStepResult> StepClassic(const std::vector<ClassicDrop>& actions);
    std::vector<BatchStepResult> StepClassicInterval(const std::vector<ClassicInterval>& actions);
    std::vector<BatchStepResult> StepTimed(const std::vector<TimedAction>& actions);
    std::vector<std::vector<ObjectState>> TrainingObjects() const;
    std::vector<std::string> StateHashes() const;
    ObservationSchema GetSchema() const;
    size_t Size() const;
    size_t Workers() const;
    bool DebugEvents() const;
    const std::string& ConfigHash() const;

private:
    template <class Action>
    std::vector<BatchStepResult> StepImpl(const std::vector<Action>& actions);
    struct Data;
    std::unique_ptr<Data> data_;
};

}  // namespace sim
