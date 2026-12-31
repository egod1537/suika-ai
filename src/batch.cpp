#include "sim/batch.hpp"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace sim {
namespace {

class WorkerPool {
public:
    explicit WorkerPool(size_t count) {
        if (count == 1) return;
        threads_.reserve(count);
        try {
            for (size_t i = 0; i < count; ++i) threads_.emplace_back([this] { Work(); });
        } catch (...) {
            Stop();
            throw;
        }
    }

    ~WorkerPool() { Stop(); }

    void Run(size_t count, const std::function<void(size_t)>& operation) {
        if (count < 2 || threads_.empty()) {
            for (size_t i = 0; i < count; ++i) operation(i);
            return;
        }
        std::unique_lock<std::mutex> lock(mutex_);
        operation_ = &operation;
        remaining_ = count;
        count_ = count;
        cursor_ = 0;
        failure_ = nullptr;
        available_.notify_all();
        done_.wait(lock, [&] { return remaining_ == 0; });
        operation_ = nullptr;
        if (failure_) std::rethrow_exception(failure_);
    }

private:
    void Stop() {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        available_.notify_all();
        for (auto& thread : threads_) thread.join();
    }

    void Work() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            available_.wait(lock, [&] { return stopping_ || cursor_ < count_; });
            if (stopping_) return;
            const size_t index = cursor_++;
            const auto& operation = *operation_;
            lock.unlock();
            std::exception_ptr failure;
            try { operation(index); }
            catch (...) { failure = std::current_exception(); }
            lock.lock();
            if (failure && !failure_) failure_ = failure;
            if (--remaining_ == 0) done_.notify_one();
        }
    }

    std::mutex mutex_;
    std::condition_variable available_, done_;
    bool stopping_{false};
    size_t count_{}, cursor_{}, remaining_{};
    const std::function<void(size_t)>* operation_{};
    std::exception_ptr failure_;
    std::vector<std::thread> threads_;
};

size_t ValidateWorkers(size_t num_envs, size_t workers) {
    // Keep spare slots in the 128-world engine for transactional resets and branches.
    if (num_envs == 0 || num_envs > 64) throw std::invalid_argument("num_envs must be in [1, 64]");
    if (workers == 0 || workers > 64) throw std::invalid_argument("workers must be in [1, 64]");
    return std::min(num_envs, workers);
}

}  // namespace

struct BatchSimulator::Data {
    std::vector<std::unique_ptr<Simulator>> envs;
    std::vector<uint64_t> seeds;
    size_t worker_count;
    bool auto_reset;
    mutable std::mutex api_mutex;
    WorkerPool pool;

    Data(const SimulatorConfig& config, size_t count, size_t workers, bool auto_reset_)
        : seeds(count), worker_count(workers), auto_reset(auto_reset_), pool(workers) {
        envs.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            auto env = std::make_unique<Simulator>(config);
            seeds[i] = i;
            if (i) env->ResetState(seeds[i]);
            envs.push_back(std::move(env));
        }
    }
};

BatchSimulator::BatchSimulator(const SimulatorConfig& config, size_t num_envs, size_t workers,
                               bool auto_reset)
    : data_(std::make_unique<Data>(config, num_envs, ValidateWorkers(num_envs, workers), auto_reset)) {}

BatchSimulator::~BatchSimulator() = default;

std::vector<ResetResult> BatchSimulator::Reset(const std::vector<uint64_t>& seeds) {
    std::vector<size_t> indices(Size());
    std::iota(indices.begin(), indices.end(), size_t{0});
    return ResetAt(indices, seeds);
}

std::vector<ResetResult> BatchSimulator::ResetAt(const std::vector<size_t>& indices,
                                                const std::vector<uint64_t>& seeds) {
    const std::lock_guard<std::mutex> lock(data_->api_mutex);
    if (indices.size() != seeds.size()) throw std::invalid_argument("one seed per index is required");
    std::vector<uint8_t> seen(Size(), 0);
    for (const size_t index : indices) {
        if (index >= Size()) throw std::out_of_range("batch index is out of range");
        if (seen[index]++) throw std::invalid_argument("duplicate index in reset_at");
    }
    std::vector<ResetResult> results(indices.size());
    data_->pool.Run(indices.size(), [&](size_t i) {
        const size_t index = indices[i];
        auto& env = *data_->envs[index];
        results[i] = {env.Reset(seeds[i]), env.Info()};
        data_->seeds[index] = seeds[i];
    });
    return results;
}

std::vector<ResetResult> BatchSimulator::RestoreAt(const std::vector<size_t>& indices,
                                                   const std::vector<Snapshot>& snapshots) {
    const std::lock_guard<std::mutex> lock(data_->api_mutex);
    if (indices.size() != snapshots.size()) throw std::invalid_argument("one snapshot per index is required");
    std::vector<uint8_t> seen(Size(), 0);
    for (const auto index : indices) {
        if (index >= Size()) throw std::out_of_range("batch index is out of range");
        if (seen[index]++) throw std::invalid_argument("duplicate index in restore_at");
    }
    // Validate build, configuration, replay hash and readiness on private worlds.
    // Never mutate any live slot on a partially valid request.
    std::vector<std::unique_ptr<Simulator>> staged(indices.size());
    std::vector<uint64_t> seeds(indices.size());
    std::vector<ResetResult> result(indices.size());
    data_->pool.Run(indices.size(), [&](size_t i) {
        auto& env = staged[i];
        env = std::make_unique<Simulator>(data_->envs[indices[i]]->Config());
        env->RestoreSnapshot(snapshots[i]);
        if (env->IsFinished() || !env->CanDrop()) throw std::invalid_argument("not a live decision snapshot");
        seeds[i] = env->InspectState().seed;
        result[i] = {env->Observe(), env->Info()};
    });
    for (size_t i = 0; i < indices.size(); ++i) {
        data_->envs[indices[i]]->run_.swap(staged[i]->run_);
        data_->seeds[indices[i]] = seeds[i];
    }
    return result;
}

std::vector<BatchStepResult> BatchSimulator::Step(const std::vector<uint32_t>& actions) {
    return StepImpl(actions);
}

std::vector<BatchStepResult> BatchSimulator::StepClassic(const std::vector<ClassicDrop>& actions) {
    return StepImpl(actions);
}

std::vector<BatchStepResult> BatchSimulator::StepClassicInterval(const std::vector<ClassicInterval>& actions) {
    return StepImpl(actions);
}

std::vector<BatchStepResult> BatchSimulator::StepTimed(const std::vector<TimedAction>& actions) {
    return StepImpl(actions);
}

template <class Action>
std::vector<BatchStepResult> BatchSimulator::StepImpl(const std::vector<Action>& actions) {
    const std::lock_guard<std::mutex> lock(data_->api_mutex);
    if (actions.size() != Size()) throw std::invalid_argument("one action per environment is required");
    // Validate the entire vector before dispatch to avoid a partially advanced batch.
    for (size_t i = 0; i < Size(); ++i) {
        if constexpr (std::is_same_v<Action, TimedAction>) data_->envs[i]->ValidateTimed(actions[i]);
        else if constexpr (std::is_same_v<Action, ClassicInterval>) data_->envs[i]->ValidateClassicInterval(actions[i]);
        else if constexpr (std::is_same_v<Action, ClassicDrop>) data_->envs[i]->ValidateClassic(actions[i]);
        else data_->envs[i]->ValidateAction(actions[i]);
    }
    std::vector<BatchStepResult> results(Size());
    data_->pool.Run(Size(), [&](size_t i) {
        auto& env = *data_->envs[i];
        auto& result = results[i];
        if constexpr (std::is_same_v<Action, TimedAction>) result.step = env.StepTimed(actions[i]);
        else if constexpr (std::is_same_v<Action, ClassicInterval>) result.step = env.StepClassicInterval(actions[i]);
        else if constexpr (std::is_same_v<Action, ClassicDrop>) result.step = env.StepClassic(actions[i]);
        else result.step = env.Step(actions[i]);
        if (data_->auto_reset && env.IsFinished()) {
            // Use a deterministic per-slot seed sequence. Return the terminal observation as well.
            result.reset_seed = data_->seeds[i] + 0x9e3779b97f4a7c15ULL;
            result.final_observation = std::move(result.step.observation);
            result.step.observation = env.Reset(*result.reset_seed);
            data_->seeds[i] = *result.reset_seed;
        }
    });
    return results;
}

std::vector<std::vector<ObjectState>> BatchSimulator::TrainingObjects() const {
    const std::lock_guard<std::mutex> lock(data_->api_mutex);
    std::vector<std::vector<ObjectState>> objects;
    objects.reserve(Size());
    for (const auto& env : data_->envs) objects.push_back(env->InspectState().objects);
    return objects;
}

std::vector<std::string> BatchSimulator::StateHashes() const {
    const std::lock_guard<std::mutex> lock(data_->api_mutex);
    std::vector<std::string> hashes;
    hashes.reserve(Size());
    for (const auto& env : data_->envs) hashes.push_back(env->StateHash());
    return hashes;
}

ObservationSchema BatchSimulator::GetSchema() const { return data_->envs.front()->GetSchema(); }
size_t BatchSimulator::Size() const { return data_->envs.size(); }
size_t BatchSimulator::Workers() const { return data_->worker_count; }
bool BatchSimulator::DebugEvents() const { return data_->envs.front()->Config().debug_events; }
const std::string& BatchSimulator::ConfigHash() const { return data_->envs.front()->ConfigHash(); }

}  // namespace sim
