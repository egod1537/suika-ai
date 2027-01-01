#include "sim/batch.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <optional>

namespace py = pybind11;
using namespace pybind11::literals;

namespace {

sim::SimulatorConfig Config(py::object path, std::optional<bool> debug_events = std::nullopt) {
    if (path.is_none()) path = py::module_::import("merge_sim").attr("_default_config");
    auto config = sim::SimulatorConfig::Load(path.cast<std::filesystem::path>());
    if (debug_events) config.debug_events = *debug_events;
    return config;
}

py::object Reason(sim::TerminationReason reason) {
    if (reason == sim::TerminationReason::None) return py::none();
    return py::str(sim::Name(reason));
}

py::list Contacts(const std::vector<sim::ContactEvent>& contacts) {
    py::list result;
    for (const auto& event : contacts) {
        result.append(py::dict("tick"_a=event.tick, "first"_a=event.first,
                               "second"_a=event.second, "x"_a=event.x, "y"_a=event.y));
    }
    return result;
}

py::dict Info(const sim::StepInfo& data, bool debug = false) {
    py::list merges;
    for (const auto& m : data.merges) {
        py::object result_type = py::none();
        py::object result_id = py::none();
        if (m.result_type >= 0) {
            result_type = py::int_(m.result_type);
            result_id = py::int_(m.result_id);
        }
        py::dict item("tick"_a=m.tick, "first"_a=m.first, "second"_a=m.second,
            "result_id"_a=result_id, "input_type"_a=m.input_type, "result_type"_a=result_type,
            "points"_a=m.points, "position_corrected"_a=m.position_corrected);
        if (data.classic_interval) {
            item["x"] = m.x;
            item["y"] = m.y;
        }
        merges.append(std::move(item));
    }
    const bool error = data.termination_reason == sim::TerminationReason::InvalidPhysicsState ||
                       data.termination_reason == sim::TerminationReason::ObjectOutOfBounds;
    py::dict info("score"_a=data.score, "turn"_a=data.turn, "physics_ticks"_a=data.physics_ticks,
                  "total_physics_ticks"_a=data.total_physics_ticks, "merge_count"_a=data.merges.size(),
                  "decision_timeout"_a=data.decision_timeout, "termination_reason"_a=Reason(data.termination_reason),
                  "merge_events"_a=merges, "error"_a=error);
    if (data.classic_interval) {
        py::list boards;
        for (const auto& r : data.removals) {
            boards.append(py::dict("tick"_a=r.tick, "objects"_a=r.objects));
        }
        info["removal_boards"] = std::move(boards);
        if (!data.training_motion.empty()) info["training_motion"] = data.training_motion;
    }
    if (data.cancelled_drops) info["cancelled_drops"] = data.cancelled_drops;
    if (!data.frame_steps.empty()) info["frame_steps"] = data.frame_steps;
    if (debug || !data.debug_events.empty()) {
        py::list events;
        for (const auto& event : data.debug_events) {
            events.append(py::dict("tick"_a=event.tick, "entity"_a=event.entity, "kind"_a=event.kind));
        }
        info["debug_events"] = std::move(events);
    }
    if (debug) info["contacts"] = Contacts(data.contacts);
    return info;
}

py::dict Schema(const sim::ObservationSchema& schema) {
    return py::dict("max_objects"_a=schema.max_objects, "object_features"_a=schema.object_features,
                    "global_features"_a=schema.global_features, "actions"_a=schema.actions,
                    "token_types"_a=schema.token_types, "spawnable_types"_a=schema.spawnable_types);
}

template <typename T>
py::array OwnedArray(std::vector<T> data, const py::dtype& dtype, std::vector<py::ssize_t> shape) {
    auto storage = std::make_unique<std::vector<T>>(std::move(data));
    const auto* buffer = storage->data();
    py::capsule owner(storage.get(), [](void* ptr) { delete static_cast<std::vector<T>*>(ptr); });
    storage.release();
    return py::array(dtype, std::move(shape), {}, buffer, owner);
}

py::dict Observation(sim::Observation data, const sim::ObservationSchema& schema) {
    const auto n = static_cast<py::ssize_t>(schema.max_objects);
    const auto d = static_cast<py::ssize_t>(schema.object_features);
    const auto g = static_cast<py::ssize_t>(schema.global_features);
    const auto a = static_cast<py::ssize_t>(schema.actions);
    return py::dict("objects"_a=OwnedArray(std::move(data.objects), py::dtype::of<float>(), {n, d}),
                    "object_mask"_a=OwnedArray(std::move(data.object_mask), py::dtype("bool"), {n}),
                    "global"_a=OwnedArray(std::move(data.global), py::dtype::of<float>(), {g}),
                    "danger_timer"_a=data.danger_timer,
                    "action_mask"_a=OwnedArray(std::move(data.action_mask), py::dtype("bool"), {a}));
}

template <typename GetObservation>
py::dict BatchObservation(size_t count, const sim::ObservationSchema& schema, GetObservation get) {
    const auto b = static_cast<py::ssize_t>(count);
    const auto n = static_cast<py::ssize_t>(schema.max_objects);
    const auto d = static_cast<py::ssize_t>(schema.object_features);
    const auto g = static_cast<py::ssize_t>(schema.global_features);
    const auto a = static_cast<py::ssize_t>(schema.actions);
    py::array_t<float> objects({b, n, d});
    py::array_t<bool> object_mask({b, n});
    py::array_t<float> global({b, g});
    py::array_t<float> danger(b);
    py::array_t<bool> actions({b, a});
    for (py::ssize_t i = 0; i < b; ++i) {
        const auto& row = get(static_cast<size_t>(i));
        std::copy(row.objects.begin(), row.objects.end(), objects.mutable_data(i, 0, 0));
        std::copy(row.object_mask.begin(), row.object_mask.end(), object_mask.mutable_data(i, 0));
        std::copy(row.global.begin(), row.global.end(), global.mutable_data(i, 0));
        std::copy(row.action_mask.begin(), row.action_mask.end(), actions.mutable_data(i, 0));
        danger.mutable_at(i) = row.danger_timer;
    }
    return py::dict("objects"_a=objects, "object_mask"_a=object_mask, "global"_a=global,
                    "danger_timer"_a=danger, "action_mask"_a=actions);
}

py::tuple ResetBatch(const std::vector<sim::ResetResult>& rows, const sim::BatchSimulator& batch) {
    auto obs = BatchObservation(rows.size(), batch.GetSchema(),
                                [&rows](size_t i) -> const sim::Observation& { return rows[i].observation; });
    py::list info;
    for (const auto& row : rows) info.append(Info(row.info, batch.DebugEvents()));
    return py::make_tuple(std::move(obs), std::move(info));
}

py::tuple Result(sim::StepResult result, const sim::Simulator& env) {
    return py::make_tuple(Observation(std::move(result.observation), env.GetSchema()), result.reward,
                          result.terminated, result.truncated, Info(result.info, env.Config().debug_events));
}

sim::SnapshotMode Mode(const std::string& mode) {
    if (mode == "exact") return sim::SnapshotMode::Exact;
    if (mode == "fast") return sim::SnapshotMode::Fast;
    throw std::invalid_argument("snapshot mode must be 'exact' or 'fast'");
}

uint32_t Action(int64_t action) {
    if (action < 0 || action > UINT32_MAX) throw std::out_of_range("action is outside the configured bins");
    return static_cast<uint32_t>(action);
}

using Choice = std::pair<std::optional<int64_t>, std::optional<int64_t>>;

sim::TimedAction Timed(std::optional<int64_t> drop, std::optional<int64_t> wait) {
    if (drop.has_value() == wait.has_value()) throw std::invalid_argument("specify exactly one of drop_bin or wait_ticks");
    if (drop) return sim::DropAction{Action(*drop)};
    return sim::WaitAction{Action(*wait)};
}

sim::ClassicInterval Classic(std::optional<int64_t> drop, std::optional<int64_t> wait, int64_t hold,
                             bool training_labels) {
    if (wait && training_labels) throw std::invalid_argument("motion labels require a fixed interval");
    if (drop.has_value() == wait.has_value() || (wait && hold))
        throw std::invalid_argument("specify a Classic drop or a standalone wait");
    if (drop) return sim::ClassicDrop{Action(*drop), Action(hold), training_labels};
    return sim::WaitAction{Action(*wait)};
}

py::tuple StepBatch(std::vector<sim::BatchStepResult>& rows, const sim::BatchSimulator& batch) {
    auto obs = BatchObservation(rows.size(), batch.GetSchema(),
        [&rows](size_t i) -> const sim::Observation& { return rows[i].step.observation; });
    const auto count = static_cast<py::ssize_t>(rows.size());
    py::array_t<int64_t> rewards(count);
    py::array_t<bool> terminated(count), truncated(count);
    py::list info;
    for (py::ssize_t i = 0; i < count; ++i) {
        auto& row = rows[static_cast<size_t>(i)];
        rewards.mutable_at(i) = row.step.reward;
        terminated.mutable_at(i) = row.step.terminated;
        truncated.mutable_at(i) = row.step.truncated;
        auto item = Info(row.step.info, batch.DebugEvents());
        if (row.reset_seed) {
            item["reset_seed"] = *row.reset_seed;
            item["final_observation"] = Observation(std::move(*row.final_observation), batch.GetSchema());
        }
        info.append(std::move(item));
    }
    return py::make_tuple(std::move(obs), std::move(rewards), std::move(terminated),
                          std::move(truncated), std::move(info));
}

// Training-only labels in the same row order as Observe(). Do not expose InternalState.
py::list MotionLabels(const std::vector<sim::ObjectState>& objects) {
    py::list result;
    for (const auto& o : objects) {
        result.append(py::make_tuple(o.id, o.angle, o.angular_velocity, o.birth_tick));
    }
    return result;
}

py::dict RenderBody(const sim::RenderObject& object, bool classic) {
    py::dict body("id"_a=object.id, "type"_a=object.type, "x"_a=object.x, "y"_a=object.y,
                  "vx"_a=object.vx, "vy"_a=object.vy, "angle"_a=object.angle);
    if (classic) body["landed"] = object.landed;
    return body;
}

py::dict RenderState(const sim::Simulator& env) {
    const auto state = env.GetRenderState();
    py::list objects;
    for (const auto& object : state.objects) objects.append(RenderBody(object, env.Config().IsClassic()));
    py::dict result("objects"_a=objects, "contacts"_a=Contacts(state.contacts), "board_width"_a=state.board_width,
                    "board_height"_a=state.board_height, "drop_height"_a=state.drop_height,
                    "danger_line"_a=state.danger_line, "drop_x"_a=state.drop_x, "radii"_a=state.radii,
                    "current_token"_a=state.current_token, "next_token"_a=state.next_token,
                    "score"_a=state.score, "turn"_a=state.turn, "can_drop"_a=state.can_drop,
                    "termination_reason"_a=Reason(state.termination_reason));
    if (env.Config().IsClassic()) {
        if (!state.has_current) result["current_token"] = py::none();
        py::list effects;
        for (const auto& m : env.Info().merges) {
            effects.append(py::dict("tick"_a=m.tick, "x"_a=m.x, "y"_a=m.y,
                "level"_a=m.input_type, "points"_a=m.points, "first"_a=m.first, "second"_a=m.second));
        }
        result["merge_effects"] = effects;
        py::list eliminating;
        for (const auto& m : state.eliminating) {
            eliminating.append(py::dict("tick"_a=m.tick, "result"_a=m.result_id,
                "first"_a=RenderBody(m.first, true), "second"_a=RenderBody(m.second, true)));
        }
        result["eliminating"] = eliminating;
    }
    return result;
}

// A browser frame needs the current counters, without allocating the policy
// observation or converting the complete decision history to Python objects.
py::dict FrameState(const sim::Simulator& env) {
    auto view = RenderState(env);
    const auto& info = env.Info();
    view["reward"] = env.Reward();
    view["physics_ticks"] = info.physics_ticks;
    view["total_ticks"] = info.total_physics_ticks;
    view["merge_count"] = info.merges.size();
    view["decision_timeout"] = info.decision_timeout;
    return view;
}

}  // namespace

PYBIND11_MODULE(_core, module) {
    module.def("build_info", [] {
        const auto info = sim::Simulator::GetBuildInfo();
        return py::dict("engine"_a=info.engine, "version"_a=info.version,
                        "build"_a=info.build, "compiler"_a=info.compiler);
    });

    py::class_<sim::Snapshot>(module, "Snapshot")
        .def("to_bytes", [](const sim::Snapshot& snapshot) { return py::bytes(snapshot.Serialize()); })
        .def_static("from_bytes", [](const py::bytes& bytes) {
            return sim::Snapshot::Deserialize(bytes.cast<std::string>());
        })
        .def_property_readonly("mode", [](const sim::Snapshot& snapshot) {
            return snapshot.Mode() == sim::SnapshotMode::Exact ? "exact" : "fast";
        });

    py::class_<sim::Simulator>(module, "Simulator")
        .def(py::init([](py::object path, std::optional<bool> debug) {
            return std::make_unique<sim::Simulator>(Config(std::move(path), debug));
        }), "config_path"_a=py::none(), py::kw_only(), "debug_events"_a=py::none())
        .def("reset", [](sim::Simulator& env, uint64_t seed) {
            auto obs = env.Reset(seed);
            return py::make_tuple(Observation(std::move(obs), env.GetSchema()),
                                  Info(env.Info(), env.Config().debug_events));
        }, "seed"_a)
        .def("step", [](sim::Simulator& env, int64_t action) {
            return Result(env.Step(Action(action)), env);
        }, "action"_a)
        .def("step_classic", [](sim::Simulator& env, int64_t bin, int64_t hold) {
            return Result(env.StepClassic({Action(bin), Action(hold)}), env);
        }, "action"_a, "hold_ticks"_a)
        .def("replay_classic_drop", [](sim::Simulator& env, int64_t bin, float position) {
            return Result(env.ReplayClassicDrop(Action(bin), position), env);
        }, "action"_a, "position"_a)
        .def("step_classic_interval", [](sim::Simulator& env, std::optional<int64_t> drop,
                                         std::optional<int64_t> wait, int64_t hold, bool labels) {
            return Result(env.StepClassicInterval(Classic(drop, wait, hold, labels)), env);
        }, py::kw_only(), "drop_bin"_a=py::none(), "wait_ticks"_a=py::none(), "hold_ticks"_a=0,
           "training_labels"_a=false)
        .def("step_timed", [](sim::Simulator& env, std::optional<int64_t> drop, std::optional<int64_t> wait) {
            return Result(env.StepTimed(Timed(drop, wait)), env);
        }, py::kw_only(), "drop_bin"_a=py::none(), "wait_ticks"_a=py::none())
        .def("begin_timed", [](sim::Simulator& env, std::optional<int64_t> drop, std::optional<int64_t> wait) {
            env.BeginTimed(Timed(drop, wait));
        }, py::kw_only(), "drop_bin"_a=py::none(), "wait_ticks"_a=py::none())
        .def("can_wait", &sim::Simulator::CanWait)
        .def("training_motion", [](const sim::Simulator& env) { return MotionLabels(env.InspectState().objects); })
        .def("observe", [](const sim::Simulator& env) { return Observation(env.Observe(), env.GetSchema()); })
        .def("legal_actions", [](const sim::Simulator& env) {
            return OwnedArray(env.GetLegalActions(), py::dtype("bool"),
                              {static_cast<py::ssize_t>(env.GetSchema().actions)});
        })
        .def("schema", [](const sim::Simulator& env) { return Schema(env.GetSchema()); })
        .def("snapshot", [](const sim::Simulator& env, const std::string& mode) {
            return env.CreateSnapshot(Mode(mode));
        }, "mode"_a="exact")
        .def("restore", &sim::Simulator::RestoreSnapshot, "snapshot"_a)
        .def("clone", [](const sim::Simulator& env, const std::string& mode) { return env.Clone(Mode(mode)); },
             "mode"_a="exact")
        .def("reseed_future", &sim::Simulator::ReseedFuture, "seed"_a)
        .def("set_public_opening_tokens", &sim::Simulator::SetPublicOpeningTokens, "tokens"_a)
        .def("is_finished", &sim::Simulator::IsFinished)
        .def("can_drop", &sim::Simulator::CanDrop)
        .def("is_terminated", &sim::Simulator::IsTerminated)
        .def("is_truncated", &sim::Simulator::IsTruncated)
        .def("state_hash", &sim::Simulator::StateHash)
        .def_property_readonly("config_hash", &sim::Simulator::ConfigHash)
        .def_property_readonly("physics_hz", [](const sim::Simulator& env) { return env.Config().physics_hz; })
        .def_property_readonly("is_classic", [](const sim::Simulator& env) { return env.Config().IsClassic(); })
        .def_property_readonly("engine", &sim::Simulator::Engine)
        .def("player_position", &sim::Simulator::PlayerPosition, "position"_a, "axis"_a = 0, "seconds"_a = 0)
        .def("action_position", [](const sim::Simulator& env, int64_t action) {
            return env.ActionPosition(Action(action));
        }, "action"_a)
        .def("begin_decision", [](sim::Simulator& env, int64_t action) { env.BeginDecision(Action(action)); }, "action"_a)
        .def("begin_decision_at_position", [](sim::Simulator& env, int64_t action, float position) {
            env.BeginDecisionAtPosition(Action(action), position);
        }, "action"_a, "position"_a)
        .def("begin_desktop_decision_at_position", [](sim::Simulator& env, int64_t action, float position) {
            env.BeginDesktopDecisionAtPosition(Action(action), position);
        }, "action"_a, "position"_a)
        .def("tick", &sim::Simulator::AdvanceTick)
        .def("advance_frame", &sim::Simulator::AdvanceFrame, "ticks"_a)
        .def("decision_active", &sim::Simulator::DecisionActive)
        .def("last_result", [](const sim::Simulator& env) { return Result(env.LastResult(), env); })
        .def("render_state", &RenderState)
        .def("frame_state", &FrameState)
        .def_property_readonly("score", [](const sim::Simulator& env) { return env.Info().score; })
        .def("render_rgb", [](const sim::Simulator& env, int width, int height) {
            return py::module_::import("merge_sim.viewer").attr("render_rgb")(RenderState(env), width, height);
        }, "width"_a=288, "height"_a=400);

    py::class_<sim::BatchSimulator>(module, "BatchSimulator")
        .def(py::init([](size_t num_envs, py::object path, size_t workers, bool auto_reset) {
            return std::make_unique<sim::BatchSimulator>(Config(std::move(path)), num_envs, workers, auto_reset);
        }), "num_envs"_a, "config_path"_a=py::none(), py::kw_only(), "workers"_a=1, "auto_reset"_a=false)
        .def("reset", [](sim::BatchSimulator& batch, const std::vector<uint64_t>& seeds) {
            std::vector<sim::ResetResult> rows;
            {
                py::gil_scoped_release release;
                rows = batch.Reset(seeds);
            }
            return ResetBatch(rows, batch);
        }, "seeds"_a)
        .def("reset_at", [](sim::BatchSimulator& batch, const std::vector<size_t>& indices,
                            const std::vector<uint64_t>& seeds) {
            std::vector<sim::ResetResult> rows;
            {
                py::gil_scoped_release release;
                rows = batch.ResetAt(indices, seeds);
            }
            return ResetBatch(rows, batch);
        }, "indices"_a, "seeds"_a)
        .def("training_motion", [](const sim::BatchSimulator& batch) {
            py::list labels;
            for (const auto& objects : batch.TrainingObjects()) labels.append(MotionLabels(objects));
            return labels;
        })
        .def("restore_at", [](sim::BatchSimulator& batch, const std::vector<size_t>& indices,
                              const std::vector<sim::Snapshot>& snapshots) {
            std::vector<sim::ResetResult> rows;
            {
                py::gil_scoped_release release;
                rows = batch.RestoreAt(indices, snapshots);
            }
            return ResetBatch(rows, batch);
        }, "indices"_a, "snapshots"_a)
        .def("step", [](sim::BatchSimulator& batch, const std::vector<int64_t>& requested) {
            std::vector<uint32_t> actions;
            actions.reserve(requested.size());
            for (const auto action : requested) actions.push_back(Action(action));
            std::vector<sim::BatchStepResult> rows;
            {
                py::gil_scoped_release release;
                rows = batch.Step(actions);
            }
            return StepBatch(rows, batch);
        }, "actions"_a)
        .def("step_classic", [](sim::BatchSimulator& batch, const std::vector<int64_t>& requested, int64_t hold) {
            std::vector<sim::ClassicDrop> actions;
            actions.reserve(requested.size());
            for (const auto bin : requested) actions.push_back({Action(bin), Action(hold)});
            std::vector<sim::BatchStepResult> rows;
            {
                py::gil_scoped_release release;
                rows = batch.StepClassic(actions);
            }
            return StepBatch(rows, batch);
        }, "actions"_a, "hold_ticks"_a)
        .def("step_classic_interval", [](sim::BatchSimulator& batch, const std::vector<Choice>& choices,
                                          int64_t hold, bool labels) {
            std::vector<sim::ClassicInterval> actions;
            actions.reserve(choices.size());
            for (const auto& choice : choices) actions.push_back(Classic(choice.first, choice.second, hold, labels));
            std::vector<sim::BatchStepResult> rows;
            {
                py::gil_scoped_release release;
                rows = batch.StepClassicInterval(actions);
            }
            return StepBatch(rows, batch);
        }, "actions"_a, "hold_ticks"_a=0, "training_labels"_a=false)
        .def("step_timed", [](sim::BatchSimulator& batch, const std::vector<Choice>& choices) {
            std::vector<sim::TimedAction> actions;
            actions.reserve(choices.size());
            for (const auto& choice : choices) actions.push_back(Timed(choice.first, choice.second));
            std::vector<sim::BatchStepResult> rows;
            {
                py::gil_scoped_release release;
                rows = batch.StepTimed(actions);
            }
            return StepBatch(rows, batch);
        }, "actions"_a)
        .def("state_hashes", &sim::BatchSimulator::StateHashes, py::call_guard<py::gil_scoped_release>())
        .def("schema", [](const sim::BatchSimulator& batch) { return Schema(batch.GetSchema()); })
        .def_property_readonly("num_envs", &sim::BatchSimulator::Size)
        .def_property_readonly("workers", &sim::BatchSimulator::Workers)
        .def_property_readonly("config_hash", &sim::BatchSimulator::ConfigHash);
}
