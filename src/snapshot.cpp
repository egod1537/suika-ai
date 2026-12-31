#include "runtime.hpp"

#include <nlohmann/json.hpp>

#include <optional>
#include <stdexcept>
#include <utility>

namespace sim {
namespace {

using Json = nlohmann::json;
using detail::CommandKind;
using detail::HasPosition;

constexpr uint32_t snapshot_version = 1;
constexpr uint32_t timed_version = 2;

uint64_t ReadUnsigned(const Json& value) {
    if (!value.is_number_unsigned()) throw std::invalid_argument("invalid snapshot integer");
    return value.get<uint64_t>();
}

}  // namespace

struct Snapshot::Data {
    struct Native {
        detail::Episode episode;
        detail::BoxState board;
        std::vector<uint8_t> image;
    };

    std::string config_hash, engine, build, state_hash;
    uint64_t tick{};
    detail::Journal history{0};
    std::optional<Native> native;
};

std::string Simulator::StateHash() const {
    const auto& game = run_->game;
    const auto& timers = run_->Timers();
    const auto* scene = std::get_if<classic::Board>(&run_->board);
    const auto* box = std::get_if<detail::BoxBoard>(&run_->board);
    detail::Fingerprint hash;
    hash.Text(config_hash_);
    // Given this build and the recorded input/tick schedule, Box2D's hidden state is derived.
    hash.Integer(run_->journal.hash.Value());
    hash.Integer(game.tokens.rng);
    hash.Integer(game.info.total_physics_ticks);
    hash.Integer(game.info.turn);
    hash.Integer(game.info.physics_ticks);
    hash.Integer(game.info.score);
    hash.Integer(game.score_before);
    hash.Integer(game.tokens.current);
    hash.Integer(game.tokens.next);
    hash.Float(game.drop_x);
    hash.Integer(game.next_entity);
    hash.Integer(timers.cooldown);
    hash.Integer(timers.danger);
    hash.Integer(timers.stable);
    hash.Integer(game.active);
    hash.Integer(game.active_entity);
    hash.Integer(scene && scene->DropReady());
    hash.Integer(game.info.decision_timeout);
    hash.Integer(static_cast<uint64_t>(game.info.termination_reason));
    // Preserve the original byte order. Classic has neither delayed pairs
    // nor Box2D motion fields, so those slots retain their default values.
    hash.Integer(box ? box->State().pending_merges.size() : 0);
    if (box) {
        for (const auto& pair : box->State().pending_merges) {
            hash.Integer(pair.first);
            hash.Integer(pair.second);
            hash.Integer(pair.lower);
            hash.Integer(pair.resolve_tick);
        }
    }
    const detail::BoxEntity defaults{};
    hash.Integer(run_->ObjectCount());
    for (size_t i = 0; i < run_->ObjectCount(); ++i) {
        const auto& state = run_->ObjectAt(i);
        const auto& entity = box ? box->State().entities[i] : defaults;
        hash.Integer(state.id);
        hash.Integer(state.type);
        hash.Float(state.x);
        hash.Float(state.y);
        hash.Float(state.vx);
        hash.Float(state.vy);
        hash.Float(state.angle);
        hash.Float(state.angular_velocity);
        hash.Integer(state.sleeping);
        hash.Integer(state.has_contacted);
        hash.Integer(state.birth_tick);
        hash.Integer(entity.dynamic_tick);
        hash.Integer(entity.pending_drop);
        hash.Float(entity.activation_vx);
        hash.Float(entity.activation_vy);
        hash.Integer(entity.scale_start_tick);
        hash.Integer(entity.scale_end_tick);
        hash.Float(entity.shape_scale);
    }
    return hash.Hex();
}

Snapshot::Snapshot(std::shared_ptr<const Data> data) : data_(std::move(data)) {}

SnapshotMode Snapshot::Mode() const {
    return data_->native ? SnapshotMode::Fast : SnapshotMode::Exact;
}

std::string Snapshot::Serialize() const {
    Json commands = Json::array();
    auto version = snapshot_version;
    for (const auto& command : data_->history.commands) {
        if (command.kind == CommandKind::TimedDrop || command.kind == CommandKind::Wait) version = timed_version;
        Json row = {static_cast<uint64_t>(command.kind), command.tick, command.value};
        if (HasPosition(command.kind)) row.push_back(command.position);
        commands.push_back(std::move(row));
    }
    return Json{{"snapshot_version", version}, {"engine", data_->engine}, {"build", data_->build},
                {"config_hash", data_->config_hash}, {"state_hash", data_->state_hash},
                {"seed", data_->history.seed}, {"tick", data_->tick}, {"commands", std::move(commands)}}.dump();
}

Snapshot Snapshot::Deserialize(std::string_view bytes) {
    try {
        const auto data = std::make_shared<Data>();
        const auto json = Json::parse(bytes);
        const auto version = ReadUnsigned(json.at("snapshot_version"));
        if (version != snapshot_version && version != timed_version) {
            throw std::invalid_argument("incompatible snapshot format version");
        }
        data->config_hash = json.at("config_hash").get<std::string>();
        data->engine = json.at("engine").get<std::string>();
        data->build = json.at("build").get<std::string>();
        data->state_hash = json.at("state_hash").get<std::string>();
        data->history = detail::Journal(ReadUnsigned(json.at("seed")));
        data->tick = ReadUnsigned(json.at("tick"));
        const auto& commands = json.at("commands");
        if (!commands.is_array()) throw std::invalid_argument("invalid snapshot commands");
        bool has_timed_drop = false;
        uint64_t previous_tick = 0;
        for (const auto& row : commands) {
            if (!row.is_array() || row.size() < 3) throw std::invalid_argument("invalid snapshot command");
            const auto code = ReadUnsigned(row[0]);
            if (code > static_cast<uint64_t>(version == timed_version ? CommandKind::Wait : CommandKind::Frame))
                throw std::invalid_argument("invalid snapshot command kind");
            const auto kind = static_cast<CommandKind>(code);
            if (kind == CommandKind::TimedDrop) has_timed_drop = true;
            if (kind == CommandKind::Wait && !has_timed_drop) throw std::invalid_argument("wait without a drop");
            const auto tick = ReadUnsigned(row[1]);
            const auto value = ReadUnsigned(row[2]);
            if (row.size() != (HasPosition(kind) ? 4u : 3u) || tick > data->tick ||
                tick < previous_tick || (kind != CommandKind::Reseed && value > UINT32_MAX)) {
                throw std::invalid_argument("invalid snapshot command range");
            }
            const float position = HasPosition(kind) ? row[3].get<float>() : 0.0f;
            data->history.Record(tick, kind, value, position);
            previous_tick = tick;
        }
        if (version == timed_version && !has_timed_drop)
            throw std::invalid_argument("incompatible snapshot format version for a journal without timed drops");
        return Snapshot(data);
    } catch (const Json::exception& e) {
        throw std::invalid_argument(std::string("invalid snapshot: ") + e.what());
    }
}

Snapshot Simulator::CreateSnapshot(SnapshotMode mode) const {
    auto data = std::make_shared<Snapshot::Data>();
    const auto build = GetBuildInfo();
    data->config_hash = config_hash_;
    data->engine = Engine();
    data->build = build.build;
    data->history = run_->journal;
    data->tick = Info().total_physics_ticks;
    data->state_hash = StateHash();
    // PhysX has no equivalent of Box2D's exact native solver snapshot. Replay
    // the recorded commands instead of copying live SDK pointers.
    if (mode == SnapshotMode::Fast && !config_.IsClassic()) {
        const auto& board = std::get<detail::BoxBoard>(run_->board);
        data->native = Snapshot::Data::Native{run_->game, board.State(), board.Capture()};
    }
    return Snapshot(std::move(data));
}

void Simulator::RestoreSnapshot(const Snapshot& snapshot) {
    const auto& data = *snapshot.data_;
    const auto build = GetBuildInfo();
    if (data.config_hash != config_hash_ || data.engine != Engine() || data.build != build.build) {
        throw std::invalid_argument("incompatible snapshot configuration, engine, or build");
    }

    Simulator restored(config_, false);
    if (data.native) {
        const auto& native = *data.native;
        restored.run_ = std::make_unique<Runtime>(config_, native.episode, data.history, native.board, native.image);
    } else {
        restored.ResetState(data.history.seed);
        const auto advance_to = [&restored](uint64_t tick) {
            if (restored.Info().total_physics_ticks > tick) throw std::invalid_argument("overlapping snapshot frames");
            while (restored.Info().total_physics_ticks < tick) {
                if (!restored.DecisionActive()) throw std::invalid_argument("snapshot tick outside a decision");
                restored.AdvanceTick();
            }
        };
        for (const auto& command : data.history.commands) {
            advance_to(command.tick);
            const auto action = static_cast<uint32_t>(command.value);
            switch (command.kind) {
                case CommandKind::Drop: restored.BeginDecision(action); break;
                case CommandKind::Reseed: restored.ReseedFuture(command.value); break;
                case CommandKind::PositionedDrop: restored.BeginDecisionAtPosition(action, command.position); break;
                case CommandKind::LiveDrop: restored.BeginDesktopDecisionAtPosition(action, command.position); break;
                case CommandKind::Frame: restored.AdvanceFrame(action); break;
                case CommandKind::TimedDrop: restored.BeginTimed(DropAction{action}); break;
                case CommandKind::Wait: restored.BeginTimed(WaitAction{action}); break;
            }
        }
        advance_to(data.tick);
    }
    if (restored.StateHash() != data.state_hash) throw std::runtime_error("snapshot state hash mismatch");
    run_.swap(restored.run_);
}

std::unique_ptr<Simulator> Simulator::Clone(SnapshotMode mode) const {
    auto branch = std::unique_ptr<Simulator>(new Simulator(config_, false));
    branch->RestoreSnapshot(CreateSnapshot(mode));
    return branch;
}

}  // namespace sim
