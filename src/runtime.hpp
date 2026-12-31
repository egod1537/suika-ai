#pragma once

#include "box_board.hpp"
#include "classic_board.hpp"

#include <variant>

namespace sim {

// One board per episode. Its reference to game remains valid across a
// snapshot restore because Simulator swaps the entire owning pointer.
struct Simulator::Runtime {
    using Board = std::variant<classic::Board, detail::BoxBoard>;

    Runtime(const SimulatorConfig& config, uint64_t seed)
        : game(config, seed), journal(seed),
          board(config.IsClassic()
              ? Board(std::in_place_type<classic::Board>, config, game, classic::World::Create(config))
              : Board(std::in_place_type<detail::BoxBoard>, config, game,
                      std::make_unique<detail::PhysicsWorld>(config))) {}

    Runtime(const SimulatorConfig& config, const detail::Episode& episode, const detail::Journal& history,
            const detail::BoxState& saved, const std::vector<uint8_t>& image)
        : game(episode), journal(history),
          board(std::in_place_type<detail::BoxBoard>, config, game,
                std::make_unique<detail::PhysicsWorld>(image)) {
        std::get<detail::BoxBoard>(board).Restore(saved);
    }

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    size_t ObjectCount() const {
        if (auto* scene = std::get_if<classic::Board>(&board)) return scene->Objects().size();
        return std::get<detail::BoxBoard>(board).State().entities.size();
    }

    const ObjectState& ObjectAt(size_t index) const {
        if (auto* scene = std::get_if<classic::Board>(&board)) return scene->Objects()[index];
        return std::get<detail::BoxBoard>(board).State().entities[index].state;
    }

    const detail::BoardTimers& Timers() const {
        if (auto* scene = std::get_if<classic::Board>(&board)) return scene->Timers();
        return std::get<detail::BoxBoard>(board).State().timers;
    }

    detail::Episode game;
    detail::Journal journal;
    Board board;
};

}  // namespace sim
