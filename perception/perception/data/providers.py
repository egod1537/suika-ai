from typing import Iterable, Protocol

from ..contracts import Profile, Snapshot


class EpisodeProvider(Protocol):
    profile: Profile
    source: str

    def episodes(
        self, count: int, frames_per_episode: int
    ) -> Iterable[Iterable[Snapshot]]: ...
