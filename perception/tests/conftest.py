from pathlib import Path

import pytest
import torch

from perception.adapters.synthetic_mock import SyntheticMockProvider
from perception.contracts import Profile
from perception.data.generator import generate


@pytest.fixture(scope="session", autouse=True)
def threads():
    torch.set_num_threads(3)


@pytest.fixture
def profile():
    return Profile(viewport=(144, 200))


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    dest = tmp_path_factory.mktemp("data") / "mock"
    generate(
        SyntheticMockProvider(Profile(viewport=(144, 200))),
        dest,
        80,
        frames_per_episode=11,
        shard_frames=5,
    )
    return dest


@pytest.fixture
def baseline():
    import yaml

    return yaml.safe_load(
        (
            Path(__file__).resolve().parents[1] / "configs/model_baseline.yaml"
        ).read_text()
    )
