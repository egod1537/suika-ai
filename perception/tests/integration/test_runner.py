from pathlib import Path

import pytest
import torch
import yaml

from perception.training.checkpoint import inference_model, load_run
from perception.training.evaluate import evaluate_file
from perception.training.train import train


def test_train_resume_and_export(dataset, tmp_path):
    base = Path(__file__).resolve().parents[2] / "configs"
    config = yaml.safe_load((base / "train_mock_smoke.yaml").read_text())
    output = tmp_path / "run"
    config.update(
        model=str(base / "model_baseline.yaml"),
        dataset=str(dataset),
        output=str(output),
        size=[36, 52],
        epochs=1,
        preflight_steps=8,
    )
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config))
    result = train(path, stop_after=2)
    assert result["step"] == 2
    partial = load_run(output / "latest.pt")
    assert partial["optimizer"]["state"] and partial["scheduler"]["last_epoch"] == 2
    result = train(path, resume=output / "latest.pt")
    assert result["status"] == "finished" and result["step"] > 2
    full = load_run(output / "latest.pt")
    assert any(
        not torch.equal(v, partial["model"][k]) for k, v in full["model"].items()
    )
    model, p, state = inference_model(output / "best.weights.pt", "cpu")
    assert state["identity"]["schema"] == "1" and p.types == 8
    score = evaluate_file(
        output / "best.weights.pt", dataset, "test", "cpu", base / "evaluation.yaml"
    )
    assert score["source"] == "mock" and score["metrics"][1]["frames"] == 8
    config["lr"] *= 2
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="conflict"):
        train(path, resume=output / "latest.pt")
