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


def test_failed_save_preserves_previous(tmp_path):
    from perception.training.checkpoint import save

    path = tmp_path / "latest.pt"
    for step in [1, 2]:
        save(
            path, dict(identity={"schema": "2"}, step=step, model={"x": torch.ones(3)})
        )
    with pytest.raises(FloatingPointError):
        save(
            path,
            dict(
                identity={"schema": "2"},
                step=3,
                model={"x": torch.tensor(float("nan"))},
            ),
        )
    assert load_run(path)["step"] == 2
    assert load_run(tmp_path / "previous.pt")["step"] == 1


def test_bitwise_step_resume(dataset, tmp_path):
    base = Path(__file__).resolve().parents[2] / "configs"
    cfg = yaml.safe_load((base / "train_mock_smoke.yaml").read_text())
    cfg.update(
        model=str(base / "model_baseline.yaml"),
        dataset=str(dataset),
        size=[36, 52],
        epochs=1,
        preflight_steps=8,
        batch=2,
        accumulate=2,
        augment=True,
    )
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(cfg))
    a, b = tmp_path / "a", tmp_path / "b"
    full = train(path, output_override=a)
    train(path, stop_after=2, output_override=b)
    after = train(path, resume=b / "latest.pt", output_override=b)
    x, y = load_run(a / "latest.pt"), load_run(b / "latest.pt")
    assert full["step"] == after["step"] and x["scheduler"] == y["scheduler"]
    for key, w in x["model"].items():
        torch.testing.assert_close(w, y["model"][key], rtol=0, atol=0)
