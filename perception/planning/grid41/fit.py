"""Fit the paired students on public training features only. No test I/O."""

import argparse
import copy
import math
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.state import seed_for

from .actor import Ranker, Student, load
from .dataset import DEPTHS, FIT, code_hash, dataset, parents
from .design import DATA, plan, read


def objective(outputs, data, depth, hp):
    """Hard deep choice and its soft beam distribution plus first-ply auxiliaries."""
    logits, shallow, risk = outputs
    action = data[f"a{depth}"]
    raw = data["one"]
    t = hp["temperature"]
    mixture = hp["teacher_mix"]
    q = F.softmax(data[f"q{depth}"] / t, dim=-1)
    hard = F.cross_entropy(logits, action)
    soft = F.cross_entropy(logits, q)
    first = F.cross_entropy(shallow, F.softmax(raw / t, dim=-1))
    unsafe = (raw < -1e5).float()
    error = F.binary_cross_entropy_with_logits(
        risk, unsafe, pos_weight=risk.new_tensor(hp["terminal_weight"])
    )
    return (
        (1 - mixture) * hard
        + mixture * soft
        + hp["first_weight"] * first
        + hp["safety_weight"] * error
    )


def select(data, index, order, depth):
    if index not in range(3) or depth not in DEPTHS:
        raise ValueError("unknown teacher or parent")
    x = data["x"].index_select(0, order)
    if x.shape[1:] != (41, 53):
        raise ValueError("bad public features")
    return torch.cat([x[:, :, :50], x[:, :, 50 + index : 51 + index]], -1), {
        k: data[k].index_select(0, order) for k in ("one", f"a{depth}", f"q{depth}")
    }


def train_epoch(model, optimizer, data, depth, index, hp, permutation):
    model.train()
    count = len(data["x"])
    loss = 0.0
    for order in permutation.split(hp["batch"]):
        x, y = select(data, index, order, depth)
        optimizer.zero_grad(set_to_none=True)
        current = objective(model(x), y, depth, hp)
        current.backward()
        nn.utils.clip_grad_norm_(
            model.parameters(), hp["clip"], error_if_nonfinite=True
        )
        optimizer.step()
        loss += float(current.detach()) * len(order)
    return loss / count


@torch.inference_mode()
def validate(model, data, depth, index):
    model.eval()
    size = len(data["x"])
    loss = top1 = top3 = 0
    for order in torch.arange(size).split(192):
        x, y = select(data, index, order, depth)
        z = model(x)[0]
        a = y[f"a{depth}"]
        loss += float(F.cross_entropy(z, a, reduction="sum"))
        top1 += int((z.argmax(1) == a).sum())
        top3 += int((z.topk(3, dim=1).indices == a[:, None]).any(1).sum())
    if not math.isfinite(loss):
        raise ValueError("non-finite validation loss")
    return {"n": size, "loss": loss / size, "top1": top1 / size, "top3": top3 / size}


def save(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.part")
    torch.save(obj, tmp)
    tmp.replace(path)


def fit(folder, training, validation, base, depth, index, signature):
    hp = read(FIT)
    seed = plan()["init"][index]["s"]
    tag = f"d{depth}-{seed}"
    area = folder / "students" / tag
    area.mkdir(parents=True, exist_ok=True)
    state = area / "latest.pt"
    final = area / "policy.pt"
    info = area / "selection.json"
    meta = {"id": tag, "seed": seed, "depth": depth, "signature": signature}
    if info.exists():
        old = read(info)
        if old["meta"] != meta or digest(final) != old["sha256"]:
            raise ValueError("different completed fit")
        return old
    torch.manual_seed(seed_for(hp["seed_domain"], seed))
    model = Ranker()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"]
    )
    history = []
    best = None
    if state.exists():
        raw = torch.load(state, map_location="cpu", weights_only=True)
        if raw["meta"] != meta:
            raise ValueError("resume signature mismatch")
        history, best = raw["history"], raw["best"]
        model.load_state_dict(raw["model"])
        optimizer.load_state_dict(raw["optimizer"])
    for e in range(len(history), hp["epochs"]):
        t = time.perf_counter()
        ratio = 0.5 + 0.5 * math.cos(math.pi * e / (hp["epochs"] - 1))
        lr = hp["end_lr"] + (hp["lr"] - hp["end_lr"]) * ratio
        for group in optimizer.param_groups:
            group["lr"] = lr
        order = torch.randperm(
            len(training["x"]),
            generator=torch.Generator().manual_seed(
                seed_for(hp["seed_domain"], seed, e)
            ),
        )
        avg = train_epoch(model, optimizer, training, depth, index, hp, order)
        val = validate(model, validation, depth, index)
        if best is None or val["loss"] < best["loss"]:
            best = {
                "loss": val["loss"],
                "epoch": e + 1,
                "model": copy.deepcopy(model.state_dict()),
            }
        elapsed = time.perf_counter() - t
        record = {"epoch": e + 1, "objective": avg, "lr": lr, "seconds": elapsed, **val}
        history.append(record)
        save(
            state,
            {
                "meta": meta,
                "history": history,
                "model": model.state_dict(),
                "best": best,
                "optimizer": optimizer.state_dict(),
            },
        )
        print(
            tag,
            e + 1,
            hp["epochs"],
            round(avg, 5),
            round(val["loss"], 5),
            round(val["top1"], 4),
            round(elapsed, 1),
            flush=True,
        )
    model.load_state_dict(best["model"])
    chosen = validate(model, validation, depth, index)
    if (
        chosen["loss"] != best["loss"]
        or best["epoch"] != min(history, key=lambda r: r["loss"])["epoch"]
    ):
        raise ValueError("selection did not replay")
    student = Student(base, model.eval())
    metadata = meta | {
        "epoch": best["epoch"],
        "validation": chosen,
        "training_rows": len(training["x"]),
    }
    save(final, student.payload(metadata))
    sha = digest(final)
    exported, pin = load(final, sha)
    if pin != metadata or any(
        not torch.equal(w, exported.state_dict()[k])
        for k, w in student.state_dict().items()
    ):
        raise ValueError("different exported student")
    out = {
        "meta": meta,
        "sha256": sha,
        "epoch": best["epoch"],
        "history": history,
        "validation": chosen,
    }
    write_json(info, out)
    return out


def manifest(folder):
    return {
        "collection": digest(folder / "public-features/collection.json"),
        "plan": digest_obj(plan()),
        "fit": digest_obj(read(FIT)),
        "code": code_hash(),
        "trainer": digest_obj(Path(__file__).read_text(encoding="utf8")),
        "torch": str(torch.__version__),
        "threads": 1,
    }


def train(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    provenance = manifest(folder)
    sig = digest_obj(provenance)
    training = dataset(folder, "train")
    validation = dataset(folder, "validation")
    bases = parents()
    selected = []
    for i, base in enumerate(bases.values()):
        for depth in DEPTHS:
            chosen = fit(folder, training, validation, base, depth, i, sig)
            selected.append({k: v for k, v in chosen.items() if k != "history"})
    selection = {"inputs": provenance, "policies": selected}
    file = folder / "students/frozen.json"
    if file.exists() and read(file) != selection:
        raise ValueError("frozen set changed")
    if not file.exists():
        write_json(file, selection)
    print("frozen", len(selected), digest(file), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=DATA)
    train(ap.parse_args().folder)
