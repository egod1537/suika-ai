import re

from .contracts import metric

UNITS = dict(
    cpu="host %",
    cpu_one_core="% of one core",
    load_1m="load",
    load_5m="load",
    load_15m="load",
    pressure="state",
    swap="bytes",
    swap_delta="bytes",
    disk="bytes",
    disk_read="bytes",
    disk_write="bytes",
    ram_total="bytes",
    ram_available="bytes",
    rss_tree="bytes",
    own_rss="bytes",
    max_rss="bytes",
    driver_allocated_memory="bytes",
    current_allocated_memory="bytes",
    gpu_load="%",
    temperature="C",
    elapsed="s",
    eta="s",
    nodes_s="nodes/s",
    physics_ticks_s="ticks/s",
    samples_s="samples/s",
    windows_s="windows/s",
    episodes_s="episodes/s",
    frames_s="frames/s",
    simulations_s="simulations/s",
    seconds="s",
    samples_per_second="samples/s",
    bytes_window="bytes/window",
)
PRESSURE = {1: "normal", 2: "warning", 4: "critical"}


def metrics(values):
    out = {}
    for k, v in values.items():
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,62}", k):
            continue
        if type(v) not in (float, int, bool) and v is not None:
            continue
        unit = UNITS.get(
            k,
            "ms"
            if k.endswith("_ms")
            else "ratio"
            if k in ("f1", "recall", "precision")
            or k.endswith(("_rate", "_accuracy", "_f1", "_recall"))
            else "value",
        )
        out[k] = metric(v, unit)
        if len(out) >= 96:
            break
    return out


def system(s, start):
    vals = {
        k: s.get(k)
        for k in (
            "cpu",
            "disk",
            "swap",
            "disk_read",
            "disk_write",
            "ram_total",
            "ram_available",
        )
    }
    vals["swap_delta"] = (
        s["swap"] - start if "swap" in s and start is not None else None
    )
    return metrics(vals) | dict(
        pressure=metric(PRESSURE.get(s.get("pressure"), "unknown"), "state"),
        gpu_load=metric(None, "%", "no approved GPU utilization counter"),
        temperature=metric(None, "C", "sensor unavailable"),
        io_wait=metric(None, "%", "no macOS CPU iowait counter"),
    )


def redact(line):
    if re.search(
        r"pass(?:word|wd)|token[\s=:]|api[ _-]?key|credential|authorization|bearer\s|cookie|private key|secret|eyJ[\w-]+\.|(?:ssh-rsa|ssh-ed25519)|://[^ /]+:[^ /]+@|(?:[?&](?:key|auth)=)",
        line,
        re.I,
    ):
        return "[redacted]"
    return re.sub(r"/Users/[^ /]+", "~", re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", line))[
        :1500
    ]


def tail(path, cursor=0, limit=100, *, last=False):
    if path.is_symlink() or not path.is_file():
        return dict(cursor=0, lines=[])
    with path.open("rb") as f:
        end = f.seek(0, 2)
        start = max(0, end - 65536) if last else min(max(0, cursor), end)
        f.seek(start)
        if start:
            f.seek(start - 1)
            if f.read(1) != b"\n":
                f.readline(65536)
        out = []
        while f.tell() < end and (last or len(out) < limit):
            data = f.readline(65536)
            if not data:
                break
            out.append(redact(data.decode("utf8", "replace").rstrip()))
            if f.tell() - start >= 65536:
                break
        return dict(cursor=f.tell(), lines=out[-limit:])
