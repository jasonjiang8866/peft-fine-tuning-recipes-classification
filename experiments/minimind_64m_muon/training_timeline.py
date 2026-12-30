"""One extra, unscored update after a Speedrun check. Replay needs only Python."""
import hashlib
import json
from pathlib import Path
import re
import tempfile

PREFIX = "minimind/"
DEVICE = ("kernel", "h2d", "copy", "memset")
HOST = ("launch", "sync", "copy_api")


def category(event):
    cat, name = event.get("cat"), event.get("name", "")
    if cat == "kernel":
        return "kernel"
    if cat == "gpu_memset":
        return "memset"
    if cat == "gpu_memcpy":
        return "h2d" if "htod" in name.lower() else "copy"
    if cat == "cuda_runtime":
        if name.startswith("cudaLaunch"):
            return "launch"
        if name.startswith("cudaMemcpy"):
            return "copy_api"
        if "Synchronize" in name:
            return "sync"


def compact(events):
    """Whitelist relative intervals, dropping names, arguments, paths and identifiers."""
    spans = [e for e in events if e.get("ph") == "X"]
    def tag(e):
        return e.get("cat") == "user_annotation" and e["name"].startswith(PREFIX)
    windows = [e for e in spans if tag(e) and e["name"] == PREFIX + "step"]
    if len(windows) != 1:
        raise ValueError("Expected one annotated update")
    step = windows[0]
    start, width = step["ts"], round(step["dur"] * 1000)
    phases = {}
    intervals = {key: [] for key in DEVICE + HOST}
    for e in spans:
        key = category(e)
        if not key and not tag(e):
            continue
        lo = round((e["ts"] - start) * 1000)
        hi = lo + round(e["dur"] * 1000)
        if key:
            # Profiler setup and shutdown can emit events outside our bracket.
            lo, hi = max(0, lo), min(width, hi)
            if hi > lo:
                intervals[key].append([lo, hi])
        elif e is not step:
            name = e["name"][len(PREFIX):]
            if name in phases:
                raise ValueError("Duplicate phase annotation")
            phases[name] = [lo, hi]
    return dict(step_ns=width, phases_ns=phases, events_ns=intervals)


def union(spans):
    """Union on a common clock, including concurrent CUDA streams exactly once."""
    merged = []
    for lo, hi in sorted(spans):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(hi, merged[-1][1])
        else:
            merged.append([lo, hi])
    return merged


def duration(spans):
    return sum(hi - lo for lo, hi in union(spans))


def analyze(trace, arm, device):
    """Recompute phase spans, API blocking and observed device coverage."""
    width, phases, events = (trace[k] for k in ("step_ns", "phases_ns", "events_ns"))
    order = ["prepare", "accumulate", "clip"] + (["muon"] if arm == "muon" else []) + ["adamw", "drain"]
    if (set(trace) != {"step_ns", "phases_ns", "events_ns"} or type(width) is not int or width <= 0
            or set(phases) != set(order) or set(events) != set(DEVICE + HOST)):
        raise ValueError("Incomplete profiler trace")
    for spans in [list(phases.values()), *events.values()]:
        if not isinstance(spans, list) or not all(
                isinstance(s, list) and len(s) == 2 and all(type(t) is int for t in s)
                and 0 <= s[0] < s[1] <= width for s in spans):
            raise ValueError("Invalid relative interval")
    if any(phases[a][1] > phases[b][0] for a, b in zip(order, order[1:])):
        raise ValueError("Overlapping or reordered host phases")
    out = dict(step_ns=width, host_phase_ns={k: phases[k][1] - phases[k][0] for k in order}, cuda=None)
    if device == "cpu":
        if any(events.values()):
            raise ValueError("CPU trace contains CUDA events")
        return out
    if device != "cuda" or not all(events[k] for k in ("kernel", "h2d", "launch")):
        raise ValueError("CUDA profiling requires real kernel, H2D and launch events")
    active = union([span for key in DEVICE for span in events[key]])
    busy = duration(active)
    gaps = [b[0] - a[1] for a, b in zip(active, active[1:])]
    def overlap(lo, hi):
        return sum(max(0, min(hi, end) - max(lo, start)) for start, end in active)
    # Long CUDA API calls can overlap device work. Count only the portion
    # of each category's union outside the union of device activity.
    def uncovered_api(key):
        api = union(events[key])
        return duration(active + api) - busy

    out["cuda"] = dict(
        counts={k: len(v) for k, v in events.items()},
        union_ns={k: duration(v) for k, v in events.items()},
        uncovered_during_runtime_ns={k: uncovered_api(k) for k in HOST},
        active_ns=busy, uncovered_ns=width - busy, interior_gap_ns=sum(gaps),
        largest_interior_gap_ns=max(gaps, default=0),
        uncovered_during_host_phase_ns={k: hi - lo - overlap(lo, hi) for k, (lo, hi) in phases.items()})
    return out


def capture(device, update):
    """Keep profiler dependencies and raw Kineto data local to the training process."""
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    activities = [ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(ProfilerActivity.CUDA)
        torch.cuda.synchronize()
    with profile(activities=activities, record_shapes=False, with_stack=False) as prof:
        def region(name):
            return record_function(PREFIX + name)
        with region("step"):
            valid, positions = update(region)
            with region("drain"):
                if device == "cuda":
                    torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "step.json"
        prof.export_chrome_trace(str(path))
        trace = compact(json.loads(path.read_bytes())["traceEvents"])
    return valid, positions, trace


def replay(folder, runs):
    """Verify each sidecar and cross-check the profiled batch across all four cells."""
    cells, orders, targets, slots, steps = {}, set(), set(), {}, set()
    if set(runs) != {f"{layout}-{arm}" for layout in ("fixed", "grouped") for arm in ("adamw", "muon")}:
        raise ValueError("Expected four profile cells")
    for cell, (meta, _) in runs.items():
        raw = (folder / cell / "timeline.json").read_bytes()
        if (hashlib.sha256(raw).hexdigest() != meta["timeline_sha256"]
                or meta["code_hashes"]["training_timeline.py"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
            raise ValueError("Unverified timeline or profiler source")
        data = json.loads(raw)
        layout, arm = cell.split("-")
        limit = meta["batch"] * meta["sequence_length"]
        pos, valid = data["input_positions"], data["valid_targets"]
        if (set(data) != {"cell", "step", "order_sha256", "valid_targets", "input_positions", "trace"}
                or data["cell"] != cell or type(data["step"]) is not int or data["step"] != meta["updates"] + 1
                or type(pos) is not int or type(valid) is not int or valid < meta["batch"]
                or not valid + meta["batch"] <= pos <= limit or (layout == "fixed" and pos != limit)
                or pos % (meta["microbatch"] * 8) or slots.setdefault(layout, pos) != pos
                or not re.fullmatch("[a-f0-9]{64}", data["order_sha256"])):
            raise ValueError("Profile batch or step mismatch")
        orders.add(data["order_sha256"])
        steps.add(data["step"])
        targets.add(valid)
        cells[cell] = dict(input_positions=pos, **analyze(data["trace"], arm, meta["device"]))
    if len(orders) != 1 or len(targets) != 1 or len(steps) != 1:
        raise ValueError("Different profile inputs across cells")
    return dict(step=steps.pop(), valid_targets=targets.pop(), cells=cells)
