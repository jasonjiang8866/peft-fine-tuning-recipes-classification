"""Check whether a matched 200-step batch fits on the allocated RTX 4090."""
import math
from statistics import median


# Run 46126970962, seed 42. Medians of uninterrupted smoke steps 3 through 8.
REFERENCE_MS = {"adamw": 1142, "muon": 1196}
PROBE_STEP = 8
# Seconds per 200-step arm including loading and evaluation, rounded from
# the four reference seeds. Add five minutes per batch for suite/process setup.
ARM_SECONDS = {"adamw": 390, "muon": 410}


def smoke_speed(mode, rows):
    window = rows[2:PROBE_STEP]
    if (len(window) != PROBE_STEP - 2 or any(
            type(r["step"]) is not int or r["step"] != i or type(r["ms"]) not in (float, int)
            or not math.isfinite(r["ms"]) or r["ms"] <= 0 for i, r in enumerate(window, 3))):
        raise ValueError("Missing or invalid smoke timings for steps 3–8")
    observed = median(r["ms"] for r in window)
    limit = 1.5 * REFERENCE_MS[mode]
    return {"mode": mode, "median_ms": observed, "limit_ms": limit, "passed": observed <= limit}


def work_window(medians, pairs, now, deadline, *, second_evaluation=False):
    if not math.isfinite(deadline) or not math.isfinite(now):
        raise ValueError("Invalid matched-batch deadline")
    if (type(pairs) is not int or pairs < 1 or set(medians) != set(REFERENCE_MS)
            or any(type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0 for ms in medians.values())):
        raise ValueError("Expected a positive step time for both optimizers and at least one pair")
    # An additional 1,024-row validation pass took ~83 s on the reference host.
    extra = 90 if second_evaluation else 0
    required = 300 + pairs * sum((ARM_SECONDS[m] + extra) * medians[m] / REFERENCE_MS[m] for m in ARM_SECONDS)
    return {"checked_at": now, "estimated_work_seconds": required, "work_deadline": deadline,
            "passed": now + required <= deadline}
