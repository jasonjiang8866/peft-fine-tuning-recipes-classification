"""Reconstruct the timed-out 115M attempt from a redacted progress log.

The observations count files on a worker. They contain no validation measurements.
This reader never accepts partial results into the benchmark.
"""
import json
from statistics import median

import speedrun


SOURCE = speedrun.HERE / "results/speedrun-115m-progress.json"
FIELDS = {
    "stage", "outcome", "work_limit_s", "cleanup_reserve_s", "poll_guard_s",
    "progress", "timeout_ms", "allocation_elapsed_ms", "successive_absent_reads",
    "experiment_files", "administrative_files",
}


def audit(data):
    if (set(data) != FIELDS or data["stage"] != speedrun.FULL
            or data["outcome"] != "work_window_expired"):
        raise ValueError("Expected the redacted full-stage timeout record")
    numbers = FIELDS - {"stage", "outcome", "progress"}
    if any(type(data[k]) is not int or data[k] < 0 for k in numbers):
        raise ValueError("Invalid counter or elapsed time")
    if data["administrative_files"] != 3 or data["experiment_files"] != 0:
        raise ValueError("Check actual evidence separately if any experiment files were returned")
    if data["successive_absent_reads"] < 2:
        raise ValueError("Cleanup was not verified")
    work, reserve, guard = (data[k] for k in ("work_limit_s", "cleanup_reserve_s", "poll_guard_s"))
    stop, end = data["timeout_ms"], data["allocation_elapsed_ms"]
    if ((work, reserve, guard) != (5100, 300, 30)
            or not (work - guard) * 1000 <= stop <= end <= (work + reserve) * 1000):
        raise ValueError("Inconsistent stop or cleanup time")

    markers = data["progress"]
    previous = 0
    for entry in markers:
        if (not isinstance(entry, list) or len(entry) != 3
                or type(entry[1]) is not int or type(entry[2]) is not int
                or not previous < entry[2] < stop):
            raise ValueError("Invalid progress marker")
        previous = entry[2]
    if [e[:2] for e in markers[:2]] != [["dependencies", 0], ["prepare", 0]]:
        raise ValueError("Unexpected startup markers")
    offsets = []
    for n, (stage, count, elapsed) in enumerate(markers[2:]):
        if stage != speedrun.FULL or count != n:
            raise ValueError("Missing, repeated or out-of-order count")
        offsets.append(elapsed)

    paths = speedrun.paths(speedrun.FULL)
    smoke = len(speedrun.paths(speedrun.SMOKE))
    last = len(offsets) - 1
    if not smoke < last < len(paths):
        raise ValueError("Expected a partial confirmation stage")
    # Polling deltas include startup, training, validation and controller jitter.
    # The counter does not identify a validated optimizer result.
    gaps = [b - a for a, b in zip(offsets[smoke:], offsets[smoke + 1:])]
    confirmed_plan = len(paths) - smoke
    expected = ["manifest.json", "speedrun.json"]
    expected.extend(f"{path}/{name}" for path in paths for name in ("run.json", "eval.jsonl"))
    return {
        "outcome": data["outcome"],
        "score_pct": None,
        "planned_trajectories": len(paths),
        "last_observed_count": last,
        "smoke_markers": smoke,
        "confirmation_markers": len(gaps),
        "accepted_trajectories": 0,
        "missing": expected,
        "setup_and_smoke_s": offsets[smoke] / 1000,
        "remaining_poll_window_s": work - guard - offsets[smoke] / 1000,
        "gap_min_s": min(gaps) / 1000,
        "gap_median_s": median(gaps) / 1000,
        "gap_max_s": max(gaps) / 1000,
        "last_marker_s": offsets[-1] / 1000,
        "timeout_s": stop / 1000,
        "allocation_s": end / 1000,
        "required_mean_gap_s": ((work - guard) * 1000 - offsets[smoke]) / 1000 / confirmed_plan,
        "scenario_minutes_before_cleanup": {
            label: (offsets[smoke] + confirmed_plan * value) / 60000
            for label, value in (("fastest_observed", min(gaps)), ("median_observed", median(gaps)))
        },
    }


def replay():
    return audit(json.loads(SOURCE.read_text(encoding="utf-8")))


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
