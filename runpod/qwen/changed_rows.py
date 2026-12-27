"""Join the frozen text-only reading after selection, then stress shared labels."""
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

import error_stability as es


READING = es.HISTORY.parent / "stability" / "Qwen-200step-changed-review.csv"
READING_SHA = "68ee12d1a625ed1c006e5fc0fcd64f0e738edbf0d654fb9932b10ac6d2e9b6cd"


def read(ep, path=READING):
    events = es.events(ep)
    mask = (events["corrected"] | events["regressed"]).any(axis=0)
    expected = set(map(int, ep.row_ids[mask]))
    if len(expected) != 258 or ep.name != "fixed_200_test":
        raise ValueError("Expected 258 fixed-step test IDs")
    reviews = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            i = int(row["row_id"])
            first, alt = row["first_read"], row["alternate"]
            if (i not in expected or i in reviews or first not in es.CLASSES or first == alt
                    or alt not in ("", *es.CLASSES) or not row["topic"].strip()):
                raise ValueError(f"Invalid changed-row reading for {i}")
            reviews[i] = row
    if set(reviews) != expected:
        raise ValueError("Incomplete changed-row review")
    if sha256(path.read_bytes()).hexdigest() != READING_SHA:
        raise ValueError("Frozen text-only reading changed")
    return reviews


def group(y, first, alt):
    if not alt:
        return "single_same" if first == y else "single_different"
    if first == y:
        return "two_first"
    return "two_second" if alt == y else "two_neither"


def curve(swings, net):
    """Exact extrema with at most k changes. A zero option preserves each label."""
    low = sorted(min(0, min(s)) for s in swings)
    high = sorted((max(0, max(s)) for s in swings), reverse=True)
    return [[int(net + a), int(net + b)] for a, b in
            zip(np.cumsum([0] + low), np.cumsum([0] + high))]


def summarize(rows, key):
    counts = {}
    for group_name in sorted({r[key] for r in rows}):
        selected = [r for r in rows if r[key] == group_name]
        counts[group_name] = dict(n=len(selected),
                                  changed=sum(r["original"] != r["first_read"] for r in selected),
                                  **{k: sum(r[k] for r in selected)
                                     for k in ("corrections", "regressions", "net", "net_if_first", "swing")})
    return counts


def check_angle(rows, focus):
    """Post-hoc fragility checks. Treat related coverage as a sensitivity choice."""
    related = [[1066, 1183], [5233, 5293]]
    omit = {i for pair in related for i in pair}
    if not omit <= focus:
        raise ValueError("Review the related coverage sets")
    base = sum(r["net"] for r in rows)
    variant = base + sum(r["swing"] for r in rows if r["row_id"] in focus)
    keep_one = {str(r["row_id"]): variant - r["swing"] for r in rows if r["row_id"] in focus}
    return dict(related=related, keep_one=keep_one,
                drop_related_original=base-sum(r["net"] for r in rows if r["row_id"] in omit),
                drop_related_variant=variant-sum(r["net_if_first"] for r in rows if r["row_id"] in omit))


def stress(ep):
    review = read(ep)
    ev = es.events(ep)
    rows = []
    group_ids = {"single": set(), "all": set(review), "second": set(), "business_angle": set()}
    labels = {}
    options = {key: [] for key in ("any", "reading", "first_only", "single_only")}
    for j, source in enumerate(ep.row_ids):
        i = int(source)
        if i not in review:
            continue
        rec = review[i]
        y, first, alt = es.CLASSES[ep.truth[j]], rec["first_read"], rec["alternate"]
        cohort = group(y, first, alt)
        labels[i] = es.CLASSES.index(first)
        if cohort == "single_different":
            group_ids["single"].add(i)
        if cohort == "two_second":
            group_ids["second"].add(i)
            if (y, first) == ("Sci/Tech", "Business"):
                group_ids["business_angle"].add(i)
        a, m = ep.predictions[:, :, j].T
        diff = np.bincount(m, minlength=4) - np.bincount(a, minlength=4)
        net = int(diff[ep.truth[j]])
        new = int(diff[labels[i]])
        eligible = [labels[i]] + ([es.CLASSES.index(alt)] if alt else [])
        options["any"].append((diff - net).tolist())
        options["reading"].append([int(diff[k]) - net for k in eligible])
        options["first_only"].append([new - net])
        options["single_only"].append([0 if alt else new - net])
        rows.append(dict(row_id=i, original=y, first_read=first, alternate=alt,
                         group=cohort, topic=rec["topic"], corrections=int(ev["corrected"][:, j].sum()),
                         regressions=int(ev["regressed"][:, j].sum()), net=net,
                         net_if_first=new, swing=new-net, **{
                             "net_if_" + name.replace("/", "_"): int(diff[k])
                             for k, name in enumerate(es.CLASSES)}))
    baseline = int(ev["corrected"].sum()) - int(ev["regressed"].sum())
    if baseline != sum(r["net"] for r in rows):
        raise ArithmeticError("Changed rows do not reproduce the paired numerator")
    curves = {k: curve(w, baseline) for k, w in options.items()}
    mask = (ep.predictions[:, 0] != ep.predictions[:, 1]).any(axis=0)
    outside = sorted(set(map(int, ep.row_ids[mask])) - set(review))
    plans = [("single_switch", group_ids["single"], labels),
             ("single_drop", group_ids["single"], None),
             ("all_first", group_ids["all"], labels),
             ("second_to_first", group_ids["second"], labels),
             ("business_angle", group_ids["business_angle"], labels)]
    # Extend the post-hoc 24-row contrast to every dual Business/Sci-Tech reading,
    # regardless of original label, preferred order, predictions or swing.
    dual = {r["row_id"] for r in rows if {r["first_read"], r["alternate"]} == {"Business", "Sci/Tech"}}
    plans.extend([("dual_first", dual, labels),
                  ("dual_business", dual, dict.fromkeys(dual, es.CLASSES.index("Business"))),
                  ("dual_tech", dual, dict.fromkeys(dual, es.CLASSES.index("Sci/Tech")))])
    result = dict(changed_review_sha256=READING_SHA, curves=curves, outside=outside,
                  by_original=summarize(rows, "original"), by_reading=summarize(rows, "group"),
                  focus=check_angle(rows, group_ids["business_angle"]),
                  rows=sorted(rows, key=lambda r: r["row_id"]))
    return plans, result


def export(out, data):
    with (out / "changed.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, lineterminator="\n", fieldnames=list(data["rows"][0]))
        writer.writeheader()
        writer.writerows(data["rows"])
    with (out / "budgets.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["allowed", "max_edits", "min_net", "max_net"])
        for name, series in data["curves"].items():
            for k, (low, high) in enumerate(series):
                writer.writerow([name, k, low, high])
