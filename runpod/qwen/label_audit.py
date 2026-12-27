"""Offline checks for the post-hoc AG News review. Never edit the frozen labels."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import re

import numpy as np

import error_stability as es


REVIEW = es.HISTORY.parent / "stability" / "Qwen-200step-review.csv"
GROUPS = ("label_question", "boundary", "model_probe")
CSV_SHA256 = {
    "train": "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e",
    "test": "521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699",
}


def read_review(fixed, path=REVIEW):
    """Validate the ID join without depending on CSV order."""
    missed = (fixed.predictions != fixed.truth).all(axis=(0, 1))
    expected = {int(i): es.CLASSES[y] for i, y in zip(fixed.row_ids[missed], fixed.truth[missed])}
    result = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            i = int(row["row_id"])
            if i in result or expected.get(i) != row["true_class"]:
                raise ValueError(f"Duplicate ID, unexpected row or incorrect label at {i}")
            if (row["review"] not in GROUPS or row["confidence"] not in ("high", "medium")
                    or row["first_read"] not in es.CLASSES or row["linear_svc"] not in es.CLASSES
                    or row["alternate"] not in ("", *es.CLASSES) or not row["rationale"].strip()):
                raise ValueError(f"Invalid review at {i}")
            result[i] = row
    if set(result) != set(expected):
        raise ValueError("Incomplete persistent-error review")
    return result


def accuracy_bounds(predictions, truth, variable):
    """Exact net-correct bounds for one shared label per selected row.

    Each row independently selects a single class for both arms and all seeds.
    Contributions are additive for mean accuracy across equal-size pairs.
    """
    adamw, muon = predictions.transpose(1, 0, 2)
    unchanged = ~variable
    base = int((muon[:, unchanged] == truth[unchanged]).sum()
               - (adamw[:, unchanged] == truth[unchanged]).sum())
    contributions = np.array([
        (muon[:, variable] == c).sum(axis=0) - (adamw[:, variable] == c).sum(axis=0)
        for c in range(len(es.CLASSES))
    ])
    return [base + int(contributions.min(axis=0).sum()),
            base + int(contributions.max(axis=0).sum())]


def summarize(fixed, timed, review):
    """Use only fixed-step errors to select rows. Look up timed predictions by ID."""
    ids = [int(i) for i in fixed.row_ids]
    mixed = [i for j, i in enumerate(ids) if i in review and np.unique(fixed.predictions[:, :, j]).size > 1]
    hits = []
    for j, i in enumerate(timed.row_ids):
        if int(i) in review:
            for k, arm in np.argwhere(timed.predictions[:, :, j] == timed.truth[j]):
                hits.append((int(i), es.ARMS[arm], timed.seeds[k]))
    questions = {i for i, r in review.items() if r["review"] == "label_question"}
    subsets = {
        "original": set(),
        "high_questions": {i for i in questions if review[i]["confidence"] == "high"},
        "all_questions": questions,
        "all_reviewed": set(review),
    }
    bounds = {}
    n = len(ids) * len(fixed.seeds)
    for name, selected in subsets.items():
        variable = np.array([i in selected for i in ids])
        net = accuracy_bounds(fixed.predictions, fixed.truth, variable)
        bounds[name] = dict(rows=len(selected), net_correct=net, accuracy_gap_pp=[100 * v / n for v in net])
    return dict(
        by_class={label: {group: sum(r["review"] == group and r["true_class"] == label
                                     for r in review.values()) for group in GROUPS}
                  for label in es.CLASSES},
        single_first_read=sum(not r["alternate"] for r in review.values()),
        mixed_predictions=sorted(mixed),
        linear_svc_hits=sum(r["linear_svc"] == r["true_class"] for r in review.values()),
        separate_180s_hits=sorted(hits),
        paired_events=n, shared_label_bounds=bounds,
    )


def read_news(folder, split):
    path = folder / (split + ".csv")
    if hashlib.sha256(path.read_bytes()).hexdigest() != CSV_SHA256[split]:
        raise ValueError(f"AG News {split} checksum mismatch")
    with path.open(encoding="utf-8", newline="") as handle:
        return [(int(y) - 1, t, d) for y, t, d in csv.reader(handle, skipinitialspace=True)]


def decode(text):
    return html.unescape(re.sub(r"(?<!&)#(\d+);", r"&#\1;", text))


def tokens(text):
    return re.findall("[a-z0-9]+", decode(text).casefold())


def check_sources(folder, endpoints, review):
    """Optional offline replay against the original two CSV files."""
    data = {s: read_news(folder, s) for s in ("train", "test")}
    train, test = data["train"], data["test"]
    for split, ep in (("train", endpoints["fixed_200_validation"]), ("test", endpoints["fixed_200_test"])):
        if any(data[split][i][0] != y for i, y in zip(ep.row_ids, ep.truth)):
            raise ValueError(f"Label mismatch in {split}")
        for row in review.values():
            for ref in filter(None, row[split + "_refs"].split("|")):
                index, label = ref.split(":")
                i = int(index)
                if not 0 <= i < len(data[split]) or es.CLASSES[data[split][i][0]] != label:
                    raise ValueError(f"Bad reference in {split} at {ref}")
    for i, j in ((5431, 86575), (6682, 104568), (6973, 109445)):
        if test[i][2] != train[j][2]:
            raise ValueError(f"Different descriptions at test {i} and train {j}")
    if any(tokens(test[5935][k]) != tokens(train[93762][k]) for k in (1, 2)):
        raise ValueError("Different normalized fields for the poetry story")
    desktop_title = tokens(test[4359][1])
    if {y for y, title, _ in train if tokens(title) == desktop_title} != {0, 2, 3}:
        raise ValueError("Unexpected class set for desktop search")
    return train, test


def lexical_split(train, validation_ids):
    """Recover the original fitting pool and the rest of the train holdout."""
    def split(labels, per_class):
        # AG News has equal class sizes and both requested splits divide exactly.
        rng = np.random.default_rng(42)
        left, right = [], []
        for c in range(len(es.CLASSES)):
            indices = rng.permutation(np.flatnonzero(labels == c))
            left.extend(indices[:per_class])
            right.extend(indices[per_class:])
        return rng.permutation(left), rng.permutation(right)

    labels = np.array([row[0] for row in train])
    pool, holdout = split(labels, 27_000)
    chosen = np.random.default_rng(42).permutation(pool)[:8192]
    val, _ = split(labels[holdout], 256)
    validation = holdout[np.random.default_rng(42).permutation(val)]
    if not np.array_equal(validation, validation_ids):
        raise ValueError("Unexpected validation order")

    return chosen, np.setdiff1d(holdout, validation)


def lexical_text(row):
    return decode(row[1] + " " + row[2]).replace("\\", " ")


def fit_lexical(train, chosen):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC

    labels = np.array([row[0] for row in train])
    vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2)
    features = vectorizer.fit_transform(lexical_text(train[i]) for i in chosen)
    model = LinearSVC(C=1.0, random_state=42).fit(features, labels[chosen])
    return vectorizer, model


def replay_lexical(train, test, endpoints, review):
    """Fit one fixed lexical comparator on the reconstructed candidate pool."""
    from sklearn.metrics import f1_score

    chosen, _ = lexical_split(train, endpoints["fixed_200_validation"].row_ids)
    vectorizer, model = fit_lexical(train, chosen)
    fixed = endpoints["fixed_200_test"]
    predicted = model.predict(vectorizer.transform(lexical_text(test[i]) for i in fixed.row_ids))
    for i, y in zip(fixed.row_ids, predicted):
        if i in review and review[i]["linear_svc"] != es.CLASSES[y]:
            raise ValueError(f"LinearSVC prediction mismatch at {i}")
    return dict(correct=int((fixed.truth == predicted).sum()),
                accuracy=float((fixed.truth == predicted).mean()),
                macro_f1=float(f1_score(fixed.truth, predicted, average="macro")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ag-news", type=Path, help="Directory with the original train.csv and test.csv")
    parser.add_argument("--linear-svc", action="store_true", help="Also run the scikit-learn comparator")
    args = parser.parse_args()
    if args.linear_svc and not args.ag_news:
        parser.error("--linear-svc requires --ag-news")
    endpoints = {ep.name: ep for ep in es.endpoints(es.load())}
    fixed = endpoints["fixed_200_test"]
    review = read_review(fixed)
    result = summarize(fixed, endpoints["separate_180s_test"], review)
    if args.ag_news:
        train, test = check_sources(args.ag_news, endpoints, review)
        if args.linear_svc:
            result["linear_svc"] = replay_lexical(train, test, endpoints, review)
        result["source_checks"] = "passed"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
