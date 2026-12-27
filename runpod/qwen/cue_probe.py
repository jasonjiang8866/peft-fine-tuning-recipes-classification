"""Matched validation contrasts for a fixed lexical comparator, CPU only."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

import error_stability as es
import label_audit as audit


PAIRS = es.HISTORY.parent / "stability" / "Qwen-cue-pairs.csv"
WIRE = r"(?:AP|AFP|Reuters|Canadian Press|FT\.com|NewsFactor|PC World|USATODAY\.com)"
SUFFIX = re.compile(r"\s*\(" + WIRE + r"\)\s*$", re.I)
PREFIX = re.compile(r"^\s*" + WIRE + r"\s+[-–—]\s+", re.I)
DATELINE = re.compile(r"\s*\(" + WIRE + r"\)\s*[-–—]\s+", re.I)


def mask(title, body):
    """Only remove explicit wire markers. Keep places and in-text mentions."""
    title = SUFFIX.sub("", title)
    body = PREFIX.sub("", body)
    match = DATELINE.search(body)
    if match and match.start() <= 40 and not re.search(r"[a-z]", body[:match.start()]):
        body = (body[:match.start()] + " " + body[match.end():]).lstrip()
    return title, body


def variants(path=PAIRS):
    result = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for angle in ("a", "b"):
                title = row["headline_" + angle]
                for source in (False, True):
                    text = (row["source"] + " - " if source else "") + title + " " + row["body"]
                    result.append(dict(pair=row["pair"], family=row["family"], angle=angle,
                                       source=int(source), text=text))
    if len(result) != 64 or len({r["pair"] for r in result}) != 16:
        raise ValueError("Expected 16 distinct pairs")
    return result


def transitions(before, after, truth):
    a, b, y = map(np.asarray, (before, after, truth))
    if not (a.shape == b.shape == y.shape) or a.ndim != 1 or not len(y):
        raise ValueError("Expected aligned predictions")
    result = dict(n=len(y), flips=int((a != b).sum()),
                  fixes=int(((a != y) & (b == y)).sum()), losses=int(((a == y) & (b != y)).sum()))
    for key, pred in (("before", a), ("after", b)):
        table = np.bincount(y * 4 + pred, minlength=16).reshape(4, 4)
        scores = es.score_tables(table)
        result[key] = {k: float(scores[j]) for j, (_, k) in enumerate(es.METRICS[:3])}
    return result


def probe(folder, out):
    import sklearn

    train = audit.read_news(folder, "train")
    validation = next(e for e in es.endpoints(es.load()) if e.name == "fixed_200_validation")
    chosen, held = audit.lexical_split(train, validation.row_ids)

    def key(i):
        return tuple(audit.tokens(" ".join(train[i][1:])))

    excluded = {key(i) for i in np.concatenate((chosen, validation.row_ids))}
    ids = [int(i) for i in held if key(i) not in excluded]
    if len(chosen) != 8192 or len(held) != 10976 or set(ids) & set(chosen) or set(ids) & set(validation.row_ids):
        raise ValueError("Holdout mismatch")
    vectorizer, model = audit.fit_lexical(train, chosen)

    def predict(text):
        return model.predict(vectorizer.transform(text))

    original = [train[i] for i in ids]
    truth = np.array([r[0] for r in original])
    masked = [(y, *mask(t, d)) for y, t, d in original]
    eligible = np.array([a != b for a, b in zip(original, masked)])
    full = predict(map(audit.lexical_text, original))
    clean = predict(map(audit.lexical_text, masked))
    body = predict(audit.lexical_text((y, "", d)) for y, t, d in masked)
    results = dict(fit=len(chosen), held=len(held), removed=len(held)-len(ids),
                   train_sha256=audit.CSV_SHA256["train"], classes=es.CLASSES,
                   sklearn=sklearn.__version__, numpy=np.__version__,
                   mask_all=transitions(full, clean, truth),
                   mask_eligible=transitions(full[eligible], clean[eligible], truth[eligible]),
                   remove_title=transitions(clean, body, truth))
    out.mkdir(exist_ok=True, parents=True)
    with (out / "cue_holdout.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["train_row_id", "label", "wire_tag", "original", "masked", "masked_body"])
        w.writerows(zip(ids, truth, eligible.astype(int), full, clean, body))
    cases = variants()
    predicted = predict(r["text"] for r in cases)
    with (out / "cue_variants.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=[*cases[0], "prediction"])
        w.writeheader()
        for r, label in zip(cases, predicted):
            w.writerow(dict(r, prediction=es.CLASSES[label]))
    for family in ("executive", "policy"):
        matrix = predicted[[r["family"] == family for r in cases]].reshape(8, 2, 2)
        results[family] = dict(headline_flips=[int((matrix[:, 0, i] != matrix[:, 1, i]).sum()) for i in (0, 1)],
                               source_flips=[int((matrix[:, j, 0] != matrix[:, j, 1]).sum()) for j in (0, 1)],
                               labels=matrix.tolist())
    (out / "cues.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ag-news", type=Path, required=True, help="Folder with unmodified train.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    probe(args.ag_news, args.out)
