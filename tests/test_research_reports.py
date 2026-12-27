"""Consistency checks for the public, self-contained HTML snapshots."""

import csv
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import runpy
from statistics import mean, median
import unittest


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RESULTS = ROOT / "experiments/minimind_64m_muon/results"
STABILITY = ROOT / "runpod/qwen/history/stability"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def embedded_data(path):
    text = path.read_text(encoding="utf-8")
    match = re.search(r'<script[^>]*type="application/json"[^>]*>(.*?)</script>', text, re.S)
    return json.loads(match[1])


class Links(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.local = []
        self.assets = []
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        href = attrs.get("href", "")
        if tag == "a" and href and not href.startswith(("#", "https://")):
            self.local.append(href)
        if "src" in attrs or (tag == "link" and attrs.get("rel") == "stylesheet"):
            self.assets.append(attrs.get("src", href))


class ResearchReports(unittest.TestCase):
    def test_offline_navigation(self):
        index = DOCS / "index.html"
        reports = sorted(path.name for path in DOCS.glob("*.html") if path != index)
        self.assertCountEqual(Links(index).local, reports)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for path in DOCS.glob("*.html"):
            links = Links(path)
            self.assertEqual(links.assets, [], path)
            if path != index:
                self.assertIn("index.html", links.local)
                self.assertIn("/" + path.name + ")", readme)
            for link in links.local:
                self.assertTrue((DOCS / link).is_file(), link)

    def test_ag_news_sensitivity_snapshot(self):
        package = ROOT / "experiments/ag_news_sensitivity"
        renderer = runpy.run_path(str(package / "make_report.py"))
        text = (DOCS / "AG-News-Sensitivity.html").read_text(encoding="utf-8")
        self.assertEqual(text, renderer["render"]())
        report = json.loads(re.search(r"^const data=(.+);$", text, re.M)[1])
        self.assertEqual(report["draws"], 20_000)
        self.assertIsNone(report["agreement"])
        self.assertEqual(len(report["scenarios"]), 15)
        persistent = {int(r["row_id"]) for r in read_rows(STABILITY / "Qwen-200step-always-wrong.csv")}
        changed = {int(r["row_id"]) for r in read_rows(package / "run/changed.csv")}
        self.assertEqual({r["row_id"] for r in report["missed"]}, persistent)
        self.assertEqual({r["row_id"] for r in report["changed"]["rows"]}, changed)
        self.assertEqual(len(persistent | changed), 290)
        self.assertEqual(report["cue"]["mask_eligible"]["n"], 2038)
        self.assertEqual(report["cue"]["mask_eligible"]["flips"], 77)
        for row in read_rows(package / "run/sensitivity.csv"):
            scenario = report["scenarios"][row["scenario"]]
            self.assertNotIn("seeds", scenario)
            metric = scenario["metrics"][row["metric"]]
            self.assertEqual(float(row["gap_pp"]), metric["delta_pp"])
            self.assertEqual([float(row["low_pp"]), float(row["high_pp"])], metric["paired_95_pp"])
        self.assertIn("default-src 'none'", text)
        self.assertIn('name="referrer" content="no-referrer"', text)
        for field in ('"reader"', '"body"', '"headline"', '"description"', 'const stories=',
                      'localStorage', 'AG-News-Blind-Review.html', 'AG-News-A.csv', 'AG-News-B.csv'):
            self.assertNotIn(field, text)
        self.assertEqual(set(re.findall(r"https?://[^\"<> ]+", text)), {
            f"https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/pull/{n}"
            for n in (31, 36)
        })

    def test_ag_news_public_files(self):
        package = ROOT / "experiments/ag_news_sensitivity"
        allowed = {"accuracy_shift.csv", "budgets.csv", "changed.csv", "cue_holdout.csv",
                   "cue_variants.csv", "cues.json", "sensitivity.csv", "sensitivity.json"}
        paths = {f"run/{name}" for name in allowed}
        checksums = (package / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        self.assertEqual({line.split("  ")[1] for line in checksums}, paths)
        for line in checksums:
            digest, name = line.split("  ")
            self.assertEqual(sha256((package / name).read_bytes()).hexdigest(), digest)
        self.assertEqual({p.name for p in (package / "run").iterdir()}, allowed)
        self.assertFalse((DOCS / "AG-News-Blind-Review.html").exists())
        for page in DOCS.rglob("*.html"):
            self.assertNotIn("const stories=", page.read_text(encoding="utf-8"), page)
        holdout = read_rows(package / "run/cue_holdout.csv")
        self.assertEqual(len(holdout), 10973)
        self.assertEqual(set(holdout[0]), {"train_row_id", "label", "wire_tag", "original", "masked", "masked_body"})
        self.assertTrue(all(v.isdecimal() for r in holdout for v in r.values()))
        variants = read_rows(package / "run/cue_variants.csv")
        stories = {r["pair"]: r for r in read_rows(STABILITY / "Qwen-cue-pairs.csv")}
        self.assertEqual(len(variants), 64)
        for row in variants:
            story = stories[row["pair"]]
            source = story["source"] + " - " if int(row["source"]) else ""
            self.assertEqual(row["text"], source + story["headline_" + row["angle"]] + " " + story["body"])

    def test_speedrun_w1_snapshot(self):
        report = embedded_data(DOCS / "MiniMind-FA2-W1.html")
        progress = json.loads((RESULTS / "speedrun-115m-progress.json").read_text(encoding="utf-8"))
        self.assertEqual(report["log"], progress)
        review = report["review"]
        self.assertIsNone(review["score_pct"])
        self.assertEqual(review["last_observed_count"], progress["progress"][-1][1])
        self.assertEqual(review["accepted_trajectories"], 0)
        self.assertEqual(len(set(review["missing"])), 42)
        self.assertEqual({(t["s"], t["d"]) for t in report["tiles"]},
                         {(512, 64), (512, 128), (2048, 64), (2048, 128)})
        states = [state for tile in report["tiles"] for state in tile["c"]]
        self.assertEqual(len(states), 216)
        self.assertEqual([states.count(i) for i in (0, 1, 2)], [84, 116, 16])

    def test_speedrun_repeat_from_embedded_curves(self):
        page = DOCS / "MiniMind-Speedrun-115M-Run02.html"
        report = embedded_data(page)
        summary = report["summary"]
        plan = json.loads((RESULTS.parent / "configs/speedrun.json").read_text())
        self.assertEqual(summary["plan"], plan)
        self.assertEqual(summary["status"], "below_goal")
        self.assertEqual(report["run"], 50589440801)
        self.assertEqual(report["artifact_sha256"],
                         "96af4fbaf60feedb4500b4336c730da7d7b586abdd1b0ff04e928fd145c5c3f4")
        for field in ("gpu_uuid", "pod_id", "inventory_run", "estimated_usd", "US$", "RUNPOD_API_KEY"):
            self.assertNotIn(field, page.read_text(encoding="utf-8"))
        csv_rows = read_rows(RESULTS / "speedrun-115m-50589440801.csv")
        table = {(int(r["seed"]), r["cell"]): r for r in csv_rows}
        self.assertEqual(len(table), 16)
        self.assertEqual(len(csv_rows), 16)
        cells = {"fixed-adamw", "fixed-muon", "grouped-adamw", "grouped-muon"}
        self.assertEqual(set(report["smoke"]), cells)
        for cell, rows in report["smoke"].items():
            self.assertEqual([r[0] for r in rows], [0, 20])
            self.assertIsNone(summary["checks"]["cells"][cell]["first_hit"])
            self.assertEqual(rows[-1][3], summary["checks"]["cells"][cell]["last_ce"])
        seeds = [789, 1011, 1213, 1415]
        self.assertEqual([r["seed"] for r in summary["confirmations"]], seeds)
        hits = {}
        for record in summary["confirmations"]:
            seed = record["seed"]
            curves = report["curves"][str(seed)]
            self.assertEqual(set(curves), cells)
            self.assertEqual(len({tuple(r[4] for r in rows) for rows in curves.values()}), 1)
            for cell, rows in curves.items():
                self.assertEqual([r[0] for r in rows], list(range(0, 1201, 20)))
                self.assertTrue(all(r[6] == 117394 for r in rows))
                index = next(i for i, r in enumerate(rows) if r[3] <= plan["target_ce"])
                hit, ref = rows[index], table[seed, cell]
                hits[seed, cell] = hit
                self.assertEqual(hit[:3], [int(ref["first_step"]), float(ref["first_train_s"]),
                                           float(ref["first_wall_s"])])
                self.assertEqual(float(ref["previous_train_s"]), rows[index - 1][1])
                shown = record["cells"][cell]["first_hit"]
                self.assertEqual(hit[:3], [shown["update"], shown["seconds"], shown["wall_s"]])
                self.assertEqual(rows[-1][5], int(ref["positions_at_1200"]))
        self.assertEqual(len(summary["comparisons"]), 5)
        for comparison in summary["comparisons"].values():
            def savings(clock):
                return [100 * (1 - hits[s, comparison["candidate"]][clock] /
                               hits[s, comparison["baseline"]][clock]) for s in seeds]
            signed = savings(1)
            self.assertEqual(signed, [pair["saving_pct"] for pair in comparison["pairs"]])
            self.assertAlmostEqual(mean(signed), comparison["signed_mean_pct"])
            self.assertAlmostEqual(mean(max(0, v) for v in signed), comparison["score_pct"])
            self.assertAlmostEqual(mean(savings(2)), comparison["wall_mean_pct"])
        self.assertAlmostEqual(summary["comparisons"]["overall"]["score_pct"], 47.89449, places=5)
        self.assertLess(summary["comparisons"]["layout_muon"]["signed_mean_pct"], 0)

    def test_minimind_primary_crossings(self):
        comparison = embedded_data(DOCS / "MiniMind-115M-4090.html")
        prior = embedded_data(DOCS / "MiniMind-64M-Muon-4090.html")
        extended = next(data for data in prior if data["run"] == "49336913046")
        curves = {str(pair["seed"]): pair["curves"] for pair in extended["pairs"]}
        self.assertEqual(curves, comparison["64M"]["tracks"])
        index = (DOCS / "index.html").read_text(encoding="utf-8")
        for model in ("64M", "115M"):
            data = comparison[model]
            target = data["audit"]["targets"]["1000"]
            rows = read_rows(RESULTS / f"{model.lower()}-{data['billing']['run']}.csv")
            expected = [(str(seed), arm) for seed in data["seeds"] for arm in ("adamw", "muon")]
            self.assertCountEqual([(r["seed"], r["arm"]) for r in rows], expected)
            for row in rows:
                track = data["tracks"][row["seed"]][row["arm"]]
                hit = next(point for point in track if point[3] <= target["loss"])
                self.assertEqual(hit[:3], [int(row["update"]), float(row["training_s"]),
                                            float(row["end_to_end_s"])])
            saving = median(float(r["pair_saving_pct"]) for r in rows)
            self.assertAlmostEqual(saving, target["median_pct"]["train"])
            self.assertIn(f"{saving:.2f}%", index)

    def test_ag_news_public_review(self):
        text = (DOCS / "AG-News-32.html").read_text(encoding="utf-8")
        self.assertNotIn('lang="en"', text)
        rows = read_rows(STABILITY / "Qwen-200step-always-wrong.csv")
        by_id = {r["row_id"]: r for r in rows}
        cases = re.findall(r'<article [^>]*data-id="(\d+)"[^>]*data-y="([^"]+)"[^>]*>(.*?)</article>', text, re.S)
        self.assertCountEqual([case[0] for case in cases], by_id.keys())
        for row_id, label, case in cases:
            expected = by_id[row_id]
            self.assertEqual(label, expected["true_class"])
            self.assertIn(f'test.csv#L{int(row_id) + 1}"', case)
            # The first grid shows the 200-step predictions, the second a timed control.
            primary = case.split('<div class="seedbox time">')[0]
            cells = re.findall(r'class="cell c(\d)" title="种子 (\d+) ', primary)
            seeds = expected["seeds"].split("|")
            votes = [(vote, seed) for arm in ("adamw", "muon")
                     for vote, seed in zip(expected[arm + "_predictions"].split("|"), seeds)]
            self.assertEqual(cells, votes, row_id)
