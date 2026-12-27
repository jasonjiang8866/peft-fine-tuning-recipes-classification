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
import zipfile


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

    def test_run02_diagnosis_matches_scored_curves_and_separate_trace(self):
        path = DOCS / "MiniMind-115M-Run02-Diagnosis.html"
        data = embedded_data(path)
        scored = embedded_data(DOCS / "MiniMind-Speedrun-115M-Run02.html")
        profile = embedded_data(DOCS / "MiniMind-115M-Graph.html")
        self.assertEqual(data["target"], scored["summary"]["plan"]["target_ce"])
        self.assertEqual(set(data["series"]), set(scored["curves"]))
        for seed, cells in scored["curves"].items():
            self.assertEqual(set(data["series"][seed]), set(cells))
            for name, rows in cells.items():
                self.assertEqual(data["series"][seed][name],
                                 [[r[1], r[2], r[5], r[4], r[3]] for r in rows])
        for segment in data["segments"]:
            left, right = segment["from_exclusive"] // 20, segment["to"] // 20
            arm = segment["arm"]
            delta, pct = [], []
            for cells in data["series"].values():
                f, g = (cells[k + "-" + arm] for k in ("fixed", "grouped"))
                pct.append(100 * ((g[right][0] - g[left][0]) / (f[right][0] - f[left][0]) - 1))
                delta.extend(50 * ((g[i][0] - g[i-1][0]) - (f[i][0] - f[i-1][0]))
                             for i in range(left + 1, right + 1))
            self.assertAlmostEqual(mean(pct), segment["signed_time_change_pct"])
            self.assertAlmostEqual(mean(delta), segment["delta_ms"])
            self.assertEqual(sum(x > 0 for x in delta), segment["slower"])
        self.assertEqual(set(data["tr"]), set(profile["cells"]))
        for name, trace in data["tr"].items():
            self.assertEqual(trace["step_ns"], profile["cells"][name]["step_ns"])
            self.assertEqual(trace["cuda"]["active_ns"], profile["cells"][name]["active_ns"])
            for phase in trace["phases"]:
                self.assertAlmostEqual(phase["width"], sum(phase[k] for k in (
                    "kernel", "other_device", "launch_only", "copy_api_only", "sync_only", "remaining")))
        self.assertNotRegex(path.read_text(), r"gpu_uuid|pod_id|RUNPOD_API_KEY|GPU-[0-9a-f]{8}|estimated_usd")

    def test_cpu_graph_record_stays_unscored(self):
        data = json.loads((RESULTS / "graph-115m-cpu.json").read_text())
        self.assertEqual((data["stage"], data["status"]), ("cpu-graph-115m", "unscored"))
        self.assertIs(data["cuda_graph_verified"], False)
        self.assertEqual(set(data["cells"]), {"native", "hoisted", "static"})
        self.assertEqual(len({c["final_sha256"] for c in data["cells"].values()}), 1)
        self.assertEqual(sum(c["probes"] for c in data["cells"].values()), 12)
        self.assertEqual(data["max_relative_gradient_error"], 0)
        self.assertEqual(data["max_loss_error"], 0)
        parity = data["full_width"]
        self.assertEqual(parity["parameters"], 115_533_888)
        self.assertEqual(sum(parity["static_micro_targets"]), parity["valid_targets"])
        self.assertEqual(parity["valid_targets"], 3497)
        self.assertEqual(parity["static_ce"], parity["fixed_ce"])
        self.assertTrue(parity["static_gradients_identical"])
        self.assertNotIn("timings", data)
        self.assertNotIn("comparisons", data)

    def test_graph_cpu_download_matches_public_records(self):
        page = DOCS / "MiniMind-115M-Graph.html"
        link = "evidence/MiniMind-115M-Graph-CPU.zip"
        self.assertIn(link, Links(page).local)
        records = {"2026-12-23/graph.json": "graph-115m-cpu-20261223.json",
                   "2026-12-26/graph.json": "graph-115m-cpu.json"}
        hashes = []
        with zipfile.ZipFile(DOCS / link) as z:
            self.assertCountEqual(z.namelist(), [*records, "SHA256SUMS"])
            self.assertFalse(z.comment)
            for item in z.infolist():
                self.assertFalse(item.extra or item.comment)
                self.assertLess(item.file_size, 16_384)
            for name, filename in records.items():
                raw = (RESULTS / filename).read_bytes()
                self.assertEqual(z.read(name), raw)
                hashes.append(f"{sha256(raw).hexdigest()}  {name}\n")
                self.assertNotRegex(raw.lower(), rb"git_sha|gpu_uuid|pod_id|api_key|secret|token|https?://|/home/|/workspace/|@")
                data = json.loads(raw)
                self.assertEqual((data["stage"], data["status"]), ("cpu-graph-115m", "unscored"))
                self.assertIs(data["cuda_graph_verified"], False)
                self.assertFalse({"timings", "comparisons", "score_pct"} & data.keys())
                cells = data["cells"]
                self.assertEqual(set(cells), {"native", "hoisted", "static"})
                self.assertEqual(len({c["final_sha256"] for c in cells.values()}), 1)
                self.assertEqual(len({c["eval_ce"] for c in cells.values()}), 1)
                self.assertIn(f'{cells["native"]["eval_ce"]:.6f}', page.read_text(encoding="utf-8"))
                parity = data["full_width"]
                self.assertEqual(sum(parity["static_micro_targets"]), 3497)
                self.assertEqual(parity["static_ce"], parity["fixed_ce"])
                self.assertIs(parity["static_gradients_identical"], True)
            self.assertEqual(z.read("SHA256SUMS"), "".join(hashes).encode())

    def test_first_graph_cpu_probes_reproduce_errors(self):
        data = json.loads((RESULTS / "graph-115m-cpu-20261223.json").read_bytes())
        self.assertEqual(data["micro_targets"], [[56, 44], [59, 38], [49, 53]])
        probes = data["probe_measurements"]
        self.assertEqual(probes.keys(), data["cells"].keys())
        for mode, rows in probes.items():
            self.assertEqual([p["batch"] for p in rows], [0, 1, 0, 0])
            self.assertEqual(len(rows), data["cells"][mode]["probes"])
            for p in rows:
                self.assertEqual(set(p), {"batch", "native_ce", "candidate_ce", "native_l2", "delta_l2", "parameters"})
                self.assertEqual(p["parameters"], 115_533_888)
                self.assertGreater(p["native_l2"], 0)
                self.assertEqual(p["candidate_ce"], p["native_ce"])
                self.assertEqual(p["delta_l2"], 0)
        self.assertEqual((data["max_loss_error"], data["max_relative_gradient_error"]), (0, 0))

    def test_speedrun_profile_intervals(self):
        page = DOCS / "MiniMind-115M-Graph.html"
        data = embedded_data(page)
        self.assertEqual((data["run"], data["step"], data["valid_targets"]), ("51050174136", 21, 2352))
        self.assertEqual(data["bin_ns"], 5_000_000)
        self.assertEqual(set(data["cells"]), {"fixed-muon", "grouped-muon", "fixed-adamw", "grouped-adamw"})
        for name, cell in data["cells"].items():
            self.assertEqual(cell["targets"], 72_213)
            self.assertEqual(cell["smoke"]["samples"], 16)
            self.assertEqual(cell["positions"], 163_840 if name.startswith("fixed") else 87_616)
            self.assertEqual(sum(cell["bins"]), cell["active_ns"])
            self.assertEqual(cell["active_ns"] + cell["uncovered_ns"], cell["step_ns"])
            self.assertEqual(len(cell["bins"]), (cell["step_ns"] + data["bin_ns"] - 1) // data["bin_ns"])
            for i, n in enumerate(cell["bins"]):
                self.assertTrue(0 <= n <= min(data["bin_ns"], cell["step_ns"] - i * data["bin_ns"]))
        a, b = (data["cells"][k + "-muon"] for k in ("fixed", "grouped"))
        def elapsed(cell):
            return cell["smoke"]["input_forward_backward"] + cell["smoke"]["clip_optimizer"]
        self.assertEqual(round(100 * (1 - elapsed(b) / elapsed(a)), 2), 0.27)
        self.assertEqual(round(100 * (1 - b["positions"] / a["positions"]), 2), 46.52)
        self.assertEqual(a["active_ns"] - b["active_ns"], 47_462_918)
        self.assertEqual(b["uncovered_ns"] - a["uncovered_ns"], 39_507_606)
        self.assertNotRegex(page.read_text(), r"gpu_uuid|pod_id|RUNPOD_API_KEY|GPU-[0-9a-f]{8}")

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
