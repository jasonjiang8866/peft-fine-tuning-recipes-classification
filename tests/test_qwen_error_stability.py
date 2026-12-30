"""CPU-only checks for the paired PR #31 diagnostics. Never import a trainer."""
import csv
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "runpod/qwen"), *sys.path]):
        import blind_review as blind
        import changed_rows
        import cue_probe as cues
        import label_sensitivity as sensitivity
        import error_stability as es
        import label_audit as audit
        import stability_charts as charts


@unittest.skipIf(np is None, "NumPy CPU tests")
class IntegrityTests(unittest.TestCase):
    def test_pinned_input_and_wrong_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.json"
            path.write_bytes(es.HISTORY.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "checksum"):
                es.load(path)

    def test_invalid_manifests_and_protocol_leaks(self):
        for case in ("duplicate ID", "wrong order", "duplicate seed", "missing arm",
                     "bad digit", "short", "timed test", "steps", "wrong allocation"):
            data = es.load()
            ids = data["examples"]["test"]["row_ids"]
            pair = data["runs"][0]["pairs"][0]
            if case == "duplicate ID":
                ids[0] = ids[1]
            elif case == "wrong order":
                ids[0], ids[1] = ids[1], ids[0]
            elif case == "duplicate seed":
                pair["seed"] = 43
            elif case == "missing arm":
                del pair["muon"]
            elif case == "bad digit":
                pair["adamw"]["test"] = "4" * 1024
            elif case == "short":
                pair["muon"]["validation"] = "1" * 1023
            elif case == "timed test":
                data["runs"][4]["pairs"][0]["muon"]["timed_test"] = "2" * 1024
            elif case == "steps":
                pair["adamw"]["steps"] = 199
            else:
                data["runs"].reverse()
            with self.subTest(case=case), self.assertRaises(ValueError):
                es.endpoints(data)

    def test_timed_snapshot_uses_its_own_fields(self):
        data = es.load()
        eps = es.endpoints(data)
        self.assertEqual([e.predictions.size for e in eps], [34816, 34816, 8192, 8192, 8192])
        self.assertEqual(eps[0].groups, (3, 3, 3, 4, 4))
        self.assertEqual(eps[1].seeds, tuple(range(42, 59)))
        self.assertEqual(eps[2].seeds, (55, 56, 57, 58))
        self.assertEqual(eps[2].steps[0], (168, 154))
        self.assertEqual(eps[4].steps[0], (164, 153))
        self.assertEqual(eps[1].steps[-1], (200, 200))
        self.assertNotIn("snapshot_180s_test", {e.name for e in eps})
        src = data["runs"][4]["pairs"][0]["muon"]
        self.assertEqual("".join(map(str, eps[2].predictions[0, 1])), src["timed_validation"])


@unittest.skipIf(np is None, "NumPy CPU tests")
class SyntheticTests(unittest.TestCase):
    def toy(self):
        # ID 9 switches direction. ID 11 is always wrong but the wrong labels differ.
        return es.Endpoint("toy", "test", np.array([9, 10, 11, 12]), np.arange(4),
                           np.array([[[2, 1, 1, 1], [0, 1, 3, 3]],
                                     [[0, 1, 1, 1], [2, 1, 3, 3]]]),
                           (42, 43), (7, 7), ((200, 200),) * 2)

    def test_correctness_and_label_disagreement_are_different(self):
        ep = self.toy()
        a, b, c, d = es.samples(ep, es.events(ep))
        self.assertEqual((a["corrected"], a["regressed"], a["net_correct"]), (1, 1, 0))
        self.assertTrue(a["both_directions"])
        self.assertEqual(a["adamw_change_probability"], 1)
        self.assertTrue(b["all_correct"])
        self.assertTrue(c["all_wrong"])
        self.assertEqual((c["different_wrong"], c["corrected"], c["regressed"]), (2, 0, 0))
        self.assertEqual((d["net_lo"], d["net_hi"], d["delta_error_pp"]), (2, 2, -100))

    def test_exact_row_bootstrap_against_exhaustive_enumeration(self):
        z = np.array([1, 1, -1, 0, -1])
        space = [sum(z[i] for i in (*a, *b))
                 for a in itertools.product(range(2), repeat=2)
                 for b in itertools.product(range(2, 5), repeat=3)]
        expected = np.quantile(space, [.025, .975], method="inverted_cdf")
        np.testing.assert_array_equal(es.paired_row_interval(z, (2, 3)), expected)
        self.assertEqual(es.paired_row_interval(np.array([1, 1, -1, -1]), (2, 2)), [0, 0])
        with self.assertRaises(ValueError):
            es.paired_row_interval(z, (3,))

    def test_score_definitions_zero_denominator_and_seed_mean(self):
        cm = np.array([[2, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
        score = es.score_tables(cm)
        np.testing.assert_allclose(score[:3], [.6, 8/15, 1/3])
        np.testing.assert_allclose(score[-4:], [2/3, 2/3, 0, 0])
        ep = self.toy()
        tables, scores, summary, _ = es.inference(ep, np.random.default_rng(2), 50)
        self.assertNotAlmostEqual(scores[:, 0, 1].mean(), es.score_tables(tables[:, 0].sum(0))[1])
        self.assertAlmostEqual(summary["overall"]["weighted_f1"]["adamw"], scores[:, 0, 1].mean())

    def test_stratification_and_shared_draws(self):
        ep = es.endpoints(es.load())[1]
        rows, seeds = es.resample_weights(np.random.default_rng(41), 63, ep.truth, ep.groups)
        for c in range(4):
            mask = ep.truth == c
            np.testing.assert_array_equal(rows[:, mask].sum(1), mask.sum())
        start = 0
        for g in ep.groups:
            np.testing.assert_array_equal(seeds[:, start:start + g].sum(1), g)
            start += g
        ep.predictions[:, 1] = ep.predictions[:, 0]
        _, _, stats, _ = es.inference(ep, np.random.default_rng(42), 127)
        for group in stats.values():
            for rec in group.values():
                for key in ("paired_95_pp", "seeds_only_95_pp", "rows_only_95_pp"):
                    if key in rec:
                        self.assertEqual(rec[key], [0, 0])
                self.assertEqual(rec["delta_pp"], 0)

    def test_swap_arms_reverses_intervals(self):
        ep = es.endpoints(es.load())[1]
        before = es.inference(ep, np.random.default_rng(2), 128)[2]
        ep.predictions[:] = ep.predictions[:, ::-1].copy()
        after = es.inference(ep, np.random.default_rng(2), 128)[2]
        for g, group in before.items():
            for k, stats in group.items():
                self.assertAlmostEqual(stats["delta_pp"], -after[g][k]["delta_pp"])
                for interval in ("paired_95_pp", "rows_only_95_pp", "seeds_only_95_pp"):
                    if interval in stats:
                        np.testing.assert_allclose(stats[interval], -np.array(after[g][k][interval])[::-1],
                                                   atol=1e-12)


@unittest.skipIf(np is None, "NumPy CPU tests")
class HistoricalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary, cls.csv = es.analyze(es.load())
        cls.eps = cls.summary["endpoints"]
        cls.test_ep = cls.eps["fixed_200_test"]

    def test_event_and_unique_row_regressions(self):
        counts = self.test_ep["counts"]
        expected = {
            "overall": (451, 376, 207, 172, 121, 32, 29),
            "World": (102, 77, 46, 35, 26, 16, 14),
            "Sports": (20, 19, 12, 9, 4, 0, 0),
            "Business": (131, 165, 64, 66, 44, 12, 11),
            "Sci/Tech": (198, 115, 85, 62, 47, 4, 4),
        }
        for name, values in expected.items():
            self.assertEqual(tuple(counts[name][k] for k in (
                "corrected", "regressed", "rows_corrected", "rows_regressed",
                "rows_both_directions", "all_wrong", "all_wrong_same")), values)
        self.assertEqual([counts["overall"][k] for k in (
            "all_correct", "rows_either", "rows_net_positive", "rows_net_negative",
            "rows_net_tied", "different_wrong")], [721, 258, 135, 96, 793, 64])
        self.assertEqual([counts["Business"][m + "_fp"] for m in es.ARMS], [665, 587])
        self.assertEqual(self.eps["fixed_200_validation"]["counts"]["overall"]["all_wrong"], 13)

    def test_20000_draw_intervals_and_pr31_f1_parity(self):
        expected = {
            "fixed_200_validation": (.695557, .030346, 1.381373),
            "fixed_200_test": (.425525, -.142243, 1.030000),
            "snapshot_180s_validation": (.656660, -.974154, 2.192319),
            "separate_180s_validation": (.141019, -1.175090, 1.521126),
            "separate_180s_test": (.229215, -1.030779, 1.524496),
        }
        self.assertEqual(self.summary["draws"], 20_000)
        for ep, values in expected.items():
            z = self.eps[ep]["metrics"]["overall"]["weighted_f1"]
            np.testing.assert_allclose([z["delta_pp"], *z["paired_95_pp"]], values, atol=1e-6)
        scores = self.test_ep["metrics"]
        acc = scores["overall"]["accuracy"]
        np.testing.assert_allclose(acc["paired_95_pp"], [-.1436121324, 1.0397518382])
        self.assertAlmostEqual(acc["delta_pp"], 100 * 75 / 17408)
        self.assertEqual((acc["wins"], acc["ties"], acc["losses"]), (10, 2, 5))
        self.assertEqual(scores["overall"]["weighted_f1"]["wins"], 11)
        self.assertAlmostEqual(scores["Business"]["recall"]["delta_pp"], -100 * 34 / (17 * 251))
        self.assertAlmostEqual(scores["Business"]["f1"]["delta_pp"], .29966355)
        self.assertAlmostEqual(scores["Sci/Tech"]["recall"]["delta_pp"], 100 * 83 / (17 * 249))
        self.assertAlmostEqual(scores["overall"]["change_probability"]["delta_pp"], -.896139706)

    def test_all_endpoints_conserve_rows_predictions_and_contributions(self):
        self.assertEqual(self.summary["predictions"], 94208)
        self.assertEqual(len(self.csv["samples"]), 5120)
        for endpoint, report in self.eps.items():
            counts, metrics = report["counts"], report["metrics"]["overall"]
            rows = [row for row in self.csv["samples"] if row["endpoint"] == endpoint]
            self.assertEqual(len(set(r["row_id"] for r in rows)), 1024)
            self.assertEqual(sum(r["pairs"] * 2 for r in rows), report["predictions"])
            for mode in es.ARMS:
                hist = counts["overall"][mode + "_histogram"]
                self.assertEqual(sum(hist), 1024)
                self.assertEqual(sum(i * n for i, n in enumerate(hist)),
                                 sum(r[mode + "_errors"] for r in rows))
            for metric in ("accuracy", "weighted_f1"):
                self.assertAlmostEqual(sum(counts[c][metric + "_contribution_pp"] for c in es.CLASSES),
                                       metrics[metric]["delta_pp"])
            self.assertEqual(sum(r["events"] for r in self.csv["transitions"]
                                 if r["endpoint"] == endpoint), 1024 * len(report["seeds"]))
            for row in rows:
                self.assertEqual(row["adamw_errors"] - row["muon_errors"],
                                 row["corrected"] - row["regressed"])

    def test_flip_probability_matches_exhaustive_seed_pairs(self):
        ep = es.endpoints(es.load())[1]
        for j, arm in enumerate(es.ARMS):
            correct = ep.predictions[:, j] == ep.truth
            observed = [np.mean(correct[a] != correct[b])
                        for a, b in itertools.combinations(range(len(ep.seeds)), 2)]
            self.assertAlmostEqual(np.mean(observed),
                                   self.test_ep["metrics"]["overall"]["change_probability"][arm])

    def test_same_run_stability_and_pair_accounting(self):
        z = {r["scope"]: r for r in self.csv["seed_stability"]
             if r["endpoint"] == "fixed_200_test" and r["group"] == "overall"}
        self.assertEqual([z[k]["seed_combinations"] for k in ("all", "within", "across")],
                         [136, 21, 115])
        self.assertAlmostEqual(z["within"]["delta_pp"], -.84635416667)
        for mode in es.ARMS:
            weighted = sum(z[k][mode] * z[k]["seed_combinations"] for k in ("within", "across"))
            self.assertAlmostEqual(z["all"][mode], weighted / 136)
        deltas = [val["delta_pp"] for key, val in z.items() if key.isnumeric()]
        self.assertEqual((sum(x < 0 for x in deltas), sum(x == 0 for x in deltas)), (4, 1))

    def test_seed_lists_and_persistent_destinations(self):
        r = self.csv["Qwen-200step-always-wrong"]
        self.assertEqual(len(r), 32)
        self.assertEqual(len({z["row_id"] for z in r}), 32)
        self.assertEqual(sum(z["true_class"] == "Business" and
                             z["adamw_Sci_Tech"] == z["muon_Sci_Tech"] == 17 for z in r), 10)
        for row in self.csv["samples"]:
            pairs = zip(row["seeds"].split("|"), row["adamw_predictions"].split("|"),
                        row["muon_predictions"].split("|"), strict=True)
            y = str(row["label"])
            a, m = [], []
            for seed, x1, x2 in pairs:
                if x1 != y == x2:
                    a.append(seed)
                if x1 == y != x2:
                    m.append(seed)
            self.assertEqual("|".join(a), row["corrected_seeds"])
            self.assertEqual("|".join(m), row["regressed_seeds"])

    def test_charts_and_embedded_data(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            es.write(out, self.summary, self.csv)
            charts.render(out)
            files = list((out / "figures").glob("*.svg"))
            self.assertEqual(len(files), 11)
            for path in files:
                self.assertTrue(ElementTree.parse(path).getroot().tag.endswith("svg"))
            page = (out / "Qwen-Error-Stability.html").read_text(encoding="utf-8")
            self.assertNotIn("<script src=", page)
            data = json.loads(page.split('id="records">')[1].split("</script>")[0])
            self.assertEqual(sum(len(d["rows"]) for d in data.values()), 5120)
            test = data["fixed_200_test"]["rows"]
            self.assertEqual(sum(r[2] == r[3] == 17 for r in test), 32)
            self.assertEqual(sum(r[4] - r[5] for r in test), 75)

    def test_checked_in_evidence_matches_replay(self):
        pinned = es.HISTORY.parent / "stability"
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            es.write(out, self.summary, self.csv)
            charts.render(out)
            for rel in ("Qwen-200step-always-wrong.csv", "figures/test_events.svg", "figures/test_overall.svg"):
                path = Path(rel)
                self.assertEqual((pinned / path.name).read_text(encoding="utf-8"),
                                 (out / path).read_text(encoding="utf-8"))

    def test_report_rejects_smoke_intervals_and_reordered_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            es.write(out, dict(self.summary, draws=64), self.csv)
            with self.assertRaisesRegex(ValueError, "default draw count"):
                charts.render(out)
            rows = list(self.csv["samples"])
            rows[0] = dict(rows[0], seeds="43|42")
            es.write_csv(out / "samples.csv", rows)
            with self.assertRaisesRegex(ValueError, "seed order"):
                charts.compact(out, self.summary)

    def test_round_trip_export(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            es.write(out, self.summary, self.csv)
            self.assertEqual(json.loads((out / "summary.json").read_text()), self.summary)
            for name, original in self.csv.items():
                with (out / (name + ".csv")).open(newline="") as handle:
                    self.assertEqual(len(list(csv.DictReader(handle))), len(original))


@unittest.skipIf(np is None, "NumPy CPU tests")
class LabelAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        eps = {ep.name: ep for ep in es.endpoints(es.load())}
        cls.fixed = eps["fixed_200_test"]
        cls.timed = eps["separate_180s_test"]
        cls.review = audit.read_review(cls.fixed)

    def test_qualitative_review_and_separate_time_hits(self):
        summary = audit.summarize(self.fixed, self.timed, self.review)
        self.assertEqual(len(self.review), 32)
        self.assertEqual(summary["single_first_read"], 19)
        self.assertEqual(summary["linear_svc_hits"], 7)
        self.assertEqual(summary["mixed_predictions"], [5597, 6185, 6756])
        self.assertEqual(summary["separate_180s_hits"], [(4773, "adamw", 52), (5935, "muon", 53)])
        counts = summary["by_class"]
        self.assertEqual([[counts[c][g] for g in audit.GROUPS] for c in es.CLASSES],
                         [[12, 3, 1], [0, 0, 0], [2, 9, 1], [1, 3, 0]])
        self.assertEqual(sorted(i for i, r in self.review.items() if r["review"] == "model_probe"),
                         [6185, 6682])
        self.assertEqual(summary["paired_events"], 17408)
        self.assertEqual({k: (v["rows"], v["net_correct"]) for k, v in summary["shared_label_bounds"].items()},
                         {"original": (0, [75, 75]), "high_questions": (12, [75, 75]),
                          "all_questions": (15, [72, 78]), "all_reviewed": (32, [71, 79])})

    def test_shared_labels_against_direct_enumeration(self):
        # One label per row, shared across both arms and seeds, including the original.
        truth = np.array([0, 0, 1, 2])
        predictions = np.array([[[1, 2, 1, 3], [2, 2, 0, 2]],
                                [[2, 2, 3, 3], [1, 1, 3, 2]]])
        mask = np.array([True, True, True, False])
        nets = []
        for labels in itertools.product(range(4), repeat=3):
            y = truth.copy()
            y[mask] = labels
            a, m = (predictions == y).sum(axis=(0, 2))
            nets.append(m - a)
        self.assertEqual(audit.accuracy_bounds(predictions, truth, mask), [min(nets), max(nets)])
        np.testing.assert_array_equal(truth, [0, 0, 1, 2])

    def test_review_is_keyed_and_rejects_drift(self):
        lines = audit.REVIEW.read_text(encoding="utf-8").splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.csv"
            path.write_text("\n".join([lines[0], *reversed(lines[1:])]), encoding="utf-8")
            self.assertEqual(audit.read_review(self.fixed, path), self.review)
            wrong_label = lines.copy()
            wrong_label[1] = wrong_label[1].replace("," + lines[1].split(",")[1] + ",", ",Sports,", 1)
            for bad in (lines[:-1], lines + [lines[-1]], wrong_label):
                path.write_text("\n".join(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    audit.read_review(self.fixed, path)

    def test_news_checksum_and_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "train.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                audit.read_news(Path(tmp), "train")
        self.assertEqual(audit.tokens(r"Poet #39;s WORK\in space."), audit.tokens("poet's work in SPACE"))


@unittest.skipIf(np is None, "NumPy CPU tests")
class SensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ep = next(e for e in es.endpoints(es.load()) if e.name == "fixed_200_test")
        cls.report = sensitivity.replay(19)
        cls.s = cls.report["scenarios"]
        cls.c = cls.report["changed"]

    def test_review_sets_and_accuracy(self):
        self.assertEqual(self.report["agreement"], None)
        self.assertEqual([(r["n"], len(r.get("changed_ids", [])), r["corrections"]-r["regressions"])
                          for r in self.s.values()],
                         [(1024, 0, 75), (1012, 0, 75), (1024, 12, 75), (1009, 0, 75),
                          (1024, 15, 72), (992, 0, 75), (1024, 26, 72), (1024, 32, 55),
                          (992, 0, 62), (1024, 94, -33), (1024, 55, -14), (1024, 24, -5),
                          (1024, 25, -3), (1024, 35, 25), (1024, 8, 80)])
        left, right = [set(self.s[k]["selected_ids"]) for k in ("drop_persistent32", "all_first")]
        self.assertEqual(len(left | right), 290)
        self.assertEqual(len(right), 258)
        self.assertEqual(self.c["outside"], [1946, 4169, 4273, 5597, 6185, 6756])
        self.assertEqual([self.c["by_original"][k]["net"] for k in es.CLASSES], [25, 1, -34, 83])

    def test_shift_shares_rows_seeds_and_reference(self):
        for r in self.s.values():
            if "changed_ids" in r:
                expected = r["metrics"]["accuracy"]["delta_pp"] - self.s["official"]["metrics"]["accuracy"]["delta_pp"]
                self.assertAlmostEqual(r["accuracy_shift"]["shift_pp"], expected)
        # Equal totals on 5597 mask different seeds. Reweight a seed within
        # allocation 45-47, and the two otherwise tied labelings separate.
        groups, first = sensitivity.cohorts(self.ep)
        high = sensitivity.scenario(self.ep, groups["high12"], first)
        weights = np.ones((2, 17), dtype=int)
        weights[:, 3:6] = [[3, 0, 0], [0, 3, 0]]
        relative = sensitivity.accuracy_shift(self.ep, high, (np.ones((2, 1024), dtype=int), weights))
        self.assertEqual(relative["shift_pp"], 0)
        np.testing.assert_allclose(relative["paired_95_pp"],
                                   np.quantile([-200/17408, 100/17408], [.025, .975]))
        ident = (np.ones((3, 1024), dtype=int), np.ones((3, 17), dtype=int))
        revised = sensitivity.scenario(self.ep, groups["persistent32"], first)
        shift = sensitivity.accuracy_shift(self.ep, revised, ident)
        np.testing.assert_allclose(shift["paired_95_pp"], [-300/17408, -300/17408])
        with self.assertRaises(ValueError):
            sensitivity.accuracy_shift(self.ep, sensitivity.scenario(self.ep, groups["high12"]), ident)

    def test_per_seed_confusions_against_direct_counts(self):
        first = dict(sensitivity.cohorts(self.ep)[1])
        first.update({r["row_id"]: es.CLASSES.index(r["first_read"]) for r in self.c["rows"]})
        for name, r in self.s.items():
            y = self.ep.truth.copy()
            for j, i in enumerate(self.ep.row_ids):
                if i in r.get("changed_ids", []):
                    y[j] = {"dual_business": 2, "dual_tech": 3}.get(name, first[i])
            keep = ~np.isin(self.ep.row_ids, r.get("selected_ids", []) if r["n"] != 1024 else [])
            support = np.bincount(y[keep], minlength=4)
            self.assertEqual(support.tolist(), r["support"])
            for j, seed in enumerate(r["seeds"]):
                for arm in (0, 1):
                    pred = self.ep.predictions[j, arm, keep]
                    cm = np.bincount(y[keep] * 4 + pred, minlength=16).reshape(4, 4)
                    self.assertEqual(cm.tolist(), seed["confusion"][arm])
                    f1 = 2 * cm.diagonal() / (cm.sum(0) + support)
                    self.assertAlmostEqual(seed["accuracy"][arm], np.mean(y[keep] == pred))
                    self.assertAlmostEqual(seed["macro_f1"][arm], f1.mean())
                    self.assertAlmostEqual(seed["weighted_f1"][arm], np.average(f1, weights=support))
        self.assertNotEqual(self.s["official"]["metrics"]["weighted_f1"]["delta_pp"],
                            self.s["first_read_high12"]["metrics"]["weighted_f1"]["delta_pp"])

    def test_curve_matches_exhaustive_shared_options(self):
        swings = [[-2, 3], [4, -1], [-6, -3], [0, 8]]
        result = changed_rows.curve(swings, 7)
        for k in range(5):
            values = [7+sum(row) for row in itertools.product(*[[0] + s for s in swings])
                      if sum(v != 0 for v in row) <= k]
            self.assertEqual(result[k], [min(values), max(values)])
        for name, first in (("any", 9), ("reading", 10), ("first_only", 11), ("single_only", None)):
            curve = self.c["curves"][name]
            self.assertEqual(next((i for i, (lo, hi) in enumerate(curve) if lo < 0), None), first)
        self.assertEqual(self.c["curves"]["single_only"][-1], [22, 108])

    def test_related_coverage_and_leave_one(self):
        check = self.c["focus"]
        self.assertEqual(sum(n > 0 for n in check["keep_one"].values()), 7)
        ids = set(self.s["business_angle"]["selected_ids"])
        ep = sensitivity.scenario(self.ep, set(sum(check["related"], [])))
        retained = ids & set(ep.row_ids)
        switched = sensitivity.scenario(ep, retained, dict.fromkeys(retained, 2))
        for data, key in [(ep, "drop_related_original"), (switched, "drop_related_variant")]:
            a, m = (data.predictions == data.truth).sum(axis=(0, 2))
            self.assertEqual(m-a, check[key])
        self.assertEqual((check["drop_related_original"], check["drop_related_variant"]), (66, 4))

    def test_reject_invalid_label_ids_and_drift(self):
        i = int(self.ep.row_ids[0])
        for ids, labels in [({-1}, None), ({i}, {}), ({i}, {i: True}), ({i}, {i: 4}),
                            (set(self.ep.row_ids), None)]:
            with self.assertRaises(ValueError):
                sensitivity.scenario(self.ep, ids, labels)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "reading.csv"
            data = changed_rows.READING.read_text(encoding="utf-8").splitlines()
            for bad in [data + [data[-1]], data[:-1], [data[0], *reversed(data[1:])]]:
                p.write_text("\n".join(bad) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    changed_rows.read(self.ep, p)

    def test_two_reader_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = [Path(folder) / (k + ".csv") for k in "AB"]
            for p, choices in [(a, ["Sports", "Business", "World"]), (b, ["Sports", "World", "unclear"])]:
                with p.open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(blind.FIELDS)
                    for i, c in reversed(list(enumerate(choices))):
                        w.writerow([p.stem, blind.key(i), c])
            groups = {"all": {0, 1, 2}}
            plans, report = blind.join((a, b), groups)
            self.assertEqual(plans, [("agreement_all", {0}, {0: 1})])
            self.assertEqual(report["all"], dict(n=3, resolved=1, disagree=1, unclear=1))
            for pair in [(a, a), (b, a)]:
                with self.assertRaises(ValueError):
                    blind.join(pair, groups)
            rows = b.read_text().splitlines()
            for bad in [rows[:-1], rows + [rows[-1]], [*rows[:-1], rows[-1].replace("Sports", "unknown")]]:
                b.write_text("\n".join(bad) + "\n")
                with self.assertRaises(ValueError):
                    blind.join((a, b), groups)

    def test_probe_is_matched_and_never_requires_sklearn_here(self):
        self.assertEqual(cues.mask("Markets (AP)", "AP - Rockets"), ("Markets", "Rockets"))
        self.assertEqual(cues.mask("Markets", "NEW YORK (Reuters) - News"), ("Markets", "NEW YORK News"))
        self.assertEqual(cues.mask("AP meets", "Talks with Reuters - pending"),
                         ("AP meets", "Talks with Reuters - pending"))
        data = cues.variants()
        for i in range(0, 64, 4):
            block = data[i:i+4]
            self.assertEqual(len({r["pair"] for r in block}), 1)
            self.assertEqual([(r["angle"], r["source"]) for r in block],
                             [("a", 0), ("a", 1), ("b", 0), ("b", 1)])
            for j in (0, 2):
                self.assertTrue(block[j+1]["text"].endswith(block[j]["text"]))
        r = cues.transitions([0, 1, 2, 2], [0, 3, 3, 0], [0, 3, 2, 1])
        self.assertEqual((r["flips"], r["fixes"], r["losses"]), (3, 1, 1))

    def test_output_round_trip(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            sensitivity.write(out, self.report)
            self.assertEqual(json.loads((out / "sensitivity.json").read_text())["scenarios"], self.s)
            for name, n in [("sensitivity", 15*15), ("accuracy_shift", 10), ("changed", 258), ("budgets", 4*259)]:
                with (out / (name + ".csv")).open(newline="", encoding="utf-8") as f:
                    self.assertEqual(len(list(csv.DictReader(f))), n)


if __name__ == "__main__":
    unittest.main()
