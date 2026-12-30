import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import report


def observation(step, seconds, loss):
    return dict(step=step, train_s=seconds, wall_s=seconds * 1.1, val_loss=loss,
                train_tokens=step * 5, val_tokens=11)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.rows = [observation(0, 0, 8), observation(20, 5., 6), observation(40, 11., 7)]

    def test_first_observed_hit_and_censoring(self):
        hit = report.crossing(self.rows, 6)
        self.assertEqual((hit["update"], hit["seconds"], hit["previous_s"]), (20, 5., 0))
        self.assertEqual(report.crossing(self.rows, 5), {"status": "right_censored", "last_s": 11., "last_update": 40})
        self.assertEqual(report.crossing(self.rows, 8)["update"], 0)

    def test_common_time_matches_and_interpolates_only_in_range(self):
        self.assertEqual(report.loss_at_time(self.rows, 5.), {"loss": 6, "gap_s": 0.})
        self.assertEqual(report.loss_at_time(self.rows, 8.), {"loss": 6.5, "gap_s": 6.})
        self.assertIsNone(report.loss_at_time(self.rows, 12.))

    def test_partial_and_corrupt_traces_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            raw = b"\n".join(json.dumps(r).encode() for r in self.rows)
            (p / "eval.jsonl").write_bytes(raw)
            meta = dict(eval_sha256=hashlib.sha256(raw).hexdigest(), updates=40, eval_every=20, valid_training_tokens=200)
            (p / "run.json").write_text(json.dumps(meta))
            self.assertEqual(report.read_run(p)[1], self.rows)
            (p / "eval.jsonl").write_bytes(raw[:-1])
            with self.assertRaisesRegex(ValueError, "checksum"):
                report.read_run(p)
            meta["eval_sha256"] = hashlib.sha256(raw).hexdigest()
            meta["updates"] = 60
            (p / "eval.jsonl").write_bytes(raw)
            (p / "run.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "Missing scheduled"):
                report.read_run(p)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get("MINIMIND_TEST_CACHE"):
            raise unittest.SkipTest("Set MINIMIND_TEST_CACHE to a prepared cache for the model checks")
        import numpy as np
        import torch
        import train
        cls.np, cls.torch, cls.train = np, torch, train
        cls.cache = Path(os.environ["MINIMIND_TEST_CACHE"])
        cls.model = train.load_model(cls.cache, 42)

    def test_extended_learning_rate_horizon_and_seeds(self):
        from argparse import Namespace
        from protocol import STUDIES
        p = STUDIES["extended"]
        self.assertEqual(self.train.lr_scale(800), 0)
        self.assertGreater(self.train.lr_scale(800, p), .5)
        self.assertEqual(self.train.lr_scale(1600, p), 0)
        self.assertEqual(self.train.lr_scale(40, p), 1)
        args = Namespace(phase="screen", arm="muon", matrix_lr=.04, seed=23)
        self.assertEqual(self.train.profile(args, p), (.04, 400))
        with self.assertRaisesRegex(ValueError, "preregistered"):
            self.train.profile(args)
        args.phase, args.seed = "confirm", 42
        with self.assertRaisesRegex(ValueError, "confirmation seed"):
            self.train.profile(args, p)
        args.seed = 789
        self.assertEqual(self.train.profile(args, p), (.04, 1600))

    def test_pinned_model_and_tied_weight_updated_once(self):
        model, torch = self.model, self.torch
        matrices, aux, audit = self.train.partition(model)
        self.assertEqual(len(matrices), 56)
        self.assertEqual(sum(p["elements"] for p in audit), 63_912_192)
        shared = model.model.embed_tokens.weight
        self.assertIs(shared, model.lm_head.weight)
        opts = self.train.optimizers("muon", matrices, aux, .01)
        self.assertEqual(sum(p is shared for o in opts for g in o.param_groups for p in g["params"]), 1)
        initial = shared.detach().clone()
        expected = torch.nn.Parameter(initial.clone())
        control = torch.optim.AdamW([expected], lr=self.train.P["aux_lr"], weight_decay=self.train.P["weight_decay"])
        shared.grad, expected.grad = torch.ones_like(shared), torch.ones_like(expected)
        for opt in [*opts, control]:
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.testing.assert_close(shared, expected, rtol=0, atol=0)
        with torch.no_grad():
            shared.copy_(initial)

    def test_dense115m_model_and_optimizer_coverage(self):
        from protocol import STUDIES
        config = STUDIES["dense115m"]
        model = self.train.load_model(self.cache, 42, config)
        self.assertEqual(len(model.model.layers), 15)
        self.assertFalse(model.config.use_moe)
        self.assertIs(model.model.embed_tokens.weight, model.lm_head.weight)
        matrices, aux, audit = self.train.partition(model, config)
        self.assertEqual(len(matrices), 105)
        self.assertEqual(sum(t.numel() for t in matrices), 110_592_000)
        self.assertEqual(sum(t.numel() for t in aux), 4_941_888)
        self.assertEqual(sum(p["elements"] for p in audit), 115_533_888)
        for arm, rate in (("adamw", .000125), ("muon", .01)):
            opts = self.train.optimizers(arm, matrices, aux, rate)
            parameter_ids = [id(t) for opt in opts for g in opt.param_groups for t in g["params"]]
            self.assertCountEqual(parameter_ids, [id(t) for t in model.parameters()])
            self.assertIsInstance(opts[-1], self.torch.optim.AdamW)
            self.assertIsInstance(opts[0], self.torch.optim.Muon if arm == "muon" else self.torch.optim.AdamW)
        with self.assertRaisesRegex(ValueError, "dense protocol"):
            self.train.partition(model)  # An eight-layer claim must fail even for valid weights.

    def test_partial_batch_matches_summed_masked_cross_entropy(self):
        torch = self.torch
        rows = self.np.array([[1, 3, 2, 0], [1, 2, 0, 0], [1, 4, 5, 2]], dtype="<u2")
        loss, tokens = self.train.evaluate(self.model, rows, 2, "cpu")
        self.assertEqual(tokens, 6)
        with torch.inference_mode():
            ids, labels = self.train.tensor_batch(rows, "cpu")
            logits = self.model(ids).logits[:, :-1].reshape(-1, 6400)
            total = torch.nn.functional.cross_entropy(logits, labels[:, 1:].reshape(-1), reduction="sum")
        self.assertAlmostEqual(loss, total.item() / 6, places=5)

    def test_split_deduplicates_before_tokenization(self):
        from tokenizers import Tokenizer
        from prepare_data import fixture_docs, tokenize_splits
        tok = Tokenizer.from_file(str(self.cache / "model/tokenizer.json"))
        docs = list(fixture_docs())
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            one = tokenize_splits(Path(a), tok, docs, 32, 5)
            two = tokenize_splits(Path(b), tok, docs + ["  " + t + " " for t in docs[:50]], 32, 5)
        self.assertEqual(one, two)
