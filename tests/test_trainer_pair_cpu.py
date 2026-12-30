"""Real Trainer/Accelerate/PEFT resume test; tiny random Llama, CPU, no downloads."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

AVAILABLE = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "accelerate", "peft"))


@unittest.skipUnless(AVAILABLE, "optional Trainer integration dependencies not installed")
class TrainerPairCPUTests(unittest.TestCase):
    def test_two_real_safetensors_reload_after_transfer_on_a_fresh_model(self):
        import sys
        from unittest.mock import patch
        import torch
        from runpod.qwen.snapshots import save_trainables, check_reloads
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "runpod/qwen"), *sys.path]):
            from weight_archive import SnapshotFrames, accept_frame, verify_downloads

        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            source, target = Path(tmp) / "source", Path(tmp) / "download"
            model = torch.nn.Linear(2, 2, bias=False)
            fresh = torch.nn.Linear(2, 2, bias=False)
            inputs = torch.eye(2)
            for mode in ("adamw", "muon"):
                arm = mode + "-42"
                (source / arm).mkdir(parents=True)
                digests, expected, reference, stored = {}, {}, {}, {}
                for step, matrix in ((2, inputs), (12, inputs.flip(0))):
                    model.weight.copy_(matrix)
                    reference[step] = model(inputs).argmax(dim=1).tolist()
                    name = f"{arm}/step-{step}.safetensors"
                    digests[step] = expected[name] = save_trainables(model, source / name)
                frames = SnapshotFrames()
                for _ in expected:
                    accept_frame(frames.next_frame(source, expected, True), expected, stored, target)
                verify_downloads(target / arm, {Path(n).name: h for n, h in expected.items()})
                replay = check_reloads(fresh, target / arm, digests, reference,
                                       lambda: fresh(inputs).argmax(dim=1).tolist())
                self.assertEqual(replay, {"2": [0, 1], "12": [1, 0]})
                with self.assertRaisesRegex(ValueError, "predictions"):
                    check_reloads(fresh, target / arm, digests, reference, lambda: [0, 1])

    def test_endpoint_weights_survive_later_updates(self):
        import torch
        from runpod.qwen.snapshots import restore_trainables, save_trainables

        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
        model[0].requires_grad_(False)
        inputs = torch.ones(1, 2)
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = Path(tmp) / "step-2.safetensors"
            before = model(inputs).clone()
            digest = save_trainables(model, path)
            model[1].bias.add_(1)
            self.assertFalse(torch.equal(model(inputs), before))
            with self.assertRaisesRegex(ValueError, "checksum"):
                restore_trainables(model, path, "bad")
            restore_trainables(model, path, digest)
            self.assertTrue(torch.equal(model(inputs), before))

    def test_time_budget_stops_trainer_with_original_scheduler_horizon(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from transformers import Trainer, TrainingArguments
        from benchmark_muon import BenchmarkRun
        from runpod.qwen.step_budget import step_budget_result

        class Classifier(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.adapter = torch.nn.Sequential()
                self.adapter.add_module("lora_A", torch.nn.Linear(2, 2, bias=False))
                self.score = torch.nn.Linear(2, 2)

            def forward(self, input_ids, labels):
                logits = self.score(self.adapter(input_ids.float()))
                return {"loss": torch.nn.functional.cross_entropy(logits, labels), "logits": logits}

        data = [{"input_ids": [0, 1], "labels": 0}, {"input_ids": [1, 0], "labels": 1}]
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("adamw", "muon"):
                with self.subTest(mode=mode):
                    model = Classifier()
                    args = TrainingArguments(output_dir=tmp, use_cpu=True, max_steps=200,
                        warmup_steps=20, per_device_train_batch_size=2, learning_rate=2e-4,
                        save_strategy="no", report_to="none", disable_tqdm=True)
                    run = BenchmarkRun(mode, Path(tmp), 200, 2, .002, 0)
                    kwargs = run.trainer_kwargs(model, args, step_budget_seconds=180)
                    trainer = Trainer(model=model, args=args, train_dataset=data, **kwargs)
                    ticks = iter([0, 60, 65, 125, 135, 195])
                    with patch("benchmark_muon.time", SimpleNamespace(perf_counter=lambda: next(ticks))):
                        trainer.train()
                    self.assertEqual(trainer.state.global_step, 3)
                    self.assertEqual(trainer.state.max_steps, 200)
                    self.assertAlmostEqual(trainer.lr_scheduler.get_last_lr()[-1], 2e-4 * 3 / 20)
                    self.assertEqual(step_budget_result(run.callback.times, 3, 200, 180)["elapsed_seconds"], 180)

    def test_real_trainer_peft_checkpoint_resume_both_arms(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import (LlamaConfig, LlamaForSequenceClassification,
                                  Trainer, TrainerCallback, TrainingArguments, set_seed)
        from benchmark_muon import make_muon_and_adamw, trainable_parameters
        from runpod.validate import compare_resume

        if not hasattr(torch.optim, "Muon"):
            self.skipTest("native Muon required")
        torch.set_num_threads(1)
        dataset = [{"input_ids": [1, 3 + i % 8, 2, 2], "attention_mask": [1, 1, 1, 1],
                    "labels": i % 4} for i in range(16)]
        c = {"checkpoint_step": 3, "resume_atol": 1e-6, "resume_rtol": 1e-5}

        def train(directory, mode, resume=None):
            set_seed(42)
            model = LlamaForSequenceClassification(LlamaConfig(
                vocab_size=32, hidden_size=32, intermediate_size=64,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                num_labels=4, pad_token_id=0, attention_dropout=0.0))
            model = get_peft_model(model, LoraConfig(
                r=4, lora_alpha=8, lora_dropout=0.1, bias="none", task_type="SEQ_CLS",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], modules_to_save=["score"]))
            rows, lora, head = trainable_parameters(model)
            self.assertEqual((len(lora), len(head)), (16, 1))
            before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            args = TrainingArguments(
                output_dir=str(directory / "checkpoints"), use_cpu=True,
                max_steps=6, per_device_train_batch_size=2, gradient_accumulation_steps=2,
                learning_rate=2e-4, warmup_steps=1, logging_steps=1,
                save_strategy="steps" if not resume else "no", save_steps=3,
                report_to="none", disable_tqdm=True, seed=42, data_seed=42)
            kwargs = {}
            if mode == "muon":
                kwargs["optimizers"] = (make_muon_and_adamw(lora, head, args, 0.02), None)
            lr_trace = []
            outer = self
            class Audit(TrainerCallback):
                def on_train_begin(self, args, state, control, optimizer=None, **kw):
                    outer.assertEqual(state.global_step, 3 if resume else 0)
                    outer.assertEqual(type(optimizer).__name__, "AcceleratedOptimizer")
                    if mode == "muon":
                        pair = optimizer.optimizer
                        for group, child in zip(pair.param_groups, (pair.muon, pair.adamw)):
                            outer.assertIs(group, child.param_groups[0])
                            if resume:
                                outer.assertTrue(child.state)
                def on_step_end(self, args, state, control, optimizer=None, lr_scheduler=None, **kw):
                    lrs = [float(g["lr"]) for g in optimizer.param_groups]
                    outer.assertEqual(lrs, list(lr_scheduler.get_last_lr()))
                    lr_trace.append({"step": state.global_step, "lr": lrs})
            trainer = Trainer(model=model, args=args, train_dataset=dataset, callbacks=[Audit()], **kwargs)
            result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
            self.assertEqual(trainer.state.global_step, 6)
            self.assertTrue(torch.isfinite(torch.tensor(result.training_loss)))
            after = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            self.assertTrue(any(not torch.equal(before[n], after[n]) for n in after if ".lora_B." in n))
            self.assertTrue(any(not torch.equal(before[n], after[n]) for n in after if ".score." in n))
            directory.mkdir(parents=True, exist_ok=True)
            torch.save(after, directory / "final-trainables.pt")
            torch.save({"optimizer": trainer.optimizer.state_dict(),
                        "scheduler": trainer.lr_scheduler.state_dict()}, directory / "final-state.pt")
            from runpod.validate import write_json
            write_json(directory / "result.json", {"lr_trace": lr_trace})

        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("adamw", "muon"):
                with self.subTest(mode=mode):
                    original, resumed = Path(tmp) / mode, Path(tmp) / (mode + "-resumed")
                    train(original, mode)
                    train(resumed, mode, original / "checkpoints/checkpoint-3")
                    result = compare_resume(original, resumed, c)
                    self.assertEqual(result["status"], "passed")


if __name__ == "__main__":
    unittest.main()
