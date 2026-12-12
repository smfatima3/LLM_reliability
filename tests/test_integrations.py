"""Optional CPU tests. No pretrained models, API keys or downloads required."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

HAS_TORCH = find_spec("torch") is not None
HAS_TRAINER = HAS_TORCH and all(find_spec(name) for name in ("transformers", "accelerate"))


@unittest.skipUnless(HAS_TORCH, "install the torch extra")
class TorchTests(unittest.TestCase):
    def test_gradient_norm_read_only(self):
        import torch
        from rmetric.pytorch import gradient_norm
        model = torch.nn.Linear(2, 1, bias=False)
        with self.assertRaises(ValueError):
            gradient_norm(model)
        model(torch.tensor([[3., 4.]])).sum().backward()
        before = model.weight.grad.clone()
        self.assertAlmostEqual(gradient_norm(model), 5.)
        self.assertTrue(torch.equal(model.weight.grad, before))


@unittest.skipUnless(HAS_TRAINER, "install the trainer extra")
class TrainerTests(unittest.TestCase):
    def test_evaluation_keys_rank_and_step(self):
        from rmetric import ReliabilityCallback
        callback = ReliabilityCallback(loss_key="eval_dev_loss")
        state = SimpleNamespace(global_step=40, is_world_process_zero=False)
        metrics = {"eval_dev_loss": 1.}
        callback.on_evaluate(None, state, None, metrics)
        self.assertIsNone(callback.last_sample)
        state.is_world_process_zero = True
        with self.assertLogs("rmetric"):
            callback.on_evaluate(None, state, None, {"eval_loss": 3.})
        callback.on_log(None, state, None, {"grad_norm": 4.})
        callback.on_evaluate(None, state, None, metrics)
        callback.on_evaluate(None, state, None, {"eval_dev_loss": 5.})
        self.assertEqual(callback.last_sample["validation_loss"], 1.)
        self.assertEqual(callback.last_sample["grad_norm"], 4.)
        self.assertIsNone(callback.last_sample["sigma_sq"])
        state.global_step += 1
        callback.on_evaluate(None, state, None, metrics)
        self.assertIsNone(callback.last_sample["grad_norm"])
        callback.on_train_begin(SimpleNamespace(eval_strategy="epoch"), state, None)
        self.assertIsNone(callback.last_sample)

    def test_real_trainer_on_cpu(self):
        import torch
        from transformers import Trainer, TrainingArguments
        from rmetric import ReliabilityCallback

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(2, 1)

            def forward(self, features, labels):
                output = self.layer(features).squeeze(-1)
                return {"loss": (output - labels).square().mean(), "logits": output}

        data = [{"features": torch.tensor([float(i), 1.0]), "labels": torch.tensor(.5)}
                for i in range(4)]
        with TemporaryDirectory() as d:
            def train(callback):
                torch.manual_seed(42)
                args = TrainingArguments(output_dir=d, use_cpu=True, max_steps=4,
                                         per_device_train_batch_size=1, gradient_accumulation_steps=2,
                                         logging_steps=1, eval_strategy="steps", eval_steps=2,
                                         save_strategy="no", disable_tqdm=True, report_to=[])
                trainer = Trainer(model=Tiny(), args=args, train_dataset=data, eval_dataset=data)
                if callback:
                    trainer.add_callback(callback)
                trainer.train()
                return [p.detach().clone() for p in trainer.model.parameters()]

            # A low threshold here tests notifications, not detection quality.
            alarms = []
            path = Path(d) / "alerts.jsonl"
            callback = ReliabilityCallback(warmup=0, threshold=.01, log_path=path,
                                           worker_norms_fn=lambda step: [1., step],
                                           on_alert=alarms.append)
            before = train(None)
            after = train(callback)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(before, after)))
            self.assertEqual(callback.last_sample["step"], 4)
            self.assertEqual(callback.last_sample["sigma_sq"], 2.25)
            self.assertEqual(len(alarms), 1)
            self.assertEqual(len(path.read_text().splitlines()), 2)
