"""Offline integration checks. No Hub access, pretrained weights or external data."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .case_study import CaseStudyTrainer, ExperimentConfig, text_of
else:
    from case_study import CaseStudyTrainer, ExperimentConfig, text_of


class TrainingTests(unittest.TestCase):
    def test_summary_requires_fresh_crossing(self):
        with tempfile.TemporaryDirectory() as temp:
            trainer = CaseStudyTrainer.__new__(CaseStudyTrainer)
            trainer.config = ExperimentConfig(output_dir=temp)
            trainer.results = {
                "metrics": [{"step": t, "alert": True} for t in (100, 200, 300, 400)],
                "injection_step": 300, "failure_step": 450,
            }
            result = trainer.save_results()
            self.assertIsNone(result["warning_step"])
            self.assertEqual(result["pre_fault_alerts"], 1)

    def test_schedule_and_formats(self):
        cfg = ExperimentConfig(warmup_steps=0, fault_injection_step=4,
                               lr_spike_duration=2, learning_rate=0.01)
        self.assertEqual([cfg.lr_at(i) for i in (3, 4, 5, 6)], [.01, .15, .15, .01])
        self.assertEqual(text_of({"text": "a"}), "a")
        self.assertEqual(text_of({"instruction": "a", "output": "b"}), "a\nb")
        with self.assertRaises(ValueError):
            text_of({})

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                         "optional torch and transformers needed")
    def test_random_qwen_cpu(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(10)
        config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                             head_dim=8, max_position_embeddings=32, use_cache=False,
                             sliding_window=None, attn_implementation="eager")
        model = Qwen3ForCausalLM(config)
        original = model.model.embed_tokens.weight.detach().clone()

        def batch(ids):
            tokens = torch.tensor([ids])
            return {"input_ids": tokens, "attention_mask": tokens.ne(0).long()}

        train = [batch([2, 3, 4, 0]), batch([2, 6, 7, 8])]
        valid = batch([9, 5, 2, 0])
        with tempfile.TemporaryDirectory() as temp:
            cfg = ExperimentConfig(model_name="random-tiny-qwen3", dataset_name="fixture",
                                   device="cpu", output_dir=Path(temp), max_steps=5,
                                   eval_every_n_steps=2, fault_injection_step=2, lr_spike_duration=2,
                                   gradient_accumulation_steps=2, warmup_steps=0)
            trainer = CaseStudyTrainer(cfg, (model, train, valid))
            res = trainer.train()
            summary = trainer.save_results()
            self.assertEqual(summary["completed_steps"], 5)
            self.assertEqual(summary["injection_step"], 2)
            self.assertIsNone(summary["lead_steps"])
            self.assertNotEqual((original - model.model.embed_tokens.weight).abs().sum().item(), 0)
            self.assertEqual([m["step"] for m in res["metrics"]], [2, 4, 5])
            self.assertTrue(all(m["sigma_sq"] == 0 for m in res["metrics"]))
            self.assertEqual(res, json.loads((Path(temp) / "results.json").read_bytes()))
            self.assertTrue((Path(temp) / "metrics.csv").exists())
            self.assertEqual(int(next(iter(trainer.optimizer.state.values()))["step"]), 5)
            if importlib.util.find_spec("matplotlib"):
                if __package__:
                    from .visualization import create_case_study_visualizations
                else:
                    from visualization import create_case_study_visualizations
                figure = create_case_study_visualizations(Path(temp))
                self.assertGreater(figure.stat().st_size, 5000)
            with self.assertRaises(ValueError):
                CaseStudyTrainer(cfg, (model, train, valid))


if __name__ == "__main__":
    unittest.main()
