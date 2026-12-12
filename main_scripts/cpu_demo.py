"""Run paired 600-step CPU checks with a tiny random Qwen3 and synthetic tokens."""
import argparse
import json
from pathlib import Path

from .case_study import CaseStudyTrainer, ExperimentConfig
from .visualization import create_case_study_visualizations


def paired(output):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    histories = []
    for name, start in (("control", None), ("spike", 300)):
        torch.manual_seed(193)
        config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                             head_dim=8, max_position_embeddings=32, use_cache=False,
                             sliding_window=None, attn_implementation="eager")
        model = Qwen3ForCausalLM(config)
        batches = []
        for _ in range(33):
            tokens = torch.randint(1, 32, (1, 16))
            batches.append(dict(input_ids=tokens, attention_mask=torch.ones_like(tokens)))
        cfg = ExperimentConfig(model_name="random-tiny-qwen3", dataset_name="synthetic-tokens",
                               max_seq_length=16, output_dir=str(output / name), device="cpu",
                               fault_injection_step=start)
        trainer = CaseStudyTrainer(cfg, (model, batches[1:], batches[0]))
        result = trainer.train()
        summary = trainer.save_results()
        print(name, json.dumps(summary))
        if result["completed_steps"] != 600 or len(result["metrics"]) != 30:
            raise ValueError("training did not finish all 600 steps")
        histories.append(result["metrics"])
        create_case_study_visualizations(cfg.output_path)
    control, spike = histories
    if control[:14] != spike[:14]:
        raise ValueError("paired histories diverged before injection")
    if spike[14]["learning_rate"] != 15 * control[14]["learning_rate"]:
        raise ValueError("injection failed")
    if spike[15]["learning_rate"] != control[15]["learning_rate"]:
        raise ValueError("recovery failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    paired(parser.parse_args().output)
