"""Optional training example. Downloads weights and data only when explicitly run."""
import argparse

if __package__:
    from .case_study import ExperimentConfig, CaseStudyTrainer
else:
    from case_study import ExperimentConfig, CaseStudyTrainer

MODELS = {"0.5B": "Qwen/Qwen2.5-0.5B", "0.6B": "Qwen/Qwen3-0.6B",
          "1.5B": "Qwen/Qwen2.5-1.5B", "4B": "Qwen/Qwen3-4B", "7B": "Qwen/Qwen2.5-7B"}


def run_qwen_case_study(model_size="0.6B", custom_config=None):
    cfg = ExperimentConfig(model_name=MODELS[model_size], **(custom_config or {}))
    trainer = CaseStudyTrainer(cfg)
    trainer.train()
    summary = trainer.save_results()
    print(summary)
    if summary["failure_step"] is not None:
        raise RuntimeError(f"training failed, see {cfg.output_path / 'summary.json'}")
    return cfg.output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-size", choices=MODELS, default="0.6B")
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--fault-step", type=int, help="default halfway, 0 disables injection")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--output", default="case_study_results")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    fault = max(1, args.max_steps // 2) if args.fault_step is None else args.fault_step
    run_qwen_case_study(args.model_size, dict(
        max_steps=args.max_steps, batch_size=args.batch_size, fault_injection_step=fault or None,
        gradient_accumulation_steps=args.accumulation, eval_every_n_steps=args.eval_every,
        device=args.device, output_dir=args.output))


if __name__ == "__main__":
    main()
