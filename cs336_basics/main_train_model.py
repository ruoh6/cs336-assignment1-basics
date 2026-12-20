from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from cs336_basics.config import Config, defaultConfig, flatten_config
from cs336_basics.trainer import Trainer


REPO_ROOT = Path(__file__).resolve().parent.parent


def apply_overrides(config: Config, overrides: dict[str, object]) -> Config:
    """Apply section-level overrides, e.g. {"model": {"d_model": 256}}."""
    valid_sections = {"model", "optimizer", "data", "train"}
    unknown = set(overrides) - valid_sections
    if unknown:
        raise ValueError(f"Unknown config section(s): {', '.join(sorted(unknown))}")

    new_config = config
    for section in valid_sections:
        values = overrides.get(section)
        if values is None:
            continue
        if not isinstance(values, dict):
            raise ValueError(f"Override for {section!r} must be a JSON object")
        new_config = replace(new_config, **{section: replace(getattr(new_config, section), **values)})
    return new_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the CS336 Transformer language model on tokenized .npy data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    defaults = defaultConfig

    data_group = parser.add_argument_group("data")
    data_group.add_argument(
        "--train-path",
        type=Path,
        default=REPO_ROOT / defaults.data.train_data_path,
        help="Tokenized training .npy file",
    )
    data_group.add_argument(
        "--val-path",
        type=Path,
        default=REPO_ROOT / defaults.data.val_data_path,
        help="Tokenized validation .npy file",
    )
    data_group.add_argument("--batch-size", type=int, default=defaults.data.batch_size, help="Micro-batch size")

    model_group = parser.add_argument_group("model")
    model_group.add_argument("--vocab-size", type=int, default=defaults.model.vocab_size, help="Vocabulary size")
    model_group.add_argument(
        "--context-length", type=int, default=defaults.model.context_length, help="Training context length"
    )
    model_group.add_argument("--d-model", type=int, default=defaults.model.d_model, help="Residual stream width")
    model_group.add_argument("--num-heads", type=int, default=defaults.model.num_head, help="Attention heads")
    model_group.add_argument("--num-layers", type=int, default=defaults.model.num_layers, help="Transformer blocks")
    model_group.add_argument("--d-ff", type=int, default=defaults.model.d_ff, help="SwiGLU hidden width")
    model_group.add_argument("--rope-theta", type=float, default=defaults.model.theta, help="RoPE base theta")

    optimization_group = parser.add_argument_group("optimization")
    optimization_group.add_argument("--max-iters", type=int, default=defaults.train.max_iters, help="Optimizer updates")
    optimization_group.add_argument(
        "--warmup-iters", type=int, default=defaults.train.warmup_iters, help="Linear learning-rate warmup steps"
    )
    optimization_group.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=defaults.train.gradient_accumulation_steps,
        help="Micro-batches accumulated per optimizer update",
    )
    optimization_group.add_argument("--max-lr", type=float, default=defaults.optimizer.max_lr, help="Peak learning rate")
    optimization_group.add_argument("--min-lr", type=float, default=defaults.optimizer.min_lr, help="Final learning rate")
    optimization_group.add_argument("--beta1", type=float, default=defaults.optimizer.beta1, help="AdamW beta1")
    optimization_group.add_argument("--beta2", type=float, default=defaults.optimizer.beta2, help="AdamW beta2")
    optimization_group.add_argument("--eps", type=float, default=defaults.optimizer.eps, help="AdamW epsilon")
    optimization_group.add_argument("--weight-decay", type=float, default=defaults.optimizer.weight_decay, help="Decoupled weight decay")
    optimization_group.add_argument("--grad-clip", type=float, default=defaults.optimizer.grad_clip, help="Global gradient norm limit")
    optimization_group.add_argument("--device", default=defaults.train.device, help="auto, cpu, cuda, cuda:N, or mps")
    optimization_group.add_argument(
        "--dtype", default=defaults.train.dtype, choices=("auto", "float32", "bfloat16", "float16"), help="Parameter dtype"
    )
    optimization_group.add_argument("--seed", type=int, default=defaults.train.seed, help="Training random seed")

    runtime_group = parser.add_argument_group("logging and checkpoints")
    runtime_group.add_argument("--eval-interval", type=int, default=defaults.train.eval_interval, help="Evaluate every N updates; 0 disables evaluation")
    runtime_group.add_argument("--eval-iters", type=int, default=defaults.train.eval_iters, help="Batches per split during evaluation")
    runtime_group.add_argument("--eval-seed", type=int, default=defaults.train.eval_seed, help="Fixed RNG seed for evaluation batches")
    runtime_group.add_argument("--log-interval", type=int, default=defaults.train.log_interval, help="Log every N updates")
    runtime_group.add_argument(
        "--checkpoint-interval", type=int, default=defaults.train.checkpoint_interval, help="Periodic checkpoint interval; 0 disables periodic checkpoints"
    )
    runtime_group.add_argument(
        "--checkpoint-dir", type=Path, default=REPO_ROOT / defaults.train.checkpoint_dir, help="Checkpoint directory"
    )
    runtime_group.add_argument(
        "--early-stopping-patience", type=int, default=defaults.train.early_stopping_patience, help="Stop after N non-improving evals; 0 disables"
    )
    runtime_group.add_argument("--resume", type=Path, default=None, help="Checkpoint to resume from")
    runtime_group.add_argument("--compile", action=argparse.BooleanOptionalAction, default=defaults.train.compile, help="Apply torch.compile")

    logging_group = parser.add_argument_group("experiment tracking")
    logging_group.add_argument("--wandb-project", default=None, help="Enable Weights & Biases with this project name")
    logging_group.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    logging_group.add_argument("--run-name", default=None, help="Optional Weights & Biases run name")
    parser.add_argument(
        "--config-override",
        default=None,
        help='JSON object overriding config sections, e.g. \'{"model":{"d_model":256}}\'',
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def config_from_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Config:
    defaults = defaultConfig
    config = Config(
        model=replace(
            defaults.model,
            d_model=args.d_model,
            num_head=args.num_heads,
            d_ff=args.d_ff,
            num_layers=args.num_layers,
            theta=args.rope_theta,
            vocab_size=args.vocab_size,
            context_length=args.context_length,
        ),
        optimizer=replace(
            defaults.optimizer,
            max_lr=args.max_lr,
            min_lr=args.min_lr,
            weight_decay=args.weight_decay,
            beta1=args.beta1,
            beta2=args.beta2,
            eps=args.eps,
            grad_clip=args.grad_clip,
        ),
        data=replace(
            defaults.data,
            train_data_path=str(args.train_path),
            val_data_path=str(args.val_path),
            batch_size=args.batch_size,
        ),
        train=replace(
            defaults.train,
            device=args.device,
            dtype=args.dtype,
            seed=args.seed,
            eval_seed=args.eval_seed,
            max_iters=args.max_iters,
            warmup_iters=args.warmup_iters,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            eval_interval=args.eval_interval,
            eval_iters=args.eval_iters,
            log_interval=args.log_interval,
            checkpoint_interval=args.checkpoint_interval,
            checkpoint_dir=str(args.checkpoint_dir),
            early_stopping_patience=args.early_stopping_patience,
            compile=args.compile,
        ),
    )

    if args.config_override is not None:
        try:
            overrides = json.loads(args.config_override)
            if not isinstance(overrides, dict):
                raise ValueError("--config-override must be a JSON object")
            config = apply_overrides(config, overrides)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            parser.error(f"Invalid --config-override: {exc}")
    return config


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = config_from_args(args, parser)

    for label, path in (("training", config.data.train_data_path), ("validation", config.data.val_data_path)):
        if not Path(path).is_file():
            parser.error(
                f"{label.capitalize()} data file does not exist: {path}. "
                "Run `python -m cs336_basics.prepare_tinystories` first or pass the correct path."
            )

    wandb_run = None
    if args.wandb_project:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            mode=args.wandb_mode,
            config=flatten_config(config),
        )

    try:
        trainer = Trainer(config)
        trainer.wandb_run = wandb_run
        if args.resume is not None:
            trainer.load(args.resume)
        trainer.train()
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
