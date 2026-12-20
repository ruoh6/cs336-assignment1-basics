from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    d_model: int = 512
    num_head: int = 16
    d_ff: int = 1344
    num_layers: int = 4
    theta: float = 10_000.0
    vocab_size: int = 10_000
    context_length: int = 256

@dataclass
class OptimizerConfig:
    max_lr: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0

@dataclass
class DataConfig:
    train_data_path: str = "tokenized_data/TinyStoriesV2-GPT4-train.npy"
    val_data_path: str = "tokenized_data/TinyStoriesV2-GPT4-valid.npy"
    batch_size: int = 128


@dataclass
class TrainConfig:
    device: str = "auto"
    dtype: str = "auto"
    seed: int = 1337
    eval_seed: int = 2025
    max_iters: int = 100_000
    warmup_iters: int = 2_000
    gradient_accumulation_steps: int = 1
    eval_interval: int = 100
    eval_iters: int = 10
    log_interval: int = 10
    checkpoint_interval: int = 5_000
    checkpoint_dir: str = "checkpoints"
    early_stopping_patience: int = 10
    compile: bool = False


@dataclass
class Config:
    model: ModelConfig
    optimizer: OptimizerConfig
    data: DataConfig
    train: TrainConfig


defaultConfig = Config(
    model=ModelConfig(),
    optimizer=OptimizerConfig(),
    data=DataConfig(),
    train=TrainConfig(),
)


def flatten_config(config: Config) -> dict[str, object]:
    return {f"{section}.{key}": value for section, params in asdict(config).items() for key, value in params.items()}
