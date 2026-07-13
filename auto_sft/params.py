"""Parameter generation for LoRA SFT search."""

import random
from dataclasses import dataclass, asdict
from typing import Optional
import json


@dataclass
class LoRAParams:
    """LoRA adapter parameters."""
    r: int  # rank
    alpha: int  # LoRA alpha (usually 2x or 4x rank)
    dropout: float
    target_modules: list[str]

    def to_peft_config(self):
        """Convert to PEFT LoraConfig kwargs."""
        return {
            "r": self.r,
            "lora_alpha": self.alpha,
            "lora_dropout": self.dropout,
            "target_modules": self.target_modules,
            "bias": "none",
            "task_type": "CAUSAL_LM",
        }


@dataclass
class TrainingParams:
    """Training hyperparameters."""
    learning_rate: float
    batch_size: int
    gradient_accumulation_steps: int
    warmup_ratio: float
    max_seq_length: int
    quantization: str = "none"  # "none", "4bit", "8bit" — maps across engines

    def to_training_args(self):
        """Convert to transformers TrainingArguments kwargs."""
        return {
            "learning_rate": self.learning_rate,
            "per_device_train_batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "warmup_ratio": self.warmup_ratio,
        }

    @property
    def load_in_4bit(self) -> bool:
        """Unsloth-compatible flag."""
        return self.quantization == "4bit"

    @property
    def load_in_8bit(self) -> bool:
        """PEFT/bitsandbytes-compatible flag."""
        return self.quantization == "8bit"


@dataclass
class ExperimentConfig:
    """Full experiment configuration."""
    lora: LoRAParams
    training: TrainingParams
    seed: int

    def to_dict(self) -> dict:
        return {
            "lora": asdict(self.lora),
            "training": asdict(self.training),
            "seed": self.seed,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


# Search space definitions — kept broad intentionally.
# This is a general-purpose tool; no values should be pruned based on results
# from a single model or dataset. What underperforms on one task may be optimal
# on another.

LORA_RANKS = [4, 8, 16, 32, 64]
ALPHA_MULTIPLIERS = [1, 2, 4]
DROPOUT_RANGE = (0.0, 0.1)

TARGET_MODULES_OPTIONS = [
    ["q_proj", "v_proj"],
    ["q_proj", "v_proj", "k_proj", "o_proj"],
    ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
]

LEARNING_RATES = [1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4]
BATCH_SIZES = [1, 2, 4]
GRADIENT_ACCUMULATION = [1, 2, 4, 8]
WARMUP_RATIOS = [0.0, 0.03, 0.05, 0.1]
MAX_SEQ_LENGTHS = [512, 1024, 2048]


def generate_random_config(seed: Optional[int] = None) -> ExperimentConfig:
    """Generate a random experiment configuration."""
    if seed is not None:
        random.seed(seed)

    # LoRA params
    rank = random.choice(LORA_RANKS)
    alpha_mult = random.choice(ALPHA_MULTIPLIERS)
    dropout = round(random.uniform(*DROPOUT_RANGE), 2)
    target_modules = random.choice(TARGET_MODULES_OPTIONS)

    lora = LoRAParams(
        r=rank,
        alpha=rank * alpha_mult,
        dropout=dropout,
        target_modules=target_modules,
    )

    # Training params
    learning_rate = random.choice(LEARNING_RATES)
    batch_size = random.choice(BATCH_SIZES)
    grad_accum = random.choice(GRADIENT_ACCUMULATION)
    warmup = random.choice(WARMUP_RATIOS)
    max_seq = random.choice(MAX_SEQ_LENGTHS)

    training = TrainingParams(
        learning_rate=learning_rate,
        batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        warmup_ratio=warmup,
        max_seq_length=max_seq,
    )

    return ExperimentConfig(
        lora=lora,
        training=training,
        seed=seed if seed is not None else random.randint(0, 2**32 - 1),
    )


def generate_grid_configs(limit: int = 100) -> list[ExperimentConfig]:
    """Generate configs from grid search (limited)."""
    configs = []
    seed = 0

    for rank in LORA_RANKS:
        for alpha_mult in ALPHA_MULTIPLIERS:
            for lr in LEARNING_RATES[::2]:  # Sample every other
                for batch_size in BATCH_SIZES:
                    for max_seq in MAX_SEQ_LENGTHS:
                        lora = LoRAParams(
                            r=rank,
                            alpha=rank * alpha_mult,
                            dropout=0.03,  # Use best dropout from analysis
                            target_modules=["q_proj", "v_proj"],
                        )
                        training = TrainingParams(
                            learning_rate=lr,
                            batch_size=batch_size,
                            gradient_accumulation_steps=2 // batch_size,
                            warmup_ratio=0.03,
                            max_seq_length=max_seq,
                        )
                        configs.append(ExperimentConfig(
                            lora=lora,
                            training=training,
                            seed=seed,
                        ))
                        seed += 1
                        if len(configs) >= limit:
                            return configs

    return configs


def config_hash(config: ExperimentConfig) -> str:
    """Generate a short hash for the config (for logging)."""
    import hashlib
    config_str = config.to_json()
    return hashlib.md5(config_str.encode()).hexdigest()[:8]


# Exploitation strategy defaults
DEFAULT_EXPLOITATION_THRESHOLD = 3  # Random runs before switching to exploitation
EXPLOITATION_NARROWING_FACTOR = 0.3  # How much to narrow continuous ranges around best


def generate_exploitation_config(
    best_config: ExperimentConfig,
    seed: Optional[int] = None,
) -> ExperimentConfig:
    """Generate a config near the best one found so far (exploitation phase).

    Narrows search space around the winning hyperparameters with controlled
    perturbation. Learning rate gets the tightest band since it's most sensitive.

    Args:
        best_config: The best experiment configuration found so far
        seed: Optional random seed for reproducibility

    Returns:
        A new ExperimentConfig near the best one with slight variation
    """
    if seed is not None:
        random.seed(seed)

    b = best_config.training
    l = best_config.lora

    # Exploit learning rate — narrow band around best (±30%)
    lr_low = max(1e-6, b.learning_rate * (1 - EXPLOITATION_NARROWING_FACTOR))
    lr_high = min(1e-2, b.learning_rate * (1 + EXPLOITATION_NARROWING_FACTOR))
    learning_rate = round(random.uniform(lr_low, lr_high), 8)

    # Keep batch size the same or try adjacent value (discrete)
    bs_idx = BATCH_SIZES.index(b.batch_size) if b.batch_size in BATCH_SIZES else 0
    bs_choices = [BATCH_SIZES[max(0, bs_idx - 1)], b.batch_size, BATCH_SIZES[min(len(BATCH_SIZES)-1, bs_idx + 1)]]
    batch_size = random.choice(bs_choices)

    # Gradient accumulation — same logic
    ga_idx = GRADIENT_ACCUMULATION.index(b.gradient_accumulation_steps) if b.gradient_accumulation_steps in GRADIENT_ACCUMULATION else 0
    ga_choices = [GRADIENT_ACCUMULATION[max(0, ga_idx - 1)], b.gradient_accumulation_steps, GRADIENT_ACCUMULATION[min(len(GRADIENT_ACCUMULATION)-1, ga_idx + 1)]]
    grad_accum = random.choice(ga_choices)

    # Warmup ratio — narrow around best
    warmup_low = max(0.0, b.warmup_ratio - EXPLOITATION_NARROWING_FACTOR * 0.1)
    warmup_high = min(0.2, b.warmup_ratio + EXPLOITATION_NARROWING_FACTOR * 0.1)
    warmup = round(random.uniform(warmup_low, warmup_high), 4)

    # Max seq length — keep same or try adjacent
    sl_idx = MAX_SEQ_LENGTHS.index(b.max_seq_length) if b.max_seq_length in MAX_SEQ_LENGTHS else 0
    sl_choices = [MAX_SEQ_LENGTHS[max(0, sl_idx - 1)], b.max_seq_length, MAX_SEQ_LENGTHS[min(len(MAX_SEQ_LENGTHS)-1, sl_idx + 1)]]
    max_seq = random.choice(sl_choices)

    training = TrainingParams(
        learning_rate=learning_rate,
        batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        warmup_ratio=warmup,
        max_seq_length=max_seq,
        quantization=getattr(b, 'quantization', 'none'),
    )

    # LoRA rank — keep same or try adjacent (discrete)
    r_idx = LORA_RANKS.index(l.r) if l.r in LORA_RANKS else 0
    r_choices = [LORA_RANKS[max(0, r_idx - 1)], l.r, LORA_RANKS[min(len(LORA_RANKS)-1, r_idx + 1)]]
    rank = random.choice(r_choices)

    # Alpha multiplier — keep same or try adjacent
    am_choices = list(ALPHA_MULTIPLIERS)
    if l.alpha // l.r in ALPHA_MULTIPLIERS:
        cur_am_idx = ALPHA_MULTIPLIERS.index(l.alpha // l.r)
        am_choices = [ALPHA_MULTIPLIERS[max(0, cur_am_idx - 1)], ALPHA_MULTIPLIERS[cur_am_idx], ALPHA_MULTIPLIERS[min(len(ALPHA_MULTIPLIERS)-1, cur_am_idx + 1)]]
    alpha_mult = random.choice(am_choices)

    # Dropout — narrow around best
    drop_low = max(0.0, l.dropout - EXPLOITATION_NARROWING_FACTOR * DROPOUT_RANGE[1])
    drop_high = min(DROPOUT_RANGE[1], l.dropout + EXPLOITATION_NARROWING_FACTOR * DROPOUT_RANGE[1])
    dropout = round(random.uniform(drop_low, drop_high), 2)

    # Target modules — keep best or try slightly different (70% chance to keep)
    if random.random() < 0.7:
        target_modules = l.target_modules
    else:
        target_modules = random.choice(TARGET_MODULES_OPTIONS)

    lora = LoRAParams(
        r=rank,
        alpha=rank * alpha_mult,
        dropout=dropout,
        target_modules=target_modules,
    )

    return ExperimentConfig(
        lora=lora,
        training=training,
        seed=seed if seed is not None else random.randint(0, 2**32 - 1),
    )


def generate_hybrid_config(
    run_number: int,
    best_config: Optional[ExperimentConfig] = None,
    threshold: int = DEFAULT_EXPLOITATION_THRESHOLD,
    seed: Optional[int] = None,
) -> ExperimentConfig:
    """Generate config using exploration→exploitation strategy.

    First `threshold` runs use pure random search (exploration). After that,
    generates configs near the best one found so far (exploitation).

    Args:
        run_number: Current run number (1-indexed)
        best_config: Best experiment configuration found so far (None for exploration phase)
        threshold: Number of random runs before switching to exploitation
        seed: Optional random seed

    Returns:
        ExperimentConfig — random during exploration, perturbed-best during exploitation
    """
    if run_number <= threshold or best_config is None:
        return generate_random_config(seed=seed)
    else:
        return generate_exploitation_config(best_config, seed=seed)
