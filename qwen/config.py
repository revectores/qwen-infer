import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class QwenConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    rope_theta: float
    rms_norm_eps: float
    tie_word_embeddings: bool
    torch_dtype: str = "bfloat16"
    streaming_window_tokens: int = 1024
    streaming_sink_blocks: int = 1

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> "QwenConfig":
        with open(Path(model_dir) / "config.json") as f:
            raw = json.load(f)
        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            max_position_embeddings=raw["max_position_embeddings"],
            rope_theta=raw.get("rope_theta", 10000.0),
            rms_norm_eps=raw.get("rms_norm_eps", 1e-6),
            tie_word_embeddings=raw.get("tie_word_embeddings", False),
            torch_dtype=raw.get("torch_dtype", "bfloat16"),
            streaming_window_tokens=int(os.environ.get("QWEN_STREAMING_WINDOW_TOKENS", 1024)),
            streaming_sink_blocks=int(os.environ.get("QWEN_STREAMING_SINK_BLOCKS", 1)),
        )
