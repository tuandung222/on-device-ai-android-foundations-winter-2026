"""Verified SLM architecture configs and representative Android SoC profiles."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class DeviceProfile(BaseModel):
    """Representative reference SoC profile for Android memory/roofline modeling."""

    id: str
    display_name: str
    ram_gb: float = Field(gt=0)
    app_safe_budget_mib: float = Field(gt=0)
    memory_tech: str
    peak_bw_gbps: float = Field(gt=0)
    effective_decode_bw_ratio: float = Field(gt=0, le=1.0)
    peak_compute_tflops: float = Field(gt=0)
    sustained_tdp_watts: float = Field(gt=0)
    cpu_topology: str
    notes: str = ""

    @property
    def effective_decode_bw_gbps(self) -> float:
        return self.peak_bw_gbps * self.effective_decode_bw_ratio


class ModelSpec(BaseModel):
    """Decoder-only Transformer architecture specification from verified config.json."""

    name: str
    num_hidden_layers: int = Field(gt=0)
    hidden_size: int = Field(gt=0)
    num_attention_heads: int = Field(gt=0)
    num_key_value_heads: int = Field(gt=0)
    head_dim: int = Field(gt=0)
    vocab_size: int = Field(gt=0)
    total_params: int = Field(gt=0)
    tied_embeddings: bool = True
    sliding_window: int | None = Field(default=None, gt=0)
    local_to_global_ratio: int | None = Field(default=None, gt=0)
    source_note: str = ""

    @model_validator(mode="after")
    def _validate_gqa_heads(self) -> ModelSpec:
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        return self

    @property
    def embedding_params(self) -> int:
        """Total parameter count stored in token embedding / LM head tables."""
        per_table = self.vocab_size * self.hidden_size
        return per_table if self.tied_embeddings else 2 * per_table

    @property
    def non_embedding_params(self) -> int:
        """Transformer body parameters excluding token embedding / LM head tables."""
        return max(0, self.total_params - self.embedding_params)

    @property
    def global_attention_layers(self) -> int:
        """Number of layers holding full-context KV-cache."""
        if self.sliding_window is None or not self.local_to_global_ratio:
            return self.num_hidden_layers
        # Pattern: every (ratio + 1)-th layer (1-indexed: 6, 12, 18, 24) is global.
        return self.num_hidden_layers // (self.local_to_global_ratio + 1)

    @property
    def local_attention_layers(self) -> int:
        return self.num_hidden_layers - self.global_attention_layers


DEVICE_PROFILES: dict[str, DeviceProfile] = {
    "android_low_4gb": DeviceProfile(
        id="android_low_4gb",
        display_name="Android Low (4 GB LPDDR4X)",
        ram_gb=4.0,
        app_safe_budget_mib=1126.0,
        memory_tech="LPDDR4X",
        peak_bw_gbps=25.6,
        effective_decode_bw_ratio=0.65,
        peak_compute_tflops=1.5,
        sustained_tdp_watts=2.5,
        cpu_topology="2 Big + 6 Little",
        notes="Representative entry-level tier; aggressive lmkd pressure.",
    ),
    "android_mid_6gb": DeviceProfile(
        id="android_mid_6gb",
        display_name="Android Mid (6 GB LPDDR5)",
        ram_gb=6.0,
        app_safe_budget_mib=1843.0,
        memory_tech="LPDDR5",
        peak_bw_gbps=44.0,
        effective_decode_bw_ratio=0.70,
        peak_compute_tflops=8.0,
        sustained_tdp_watts=3.5,
        cpu_topology="1 Prime + 3 Big + 4 Little",
        notes="Representative mid-range tier; CPU/GPU hybrid execution common.",
    ),
    "android_flagship_12gb": DeviceProfile(
        id="android_flagship_12gb",
        display_name="Android Flagship (12 GB LPDDR5X)",
        ram_gb=12.0,
        app_safe_budget_mib=4096.0,
        memory_tech="LPDDR5X",
        peak_bw_gbps=68.0,
        effective_decode_bw_ratio=0.72,
        peak_compute_tflops=32.0,
        sustained_tdp_watts=5.0,
        cpu_topology="2 Prime + 6 Performance",
        notes="Representative flagship tier with dedicated Hexagon/APU NPU (no Little cores).",
    ),
}


# Architecture dimensions verified against HuggingFace model config.json files.
SMOL_MODEL_SPECS: dict[str, ModelSpec] = {
    "SmolLM2-135M": ModelSpec(
        name="SmolLM2-135M",
        num_hidden_layers=30,
        hidden_size=576,
        num_attention_heads=9,
        num_key_value_heads=3,
        head_dim=64,
        vocab_size=49152,
        total_params=134_515_008,
        tied_embeddings=True,
        source_note="HuggingFaceTB/SmolLM2-135M config.json (GQA 9:3)",
    ),
    "SmolLM2-360M": ModelSpec(
        name="SmolLM2-360M",
        num_hidden_layers=32,
        hidden_size=960,
        num_attention_heads=15,
        num_key_value_heads=5,
        head_dim=64,
        vocab_size=49152,
        total_params=361_821_120,
        tied_embeddings=True,
        source_note="HuggingFaceTB/SmolLM2-360M config.json (GQA 15:5)",
    ),
    "SmolLM2-1.7B": ModelSpec(
        name="SmolLM2-1.7B",
        num_hidden_layers=24,
        hidden_size=2048,
        num_attention_heads=32,
        num_key_value_heads=32,
        head_dim=64,
        vocab_size=49152,
        total_params=1_711_376_384,
        tied_embeddings=True,
        source_note="HuggingFaceTB/SmolLM2-1.7B config.json (MHA 32:32)",
    ),
    "Qwen2.5-0.5B": ModelSpec(
        name="Qwen2.5-0.5B",
        num_hidden_layers=24,
        hidden_size=896,
        num_attention_heads=14,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=151936,
        total_params=494_032_768,
        tied_embeddings=True,
        source_note="Qwen/Qwen2.5-0.5B config.json (GQA 14:2, padded vocab 151936)",
    ),
    "Qwen2.5-1.5B": ModelSpec(
        name="Qwen2.5-1.5B",
        num_hidden_layers=28,
        hidden_size=1536,
        num_attention_heads=12,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=151936,
        total_params=1_543_714_304,
        tied_embeddings=True,
        source_note="Qwen/Qwen2.5-1.5B config.json (GQA 12:2, padded vocab 151936)",
    ),
    "Gemma-3-1B": ModelSpec(
        name="Gemma-3-1B",
        num_hidden_layers=26,
        hidden_size=1152,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=256,
        vocab_size=262144,
        total_params=999_885_952,
        tied_embeddings=True,
        sliding_window=512,
        local_to_global_ratio=5,
        source_note=(
            "google/gemma-3-1b-it config.json (MQA 4:1, sliding_window=512, "
            "sliding_window_pattern=6: 4 global + 22 local)"
        ),
    ),
}
