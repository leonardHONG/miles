from dataclasses import dataclass

@dataclass(frozen=True)
class HCConfig:
    channels: int = 2048
    lowrank: int = 256
    groups: int = 4
    eps: float = 1e-6
    # "bf16_split_bwd" uses IEEE forward and split BF16 backward.
    dot_precision: str = "tf32"  # "tf32", "ieee", "bf16_split", or "bf16_split_bwd"
    bwd_chunk_size: int = 4096
    fwd_chunk_size: int = 4096

    @property
    def width(self):
        return self.groups * self.channels

@dataclass(frozen=True)
class IndexerConfig:
    heads: int = 4
    dim: int = 128
    compress_ratio: int = 4
    block_topk: int = 512
    rope_theta: float = 10_000_000.0
    rotary_dim: int = 64
    eps: float = 1e-6
    q_chunk: int = 1024
    rope_rounding: str = "sglang"

    @property
    def token_topk(self):
        return self.block_topk * self.compress_ratio


@dataclass(frozen=True)
class QSAAttentionConfig:
    block_size: int = 4
    head_dim: int = 256
    fp32_output_for_bwd: bool = True
