from dataclasses import dataclass


@dataclass(frozen=True)
class QSAAttentionConfig:
    block_size: int = 4
    head_dim: int = 256
    fp32_output_for_bwd: bool = True
