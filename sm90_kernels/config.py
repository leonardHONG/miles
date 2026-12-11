from dataclasses import dataclass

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
