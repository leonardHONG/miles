from dataclasses import dataclass

@dataclass(frozen=True)
class HCConfig:
    channels: int = 2048
    lowrank: int = 256
    groups: int = 4
    eps: float = 1e-6
    dot_precision: str = "tf32"
    bwd_chunk_size: int = 4096
    fwd_chunk_size: int = 4096

    @property
    def width(self):
        return self.groups * self.channels
