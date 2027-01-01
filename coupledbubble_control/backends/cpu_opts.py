from dataclasses import dataclass
from typing import Optional, Literal

@dataclass
class CPUOpts:
    batch_size: int = 32
    num_threads: Optional[int] = None
    fastmath: bool = False
    parallel: bool = True
    profile: bool = False