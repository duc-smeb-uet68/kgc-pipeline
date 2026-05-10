"""Central configuration for the SocraticKG pipeline.

All settings are loaded from environment variables. Set them before
running, e.g. via a `.env` file (see `.env.example`) or the shell:

    export MODEL_NAME="Qwen/Qwen3-14B"
"""

import os
from pathlib import Path

import torch


# -----------------------------------------------------------------------------
# Model configuration
# -----------------------------------------------------------------------------
MODEL_NAME: str = os.environ.get("MODEL_NAME", "Qwen/Qwen3-14B")
SYSTEM_PROMPT: str = os.environ.get("SYSTEM_PROMPT", "Bạn là một AI assistant hữu ích. Hãy luôn tuân thủ nghiêm ngặt các định dạng JSON được yêu cầu.")

# Device and dtype
DEVICE_MAP: str = os.environ.get("DEVICE_MAP", "auto")
_dtype_str = os.environ.get("TORCH_DTYPE", "bfloat16")
TORCH_DTYPE = getattr(torch, _dtype_str, torch.bfloat16)

# Generation hyperparameters
MAX_NEW_TOKENS: int = int(os.environ.get("MAX_NEW_TOKENS", "16000"))
TEMPERATURE: float = float(os.environ.get("TEMPERATURE", "0.6"))

# -----------------------------------------------------------------------------
# Embedding model used for canonicalization clustering
# -----------------------------------------------------------------------------
EMBEDDING_MODEL: str = os.environ.get(
    "EMBEDDING_MODEL", "dangvantuan/vietnamese-embedding"
)


# -----------------------------------------------------------------------------
# Canonicalization hyperparameters
# -----------------------------------------------------------------------------
CLUSTER_SIZE: int = int(os.environ.get("CLUSTER_SIZE", "128"))
TOP_K_CANDIDATES: int = int(os.environ.get("TOP_K_CANDIDATES", "16"))


# -----------------------------------------------------------------------------
# Output paths (overridable via CLI)
# -----------------------------------------------------------------------------
DEFAULT_OUTPUT_DIR: Path = Path(os.environ.get("SOKG_OUTPUT_DIR", "outputs/SoKG"))


def build_output_dirs(base: Path) -> dict:
    """Create the standard subdirectory layout under `base` and return handles."""
    dirs = {
        "qa": base / "QA",
        "raw_triples": base / "Raw_Triples",
        "final_triples": base / "Aggregated_Triples",
        "usage": base / "Usage",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs
