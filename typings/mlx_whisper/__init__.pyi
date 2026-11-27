"""Minimal stubs for mlx-whisper: only what the model tests use."""

from typing import TypedDict

import numpy as np
import numpy.typing as npt

class _Transcript(TypedDict):
    text: str

def transcribe(
    audio: str | npt.NDArray[np.float32],
    *,
    path_or_hf_repo: str = ...,
    language: str | None = ...,
) -> _Transcript: ...
