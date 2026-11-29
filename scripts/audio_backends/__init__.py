"""Pluggable voice backend protocol for roblox-animation Voice Studio."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class SynthesisRequest:
    text: str
    voice_id: str
    speed: float = 1.0
    locale: str = 'en-US'
    emotion: str = 'neutral'
    device: str = 'cpu'
    trim: bool = True


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    words: List[List[Any]]
    provenance: str  # 'native_kokoro' | 'estimated' | 'aligned' | 'external'
    backend: str
    model_revision: str
    voice_spec: Dict[str, Any] = field(default_factory=dict)


class VoiceBackend:
    name: str = 'base'

    def list_profiles(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def healthcheck(self) -> Dict[str, Any]:
        raise NotImplementedError

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        raise NotImplementedError
