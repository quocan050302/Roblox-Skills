"""Optional isolated external-venv voice backend adapter (e.g. Qwen3-TTS / Chatterbox / MLX).

Never pollutes the core Kokoro venv or auto-downloads multi-GB weights.
"""
import json
import os
import subprocess
from typing import Any, Dict, List, Optional
import numpy as np
from scipy.io import wavfile

from . import VoiceBackend, SynthesisRequest, SynthesisResult


class ExternalVenvBackend(VoiceBackend):
    name = 'external'

    def __init__(self, cmd_template: Optional[str] = None):
        self.cmd_template = cmd_template or os.environ.get('BLOX_EXTERNAL_VOICE_CMD', '')

    def list_profiles(self) -> List[Dict[str, Any]]:
        return []

    def healthcheck(self) -> Dict[str, Any]:
        return {
            'backend': self.name,
            'configured': bool(self.cmd_template),
            'ready': bool(self.cmd_template),
            'note': 'Runs user-configured isolated venv hook; no default weights bundled.',
        }

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        if not self.cmd_template:
            raise RuntimeError('ExternalVenvBackend not configured (set --external-cmd or BLOX_EXTERNAL_VOICE_CMD)')
        import tempfile
        with tempfile.TemporaryDirectory(prefix='rbx_ext_voice_') as td:
            req_p = os.path.join(td, 'request.json')
            out_wav = os.path.join(td, 'out.wav')
            out_words = os.path.join(td, 'words.json')
            with open(req_p, 'w', encoding='utf8') as fh:
                json.dump(request.__dict__, fh)
            cmd = (
                self.cmd_template
                .replace('{request}', req_p)
                .replace('{wav}', out_wav)
                .replace('{words}', out_words)
                .replace('{project}', td)
            )
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f'External voice hook failed ({r.returncode}): {r.stderr[:400]}')
            if not os.path.exists(out_wav):
                raise RuntimeError('External voice hook did not produce out.wav')
            sr, raw = wavfile.read(out_wav)
            a = raw.astype(np.float32) / (32768.0 if raw.dtype == np.int16 else 1.0)
            if a.ndim > 1:
                a = a.mean(axis=1)
            words = json.load(open(out_words, encoding='utf8')) if os.path.exists(out_words) else []
            return SynthesisResult(
                audio=a,
                sample_rate=int(sr),
                words=words,
                provenance='external',
                backend=self.name,
                model_revision='external',
                voice_spec={'voice_id': request.voice_id},
            )
