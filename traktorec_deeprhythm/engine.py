"""DeepRhythm-based BPM analysis engine wrapping DeepRhythmPredictor."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from traktorec.core.engines.base import AnalysisEngine, EngineResult


class DeepRhythmEngine(AnalysisEngine):
    """BPM detection using DeepRhythm CNN model."""

    name = "deeprhythm"
    capabilities = {"bpm"}
    requires = ["deeprhythm"]
    algorithm_type = "CNN"
    version_info = ""
    uses_gpu = True

    _predictor = None
    _init_lock = threading.Lock()

    def _get_predictor(self):
        if DeepRhythmEngine._predictor is None:
            with DeepRhythmEngine._init_lock:
                if DeepRhythmEngine._predictor is None:
                    from deeprhythm import DeepRhythmPredictor

                    try:
                        import torch

                        device = "cuda" if torch.cuda.is_available() else "cpu"
                    except ImportError:
                        device = "cpu"
                    DeepRhythmEngine._predictor = DeepRhythmPredictor(device=device)
        return DeepRhythmEngine._predictor

    def _predict_weighted(self, clips) -> EngineResult:
        """Run model on clips and compute weighted-mean BPM from softmax probabilities."""
        import torch

        predictor = self._get_predictor()
        from deeprhythm.audio_proc.hcqm import compute_hcqm

        input_batch = compute_hcqm(clips.to(device=predictor.device), *predictor.specs).permute(0, 3, 1, 2)

        predictor.model.eval()
        with torch.no_grad():
            outputs = predictor.model(input_batch.to(device=predictor.device))
            probs = torch.softmax(outputs, dim=1)
            mean_probs = probs.mean(dim=0).cpu().numpy()

        _BPM_MIN = 30
        peak_idx = int(np.argmax(mean_probs))
        _WINDOW = 2
        lo = max(0, peak_idx - _WINDOW)
        hi = min(len(mean_probs), peak_idx + _WINDOW + 1)
        window_probs = mean_probs[lo:hi]
        window_bpms = np.arange(lo, hi) + _BPM_MIN
        prob_sum = window_probs.sum()
        bpm = float(np.dot(window_bpms, window_probs) / prob_sum) if prob_sum > 0 else float(peak_idx + _BPM_MIN)
        confidence = float(mean_probs[peak_idx])

        return EngineResult(
            bpm=bpm,
            confidence=confidence,
            beats=None,
            downbeats=None,
            engine_name=self.name,
        )

    def analyze(
        self,
        filepath: str | Path,
        genre_range: dict,
    ) -> EngineResult:
        from deeprhythm.utils import load_and_split_audio

        clips = load_and_split_audio(str(filepath), sr=22050)
        if clips is None:
            return EngineResult(bpm=0.0, confidence=0.0, beats=None, downbeats=None, engine_name=self.name)
        return self._predict_weighted(clips)

    def analyze_from_audio(
        self,
        y: np.ndarray,
        sr: int,
        filepath: str | Path,
        genre_range: dict,
    ) -> EngineResult:
        import torch
        from deeprhythm.utils import split_audio

        audio_tensor = torch.from_numpy(y).float()
        clips = split_audio(audio_tensor, sr)
        if clips is None:
            return EngineResult(bpm=0.0, confidence=0.0, beats=None, downbeats=None, engine_name=self.name)
        return self._predict_weighted(clips)
