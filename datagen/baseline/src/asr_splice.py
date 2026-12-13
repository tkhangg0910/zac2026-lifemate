"""ASR splice: gipformer1.5 fine-tune (sherpa-onnx, CPU) làm transcript gốc, PhoWhisper-medium fine-tune (GPU) làm
donor; chỗ hai bên lệch nhau mà từ của PhoWhisper trông như tiếng nước ngoài thì lấy từ của PhoWhisper
(`splice.py`, chép nguyên từ zalo-ai-challenge/asr/splice.py: CV 5-fold WER 8.9, term recall 76.5).

Dùng trong config: `asr: {cls: src.asr_splice:SpliceASR, ...}`. Cùng giao diện với BartPhoASR (transcribe,
transcribe_batch, warmup, timings) nên chạy được với --asr-batch của src.main.
"""
from __future__ import annotations

import os
from pathlib import Path

from src.asr import SR, BartPhoASR, _norm_text


class SpliceASR(BartPhoASR):
    def __init__(self, gipformer: str = "zalo101/gipformer1.5-zac-ft",
                 phowhisper: str = "zalo101/phowhisper-medium-zac-ft", device: str = "cuda", int8: bool = False,
                 num_threads: int = 8, max_new_tokens: int = 160, num_beams: int = 1,
                 max_disagreement: float = 0.6, **_):
        import sherpa_onnx
        import torch
        from huggingface_hub import snapshot_download
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        d = Path(gipformer) if Path(gipformer).is_dir() else Path(snapshot_download(
            gipformer, allow_patterns=["*.onnx", "tokens.txt", "bpe.model"]))
        sfx = ".int8.onnx" if int8 else ".onnx"
        self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / f"encoder{sfx}"), decoder=str(d / f"decoder{sfx}"), joiner=str(d / f"joiner{sfx}"),
            tokens=str(d / "tokens.txt"), num_threads=min(int(num_threads), os.cpu_count() or 1), sample_rate=SR,
            feature_dim=80, decoding_method="greedy_search")
        self.device = device
        self.dtype = torch.bfloat16 if "cuda" in str(device) else torch.float32
        self.proc = WhisperProcessor.from_pretrained(phowhisper)
        self.whisper = WhisperForConditionalGeneration.from_pretrained(phowhisper, torch_dtype=self.dtype).to(device).eval()
        self.max_new_tokens, self.num_beams, self.max_disagreement = max_new_tokens, num_beams, max_disagreement
        self.last_timing: dict = {}
        self.timings: dict[str, dict] = {}

    def _gipformer(self, wavs: list) -> list[str]:
        streams = []
        for w in wavs:
            st = self.rec.create_stream()
            st.accept_waveform(SR, w)
            streams.append(st)
        self.rec.decode_streams(streams)
        return [st.result.text.strip().lower() for st in streams]

    def _phowhisper(self, wavs: list) -> list[str]:
        import torch

        # giống ft_whisper.py: feature_extractor rồi generate greedy (lúc CV ra 10.3 WER)
        x = self.proc.feature_extractor(wavs, sampling_rate=SR, return_tensors="pt").input_features
        x = x.to(self.device, self.dtype)
        with torch.inference_mode():
            # PhoWhisper train không có token timestamp: decode có timestamp sẽ sinh quá đoạn nói
            ids = self.whisper.generate(x, language="vi", task="transcribe", return_timestamps=False,
                                        max_new_tokens=self.max_new_tokens, num_beams=self.num_beams, do_sample=False)
        return self.proc.batch_decode(ids, skip_special_tokens=True)

    def _generate(self, wavs: list) -> list[str]:
        from splice import splice

        base, donor = self._gipformer(wavs), self._phowhisper(wavs)
        return [_norm_text(splice(b, {"hyp": d}, self.max_disagreement)[0]) for b, d in zip(base, donor)]
