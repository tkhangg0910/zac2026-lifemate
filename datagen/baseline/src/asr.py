"""ASR baseline: qnguyen3/QUAN-Transcribe-1.0 (CTC trên EmbeddingGemma 2) và nguyenvulebinh/wav2vec2-bartpho.

QUAN dùng encoder google/embeddinggemma-2 (model gated: chấp nhận điều khoản trên HF rồi đặt HF_TOKEN).
BartPho là SpeechEncoderDecoder (wav2vec2 + BARTpho), chạy beam search, không cần token.
Cả hai trả text thường, không dấu câu; chỉ chuẩn hoá NFC + gộp khoảng trắng.
"""
from __future__ import annotations

import time
import unicodedata
import wave

SR = 16000


def audio_duration(wav_path: str) -> float:
    with wave.open(str(wav_path), "rb") as w:
        return w.getnframes() / w.getframerate()


def _norm_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


class ASR:
    def __init__(self, model: str = "qnguyen3/QUAN-Transcribe-1.0", device: str = "cuda",
                 use_lm: bool = False, beam_width: int = 32):
        import torch
        from quan_transcribe import QuanTranscribe

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self.use_lm, self.beam_width = use_lm, beam_width
        self.model = QuanTranscribe.from_pretrained(model, device=device, lm=use_lm)
        self.last_timing: dict = {}
        self.timings: dict[str, dict] = {}

    def warmup(self, wav_path: str) -> None:
        self.transcribe(wav_path)

    @staticmethod
    def _norm(text: str) -> str:
        return _norm_text(text)

    def transcribe(self, wav_path: str, bias_words: list[str] | None = None) -> list[str]:
        """-> [best]. bias_words chưa dùng (CTC không có initial_prompt). Ghi audio_load/audio_dur/asr vào last_timing."""
        from quan_transcribe.audio import load_audio

        t0 = time.perf_counter()
        wav = load_audio(str(wav_path))
        t1 = time.perf_counter()
        text = self.model.transcribe(wav, sample_rate=16000, use_lm=self.use_lm, beam_width=self.beam_width)
        t2 = time.perf_counter()
        self.last_timing = {"audio_load": t1 - t0, "audio_dur": len(wav) / 16000, "asr": t2 - t1}
        return [self._norm(text)]

    def transcribe_batch(self, wav_paths: list[str], chunk_size: int = 16) -> list[list[str]]:
        """Transcribe nhiều file, gom `chunk_size` audio mỗi lần gọi model (model tự chia forward theo batch_seconds).

        -> [[best], ...] đúng thứ tự đầu vào. Ghi `timings[path]` để agent lấy audio_dur/asr cho trace; thời gian
        của một chunk được chia đều cho các mẫu trong chunk (kèm `batch_n`), nên `asr/audio_dur` là RTF theo lô.
        """
        outs: list[list[str]] = []
        chunk_size = max(1, int(chunk_size))
        for i in range(0, len(wav_paths), chunk_size):
            chunk = [str(p) for p in wav_paths[i:i + chunk_size]]
            durs = [audio_duration(p) for p in chunk]
            t0 = time.perf_counter()
            texts = self.model.transcribe(chunk, sample_rate=16000, use_lm=self.use_lm, beam_width=self.beam_width)
            dt = time.perf_counter() - t0
            n = len(chunk)
            for p, d, text in zip(chunk, durs, texts):
                outs.append([self._norm(text)])
                self.timings[p] = {"audio_load": 0.0, "audio_dur": d, "asr": dt / n, "batch_n": n}
        if outs:
            self.last_timing = list(self.timings.values())[-1]
        return outs


class BartPhoASR:
    """nguyenvulebinh/wav2vec2-bartpho: wav2vec2 encoder + BARTpho decoder (SpeechEncoderDecoderModel).

    Beam search (mặc định 5), bỏ token timestamp >= vocab_size khi decode. Cùng giao diện với `ASR`
    (transcribe/transcribe_batch/warmup) để dùng thay thế bằng `cls: BartPhoASR` trong config.
    """

    def __init__(self, model: str = "nguyenvulebinh/wav2vec2-bartpho", device: str = "cuda",
                 use_lm: bool = False, beam_width: int = 5, max_length: int = 250, **_):
        import torch
        from transformers import AutoFeatureExtractor, AutoTokenizer, GenerationConfig, SpeechEncoderDecoderModel

        self.device = device
        self.dtype = torch.float16 if "cuda" in str(device) else torch.float32
        self.beam_width, self.max_length = max(1, int(beam_width)), max_length
        self.model = SpeechEncoderDecoderModel.from_pretrained(model, torch_dtype=self.dtype).to(device).eval()
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model)
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.ts_begin = self.tokenizer.vocab_size  # token timestamp luôn >= vocab_size
        self.generation_config = GenerationConfig(
            decoder_start_token_id=self.tokenizer.bos_token_id, max_length=max_length, num_beams=self.beam_width,
            no_repeat_ngram_size=4, num_return_sequences=1, early_stopping=True)
        self.last_timing: dict = {}
        self.timings: dict[str, dict] = {}

    def warmup(self, wav_path: str) -> None:
        self.transcribe(wav_path)

    @staticmethod
    def _norm(text: str) -> str:
        return _norm_text(text)

    @staticmethod
    def _load_audio(wav_path: str):
        """Đọc wav -> mono float32 16 kHz (soundfile), giống load_audio của QUAN."""
        import numpy as np
        import soundfile as sf

        wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if sr != SR:
            import torch
            import torch.nn.functional as F

            n = int(round(len(wav) * SR / sr))
            wav = F.interpolate(torch.from_numpy(wav)[None, None], size=n, mode="linear",
                                align_corners=False)[0, 0].numpy()
        return np.ascontiguousarray(wav)

    def _decode(self, ids: list[int]) -> str:
        """Bỏ token timestamp và cặp marker `< ... >` (dấu của language tag do model sinh ra)."""
        text = self.tokenizer.decode([t for t in ids if t < self.ts_begin], skip_special_tokens=True).strip()
        if text.startswith("<"):
            text = text[1:].lstrip()
        if text.endswith(">"):
            text = text[:-1].rstrip()
        return self._norm(text)

    def _generate(self, wavs: list) -> list[str]:
        import torch

        inp = self.feature_extractor.pad([{"input_values": w} for w in wavs], padding=True, return_tensors="pt")
        dec = self.tokenizer([""] * len(wavs), return_tensors="pt")["input_ids"][..., :-1].to(self.device)
        with torch.inference_mode():
            out = self.model.generate(
                inp["input_values"].to(self.device, dtype=self.dtype),
                attention_mask=inp["attention_mask"].to(self.device),
                decoder_input_ids=dec, generation_config=self.generation_config)
        return [self._decode(o.tolist()) for o in out]

    def _generate_oom_safe(self, wavs: list) -> list[str]:
        """OOM thì giảm đôi batch rồi thử lại (T4/4 GB); batch 1 vẫn lỗi thì raise."""
        import gc

        import torch

        try:
            return self._generate(wavs)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if len(wavs) <= 1:
                raise
            mid = len(wavs) // 2
            return self._generate_oom_safe(wavs[:mid]) + self._generate_oom_safe(wavs[mid:])

    def transcribe(self, wav_path: str, bias_words: list[str] | None = None) -> list[str]:
        """-> [best]. bias_words chưa dùng; ghi audio_load/audio_dur/asr vào last_timing."""
        t0 = time.perf_counter()
        wav = self._load_audio(wav_path)
        t1 = time.perf_counter()
        text = self._generate([wav])[0]
        t2 = time.perf_counter()
        self.last_timing = {"audio_load": t1 - t0, "audio_dur": len(wav) / SR, "asr": t2 - t1}
        return [text]

    def transcribe_batch(self, wav_paths: list[str], chunk_size: int = 16) -> list[list[str]]:
        """Transcribe nhiều file theo lô, cùng định dạng đầu ra và `timings[path]` như `ASR`."""
        outs: list[list[str]] = []
        chunk_size = max(1, int(chunk_size))
        for i in range(0, len(wav_paths), chunk_size):
            chunk = [str(p) for p in wav_paths[i:i + chunk_size]]
            wavs = [self._load_audio(p) for p in chunk]
            durs = [len(w) / SR for w in wavs]
            t0 = time.perf_counter()
            texts = self._generate_oom_safe(wavs)
            dt = time.perf_counter() - t0
            n = len(chunk)
            for p, d, text in zip(chunk, durs, texts):
                outs.append([text])
                self.timings[p] = {"audio_load": 0.0, "audio_dur": d, "asr": dt / n, "batch_n": n}
        if outs:
            self.last_timing = list(self.timings.values())[-1]
        return outs
