import time
import numpy as np
import torch
from omnivoice import OmniVoice


class OmniVoiceEngine:
    def __init__(self):
        self.model = None

    def load_model(self):
        self.model = OmniVoice.from_pretrained(
            "k2-fsa/OmniVoice",
            device_map="cuda:0",
            dtype=torch.float16,
        )
        print(f"模型已成功載入至設備")

    def generate(self, **kwargs):
        if self.model is None:
            raise RuntimeError("模型尚未載入")

        # -------------------------
        # 加入RTF, TTFT計算
        # -------------------------
        request_start = time.perf_counter()
        audio_list = self.model.generate(**kwargs)
        first_audio_time = time.perf_counter()

        wav = audio_list[0]
        sr = 24000

        duration = len(wav) / sr
        print(f"音頻長度: {duration:.4f} 秒")

        ttft = first_audio_time - request_start
        print(f"TTFT: {ttft:.4f} 秒")

        rtf = inference_time / duration
        print(f"RTF: {rtf:.4f}")

        metrics = {
            "ttft": round(ttft, 4),
            "rtf": round(rtf, 4),
            "duration": round(duration, 4),
        }

        return wav, sr, metrics
