#!/usr/bin/env python3
from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image


Image.MAX_IMAGE_PIXELS = None

DEFAULT_SAM_SERVICE_URL = "http://127.0.0.1:8765/infer"


def image_to_base64_jpeg(image: np.ndarray, *, quality: int = 95) -> str:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def decode_packed_masks_little(packed_b64: str, *, count: int, height: int, width: int) -> np.ndarray:
    packed = np.frombuffer(base64.b64decode(packed_b64), dtype=np.uint8)
    bits = np.unpackbits(packed, bitorder="little")[: count * height * width]
    if bits.size < count * height * width:
        raise ValueError(f"Packed mask is too short: got {bits.size} bits, need {count * height * width}")
    return bits.reshape(count, height, width).astype(bool)


@dataclass
class SamInferenceResult:
    mask: np.ndarray | None
    raw: dict[str, Any]
    prompt: str


class SamTextPromptClient:
    def __init__(self, service_url: str = DEFAULT_SAM_SERVICE_URL, *, timeout: float = 60.0):
        self.service_url = service_url
        self.timeout = timeout
        self.prompts = ("river", "water", "waterway", "canal", "river water", "water channel")

    def infer_best(self, rgb: np.ndarray, out_dir: Path | None = None) -> SamInferenceResult:
        best_mask: np.ndarray | None = None
        best_prompt = "river"
        best_raw: dict[str, Any] | None = None
        records: list[dict[str, Any]] = []
        with httpx.Client(timeout=self.timeout, trust_env=False) as client:
            for prompt in self.prompts:
                payload = {"image_jpeg_b64": image_to_base64_jpeg(rgb), "prompts": [prompt]}
                response = client.post(self.service_url, json=payload)
                response.raise_for_status()
                raw = response.json()
                records.append({"prompt": prompt, "raw": raw})
                mask = self._decode_response_mask(raw, image_shape=rgb.shape)
                pixels = 0 if mask is None else int(mask.sum())
                if mask is not None and (best_mask is None or pixels > int(best_mask.sum())):
                    best_mask = mask
                    best_prompt = prompt
                    best_raw = raw
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "fallback_summary.json").write_text(
                json.dumps(
                    {
                        "service_url": self.service_url,
                        "prompts_tried": list(self.prompts),
                        "best_prompt": best_prompt if best_mask is not None else None,
                        "records": records,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        return SamInferenceResult(mask=best_mask, raw=best_raw or {}, prompt=best_prompt)

    @staticmethod
    def _decode_response_mask(result: dict[str, Any], *, image_shape: tuple[int, int, int]) -> np.ndarray | None:
        height, width = image_shape[:2]
        combined: np.ndarray | None = None
        for prompt_result in result.get("results") or []:
            masks = prompt_result.get("masks")
            if not isinstance(masks, dict):
                continue
            count = int(masks.get("count") or 0)
            packed = masks.get("packed")
            if count <= 0 or not packed:
                continue
            decoded = decode_packed_masks_little(packed, count=count, height=height, width=width)
            prompt_mask = decoded.any(axis=0)
            combined = prompt_mask if combined is None else (combined | prompt_mask)
        return combined
