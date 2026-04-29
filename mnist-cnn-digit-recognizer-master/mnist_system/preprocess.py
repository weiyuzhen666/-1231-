from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch
from PIL import Image, ImageOps


def _to_numpy(image: Any) -> np.ndarray:
    if image is None:
        raise ValueError("Input image is empty.")
    if isinstance(image, np.ndarray):
        array = image
    elif isinstance(image, Image.Image):
        array = np.array(image)
    else:
        raise TypeError(f"Unsupported image type: {type(image)!r}")
    return array


def extract_editor_image(editor_value: Optional[Dict[str, Any]]) -> np.ndarray:
    if not editor_value:
        raise ValueError("Canvas is empty.")
    for key in ("composite", "background"):
        value = editor_value.get(key)
        if value is not None:
            return _to_numpy(value)
    layers = editor_value.get("layers") or []
    if layers:
        return _to_numpy(layers[-1])
    raise ValueError("Canvas does not contain drawable content.")


def _normalize_grayscale(array: np.ndarray) -> np.ndarray:
    if array.ndim == 3 and array.shape[-1] == 4:
        alpha = array[..., 3:4] / 255.0
        rgb = array[..., :3].astype(np.float32)
        array = rgb * alpha + 255.0 * (1.0 - alpha)
    if array.ndim == 3:
        array = array.mean(axis=2)
    array = array.astype(np.uint8)
    return array


def _resize_and_center(array: np.ndarray) -> np.ndarray:
    image = Image.fromarray(array.astype(np.uint8))
    image = ImageOps.contain(image, (20, 20))
    canvas = Image.new("L", (28, 28), color=0)
    offset = ((28 - image.width) // 2, (28 - image.height) // 2)
    canvas.paste(image, offset)
    return np.array(canvas, dtype=np.float32) / 255.0


def _trim_foreground(array: np.ndarray, threshold: int = 20) -> np.ndarray:
    foreground_y, foreground_x = np.where(array > threshold)
    if len(foreground_x) == 0 or len(foreground_y) == 0:
        return array
    return array[
        foreground_y.min() : foreground_y.max() + 1,
        foreground_x.min() : foreground_x.max() + 1,
    ]


def prepare_uploaded_image_tensor(image: Any) -> torch.Tensor:
    array = _normalize_grayscale(_to_numpy(image))
    if array.mean() > 127:
        array = 255 - array
    array = _trim_foreground(array)
    normalized = _resize_and_center(array)
    return torch.tensor(normalized, dtype=torch.float32).unsqueeze(0).unsqueeze(0)


def prepare_canvas_tensor(image: Any) -> torch.Tensor:
    array = _normalize_grayscale(_to_numpy(image))
    array = 255 - array
    normalized = _resize_and_center(array)
    return torch.tensor(normalized, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
