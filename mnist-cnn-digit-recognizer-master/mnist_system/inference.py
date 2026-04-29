from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import torch

from mnist_system.model import SimpleCNN
from mnist_system.preprocess import (
    extract_editor_image,
    prepare_canvas_tensor,
    prepare_uploaded_image_tensor,
)


DEFAULT_MODEL_CANDIDATES = (
    "cnn_best_model_early_stopping.pth",
    "cnn_aug_best_model.pth",
)


def build_prediction_result(logits: torch.Tensor, top_k: int = 3) -> Dict[str, Any]:
    probabilities = torch.softmax(logits, dim=1)[0]
    top_probabilities, top_indices = torch.topk(probabilities, k=top_k)
    top_items = [
        {"digit": int(index), "probability": float(probability)}
        for probability, index in zip(top_probabilities.tolist(), top_indices.tolist())
    ]
    full_distribution = [
        {"digit": digit, "probability": float(probabilities[digit])}
        for digit in range(10)
    ]
    return {
        "prediction": top_items[0]["digit"],
        "confidence": top_items[0]["probability"],
        "top3": top_items,
        "probabilities": full_distribution,
    }


def format_prediction_markdown(result: Dict[str, Any]) -> str:
    top3_text = " | ".join(
        f"Top {rank}: {item['digit']} ({item['probability']:.2%})"
        for rank, item in enumerate(result["top3"], start=1)
    )
    return (
        f"## 预测结果: {result['prediction']}\n\n"
        f"置信度: {result['confidence']:.2%}\n\n"
        f"{top3_text}"
    )


def probabilities_for_plot(result: Dict[str, Any]) -> List[Dict[str, float]]:
    return [
        {"Digit": item["digit"], "Probability": item["probability"]}
        for item in result["probabilities"]
    ]


class DigitRecognizer:
    def __init__(self, model_path: str | Path | None = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = Path(model_path) if model_path else self._find_model_path()
        self.model = SimpleCNN().to(self.device)
        state_dict = torch.load(self.model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    @staticmethod
    def _find_model_path() -> Path:
        for candidate in DEFAULT_MODEL_CANDIDATES:
            path = Path(candidate)
            if path.exists():
                return path
        raise FileNotFoundError(
            "No trained model file was found. Expected one of: "
            + ", ".join(DEFAULT_MODEL_CANDIDATES)
        )

    def predict_tensor(self, tensor: torch.Tensor) -> Dict[str, Any]:
        with torch.no_grad():
            logits = self.model(tensor.to(self.device))
        return build_prediction_result(logits)

    def predict_uploaded_image(self, image: Any) -> Dict[str, Any]:
        tensor = prepare_uploaded_image_tensor(image)
        return self.predict_tensor(tensor)

    def predict_canvas(self, editor_value: Dict[str, Any]) -> Dict[str, Any]:
        image = extract_editor_image(editor_value)
        tensor = prepare_canvas_tensor(image)
        return self.predict_tensor(tensor)
