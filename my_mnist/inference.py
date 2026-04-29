"""
推理模块
提供统一的预测接口，支持多种输入类型
"""

from pathlib import Path
from typing import Any, Dict, List

import torch

from .model import EnhancedCNN
from .preprocess import prepare_canvas_tensor, prepare_uploaded_image_tensor


DEFAULT_MODEL_PATH = "cnn_best_model.pth"


def build_prediction_result(logits: torch.Tensor, top_k: int = 3) -> Dict[str, Any]:
    """
    构建预测结果字典
    
    Args:
        logits: 模型输出的logits
        top_k: 返回前k个预测结果
        
    Returns:
        包含预测结果的字典
    """
    # 计算概率
    probabilities = torch.softmax(logits, dim=1)[0]
    
    # 获取Top-K预测
    top_probabilities, top_indices = torch.topk(probabilities, k=top_k)
    
    # 构建Top-K列表
    top_items = [
        {"digit": int(index), "probability": float(probability)}
        for probability, index in zip(top_probabilities.tolist(), top_indices.tolist())
    ]
    
    # 构建完整概率分布
    full_distribution = [
        {"digit": digit, "probability": float(probabilities[digit])}
        for digit in range(10)
    ]
    
    return {
        "prediction": top_items[0]["digit"],      # 最可能的数字
        "confidence": top_items[0]["probability"], # 置信度
        "top3": top_items,                        # Top-3预测结果
        "probabilities": full_distribution,        # 完整概率分布
    }


class DigitRecognizer:
    """
    手写数字识别器类
    
    提供统一的接口用于识别手写数字，支持：
    - 画布绘制的图像
    - 上传的图像文件
    - 直接输入的张量
    
    示例:
        recognizer = DigitRecognizer()
        result = recognizer.predict_canvas(canvas_image)
        print(f"预测结果: {result['prediction']}")
    """
    
    def __init__(self, model_path: str | Path | None = None):
        """
        初始化识别器
        
        Args:
            model_path: 模型文件路径，如果为None则自动查找
        """
        # 选择设备（GPU优先）
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {self.device}")
        
        # 设置模型路径
        if model_path:
            self.model_path = Path(model_path)
        else:
            self.model_path = self._find_model_path()
        
        # 加载模型
        self._load_model()
    
    @staticmethod
    def _find_model_path() -> Path:
        """
        自动查找模型文件
        
        Returns:
            模型文件路径
            
        Raises:
            FileNotFoundError: 找不到模型文件
        """
        # 尝试多个可能的模型文件
        candidates = [
            DEFAULT_MODEL_PATH,
            "cnn_best_model_early_stopping.pth",
            "../cnn_best_model.pth",
        ]
        
        for candidate in candidates:
            path = Path(candidate)
            if path.exists():
                return path
        
        raise FileNotFoundError(
            "找不到训练好的模型文件。请确保以下文件之一存在: "
            + ", ".join(candidates)
        )
    
    def _load_model(self) -> None:
        """加载预训练模型"""
        # 创建模型实例
        self.model = EnhancedCNN().to(self.device)
        
        # 加载模型权重
        state_dict = torch.load(self.model_path, map_location=self.device)
        
        # 处理可能的键名不匹配问题
        if 'model' in state_dict:
            state_dict = state_dict['model']
        
        self.model.load_state_dict(state_dict)
        
        # 设置为评估模式
        self.model.eval()
        
        print(f"模型加载成功: {self.model_path}")
    
    def predict_tensor(self, tensor: torch.Tensor) -> Dict[str, Any]:
        """
        预测张量输入
        
        Args:
            tensor: 形状为 (1, 1, 28, 28) 的张量
            
        Returns:
            预测结果字典
        """
        with torch.no_grad():
            logits = self.model(tensor.to(self.device))
        
        return build_prediction_result(logits)
    
    def predict_canvas(self, image: Any) -> Dict[str, Any]:
        """
        预测画布绘制的图像
        
        Args:
            image: 画布图像（可以是numpy数组或PIL图像）
            
        Returns:
            预测结果字典
        """
        tensor = prepare_canvas_tensor(image)
        return self.predict_tensor(tensor)
    
    def predict_uploaded_image(self, image: Any) -> Dict[str, Any]:
        """
        预测上传的图像
        
        Args:
            image: 上传的图像（可以是numpy数组或PIL图像）
            
        Returns:
            预测结果字典
        """
        tensor = prepare_uploaded_image_tensor(image)
        return self.predict_tensor(tensor)
