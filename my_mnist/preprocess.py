"""
图像预处理模块
提供专业的图像预处理功能，支持多种输入类型
"""

from typing import Any, Dict, Optional

import numpy as np
import torch
from PIL import Image, ImageOps


def _to_numpy(image: Any) -> np.ndarray:
    """
    将图像转换为numpy数组
    
    Args:
        image: 输入图像，可以是numpy数组或PIL图像
        
    Returns:
        numpy数组格式的图像
        
    Raises:
        ValueError: 输入图像为空
        TypeError: 不支持的图像类型
    """
    if image is None:
        raise ValueError("输入图像为空")
    
    if isinstance(image, np.ndarray):
        return image
    
    if isinstance(image, Image.Image):
        return np.array(image)
    
    raise TypeError(f"不支持的图像类型: {type(image)!r}")


def _normalize_grayscale(array: np.ndarray) -> np.ndarray:
    """
    将图像归一化为单通道灰度图
    
    Args:
        array: 输入的numpy数组
        
    Returns:
        归一化后的灰度图像数组
    """
    # 处理RGBA图像（带有alpha通道）
    if array.ndim == 3 and array.shape[-1] == 4:
        alpha = array[..., 3:4] / 255.0
        rgb = array[..., :3].astype(np.float32)
        array = rgb * alpha + 255.0 * (1.0 - alpha)
    
    # 如果是彩色图像，转换为灰度
    if array.ndim == 3:
        array = array.mean(axis=2)
    
    return array.astype(np.uint8)


def _trim_foreground(array: np.ndarray, threshold: int = 20) -> np.ndarray:
    """
    裁剪前景区域（移除空白背景）
    
    Args:
        array: 输入图像数组
        threshold: 阈值，低于此值视为背景
        
    Returns:
        裁剪后的图像数组
    """
    # 找到前景区域的边界
    foreground_y, foreground_x = np.where(array > threshold)
    
    if len(foreground_x) == 0 or len(foreground_y) == 0:
        return array
    
    # 裁剪到前景区域
    return array[
        foreground_y.min() : foreground_y.max() + 1,
        foreground_x.min() : foreground_x.max() + 1,
    ]


def _resize_and_center(array: np.ndarray) -> np.ndarray:
    """
    将图像缩放到20x20并居中放置在28x28画布上
    
    Args:
        array: 输入图像数组
        
    Returns:
        居中缩放后的28x28图像
    """
    # 创建PIL图像
    image = Image.fromarray(array.astype(np.uint8))
    
    # 保持比例缩放到最大20x20
    image = ImageOps.contain(image, (20, 20))
    
    # 创建28x28的黑色画布
    canvas = Image.new("L", (28, 28), color=0)
    
    # 计算居中偏移
    offset = ((28 - image.width) // 2, (28 - image.height) // 2)
    
    # 将缩放后的图像粘贴到画布中央
    canvas.paste(image, offset)
    
    # 归一化到0-1
    return np.array(canvas, dtype=np.float32) / 255.0


def prepare_canvas_tensor(image: Any) -> torch.Tensor:
    """
    准备画布图像用于模型输入
    
    Args:
        image: 输入图像（来自画布绘制）
        
    Returns:
        形状为 (1, 1, 28, 28) 的PyTorch张量
    """
    # 转换为灰度图
    array = _normalize_grayscale(_to_numpy(image))
    
    # 反转颜色（画布是白底黑字，模型需要黑底白字）
    array = 255 - array
    
    # 居中缩放
    normalized = _resize_and_center(array)
    
    # 转换为张量并添加batch和channel维度
    return torch.tensor(normalized, dtype=torch.float32).unsqueeze(0).unsqueeze(0)


def prepare_uploaded_image_tensor(image: Any) -> torch.Tensor:
    """
    准备上传图像用于模型输入
    
    Args:
        image: 输入图像（来自文件上传）
        
    Returns:
        形状为 (1, 1, 28, 28) 的PyTorch张量
    """
    # 转换为灰度图
    array = _normalize_grayscale(_to_numpy(image))
    
    # 智能判断并反转颜色
    # 如果图像整体偏亮（白底），则反转颜色
    if array.mean() > 127:
        array = 255 - array
    
    # 裁剪前景区域
    array = _trim_foreground(array)
    
    # 居中缩放
    normalized = _resize_and_center(array)
    
    # 转换为张量并添加batch和channel维度
    return torch.tensor(normalized, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
