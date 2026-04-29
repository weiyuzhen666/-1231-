"""
手写数字识别系统 - 模块化包
基于PyTorch的CNN模型实现MNIST手写数字识别
"""

from .inference import DigitRecognizer, build_prediction_result

__all__ = ['DigitRecognizer', 'build_prediction_result']
