"""
Bedrock Evaluation System for MedHallu

A comprehensive evaluation system for benchmarking AWS Bedrock-hosted models
on the MedHallu medical hallucination detection dataset.
"""

from .bedrock_model_invoker import (
    BedrockModelInvoker,
    BedrockModelConfig,
    ModelFamily,
    ModelType,
    get_model_config,
    PREDEFINED_MODELS
)

__version__ = "1.0.0"
__author__ = "MedHallu Contributors"

__all__ = [
    'BedrockModelInvoker',
    'BedrockModelConfig',
    'ModelFamily',
    'ModelType',
    'get_model_config',
    'PREDEFINED_MODELS'
]
