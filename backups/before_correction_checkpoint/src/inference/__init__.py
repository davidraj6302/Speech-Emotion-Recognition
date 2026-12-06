"""Inference registry, model loading, and unified SER + ASR prediction pipeline."""

from src.inference.predictor import ModelDescriptor, PredictionOutput, discover_available_models, predict_emotion
from src.inference.pipeline import CombinedAnalysisResult, run_combined_pipeline

__all__ = [
    "ModelDescriptor",
    "PredictionOutput",
    "discover_available_models",
    "predict_emotion",
    "CombinedAnalysisResult",
    "run_combined_pipeline",
]
