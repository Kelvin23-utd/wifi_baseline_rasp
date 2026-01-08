"""
WiFi CSI Human Activity Recognition - Source Package

This package contains the core modules for WiFi CSI-based
human activity recognition using Nexmon on Raspberry Pi 4.
"""

from .csi_parser import CSIParser
from .csi_capture import CSICapture
from .feature_extractor import FeatureExtractor
from .classifier import PostureNet, PostureNetTrainer
from .inference import CSIInference

__all__ = [
    "CSIParser",
    "CSICapture",
    "FeatureExtractor",
    "PostureNet",
    "PostureNetTrainer",
    "CSIInference",
]
