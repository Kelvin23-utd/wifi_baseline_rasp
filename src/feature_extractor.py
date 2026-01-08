"""
Feature Extractor - Extract features from CSI amplitude data

This module implements the feature extraction pipeline for WiFi CSI
human activity recognition. Features are extracted from windowed
CSI amplitude data.

Feature categories:
1. Statistical: mean, std, max, min per subcarrier
2. Temporal: diff_mean, diff_std (motion indicators)
"""

import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Union
import logging
import pickle

from scipy import stats
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    WINDOW_SIZE,
    WINDOW_OVERLAP,
    WINDOW_STRIDE,
    N_VALID_SUBCARRIERS,
    FEATURE_TYPES,
    N_FEATURES_PER_SUBCARRIER,
    FEATURE_DIM,
    SCALER_PATH,
)

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Extract features from CSI amplitude data.

    This class handles windowing of CSI data and extraction of
    statistical and temporal features for activity recognition.
    """

    def __init__(self,
                 window_size: int = WINDOW_SIZE,
                 window_overlap: float = WINDOW_OVERLAP,
                 scaler: Optional[StandardScaler] = None):
        """
        Initialize feature extractor.

        Args:
            window_size: Number of packets per window
            window_overlap: Fraction of overlap between windows (0-1)
            scaler: Optional pre-fitted StandardScaler for normalization
        """
        self.window_size = window_size
        self.window_overlap = window_overlap
        self.window_stride = int(window_size * (1 - window_overlap))

        self.scaler = scaler
        self.is_fitted = scaler is not None

    def create_windows(self, amplitude_data: np.ndarray) -> np.ndarray:
        """
        Create overlapping windows from amplitude data.

        Args:
            amplitude_data: Array of shape (n_packets, n_subcarriers)

        Returns:
            Array of shape (n_windows, window_size, n_subcarriers)
        """
        n_packets, n_subcarriers = amplitude_data.shape

        if n_packets < self.window_size:
            logger.warning(f"Data too short for windowing: {n_packets} < {self.window_size}")
            # Pad with last values
            padding = np.tile(amplitude_data[-1:], (self.window_size - n_packets, 1))
            amplitude_data = np.vstack([amplitude_data, padding])
            n_packets = self.window_size

        # Calculate number of windows
        n_windows = (n_packets - self.window_size) // self.window_stride + 1

        # Create windows
        windows = np.zeros((n_windows, self.window_size, n_subcarriers))

        for i in range(n_windows):
            start = i * self.window_stride
            end = start + self.window_size
            windows[i] = amplitude_data[start:end]

        return windows

    def extract_statistical_features(self, window: np.ndarray) -> np.ndarray:
        """
        Extract statistical features from a single window.

        Args:
            window: Array of shape (window_size, n_subcarriers)

        Returns:
            Feature vector of shape (n_subcarriers * 4,) for mean, std, max, min
        """
        # Mean amplitude per subcarrier
        mean = np.mean(window, axis=0)

        # Standard deviation per subcarrier
        std = np.std(window, axis=0)

        # Max amplitude per subcarrier
        max_val = np.max(window, axis=0)

        # Min amplitude per subcarrier
        min_val = np.min(window, axis=0)

        return np.concatenate([mean, std, max_val, min_val])

    def extract_temporal_features(self, window: np.ndarray) -> np.ndarray:
        """
        Extract temporal (motion-related) features from a single window.

        Args:
            window: Array of shape (window_size, n_subcarriers)

        Returns:
            Feature vector of shape (n_subcarriers * 2,) for diff_mean, diff_std
        """
        # First difference (approximates derivative)
        diff = np.diff(window, axis=0)

        # Mean of absolute difference (motion indicator)
        diff_mean = np.mean(np.abs(diff), axis=0)

        # Std of difference (motion intensity/variability)
        diff_std = np.std(diff, axis=0)

        return np.concatenate([diff_mean, diff_std])

    def extract_features(self, window: np.ndarray) -> np.ndarray:
        """
        Extract all features from a single window.

        Args:
            window: Array of shape (window_size, n_subcarriers)

        Returns:
            Feature vector of shape (feature_dim,)
        """
        stat_features = self.extract_statistical_features(window)
        temporal_features = self.extract_temporal_features(window)

        return np.concatenate([stat_features, temporal_features])

    def process_amplitude_data(self,
                               amplitude_data: np.ndarray,
                               normalize: bool = True) -> np.ndarray:
        """
        Process raw amplitude data into feature vectors.

        Args:
            amplitude_data: Array of shape (n_packets, n_subcarriers)
            normalize: Whether to apply z-score normalization

        Returns:
            Feature matrix of shape (n_windows, feature_dim)
        """
        # Create windows
        windows = self.create_windows(amplitude_data)
        n_windows = windows.shape[0]

        logger.info(f"Created {n_windows} windows from {amplitude_data.shape[0]} packets")

        # Extract features for each window
        features = np.zeros((n_windows, FEATURE_DIM))

        for i in range(n_windows):
            features[i] = self.extract_features(windows[i])

        # Normalize if requested
        if normalize and self.scaler is not None:
            features = self.scaler.transform(features)
        elif normalize and not self.is_fitted:
            logger.warning("Scaler not fitted, skipping normalization")

        return features

    def fit_scaler(self, features: np.ndarray):
        """
        Fit the normalization scaler on training data.

        Args:
            features: Feature matrix of shape (n_samples, feature_dim)
        """
        self.scaler = StandardScaler()
        self.scaler.fit(features)
        self.is_fitted = True
        logger.info(f"Scaler fitted on {features.shape[0]} samples")

    def save_scaler(self, path: str = str(SCALER_PATH)):
        """Save the fitted scaler to disk."""
        if self.scaler is None:
            raise ValueError("Scaler not fitted")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'wb') as f:
            pickle.dump(self.scaler, f)

        logger.info(f"Scaler saved to {path}")

    def load_scaler(self, path: str = str(SCALER_PATH)):
        """Load a fitted scaler from disk."""
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Scaler not found: {path}")

        with open(path, 'rb') as f:
            self.scaler = pickle.load(f)

        self.is_fitted = True
        logger.info(f"Scaler loaded from {path}")


def process_pcap_to_features(pcap_path: str,
                             extractor: Optional[FeatureExtractor] = None,
                             normalize: bool = True) -> np.ndarray:
    """
    Process a PCAP file into feature vectors.

    Args:
        pcap_path: Path to PCAP file
        extractor: Optional FeatureExtractor instance
        normalize: Whether to normalize features

    Returns:
        Feature matrix of shape (n_windows, feature_dim)
    """
    from src.csi_parser import load_pcap_amplitudes

    # Load amplitude data
    amplitudes = load_pcap_amplitudes(pcap_path)

    if len(amplitudes) == 0:
        return np.array([])

    # Create extractor if not provided
    if extractor is None:
        extractor = FeatureExtractor()

    # Extract features
    features = extractor.process_amplitude_data(amplitudes, normalize=normalize)

    return features


def prepare_training_data(data_dir: str,
                          label_from_filename: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare training data from a directory of PCAP files.

    Args:
        data_dir: Directory containing PCAP files
        label_from_filename: Whether to extract label from filename
            (assumes format: {activity}_{timestamp}.pcap)

    Returns:
        Tuple of (features, labels)
    """
    from src.csi_parser import load_pcap_amplitudes

    data_dir = Path(data_dir)
    pcap_files = list(data_dir.glob("*.pcap"))

    if not pcap_files:
        raise ValueError(f"No PCAP files found in {data_dir}")

    logger.info(f"Found {len(pcap_files)} PCAP files")

    all_features = []
    all_labels = []

    extractor = FeatureExtractor()

    # First pass: collect all features for scaler fitting
    for pcap_path in pcap_files:
        amplitudes = load_pcap_amplitudes(str(pcap_path))

        if len(amplitudes) == 0:
            logger.warning(f"No data in {pcap_path.name}")
            continue

        features = extractor.process_amplitude_data(amplitudes, normalize=False)

        if len(features) == 0:
            continue

        # Extract label from filename
        if label_from_filename:
            activity = pcap_path.stem.split('_')[0]
            from config import get_activity_id
            label = get_activity_id(activity)
            if label < 0:
                logger.warning(f"Unknown activity in filename: {activity}")
                continue
        else:
            label = 0

        all_features.append(features)
        all_labels.extend([label] * len(features))

    if not all_features:
        raise ValueError("No valid data found")

    # Stack features
    X = np.vstack(all_features)
    y = np.array(all_labels)

    # Fit scaler and normalize
    extractor.fit_scaler(X)
    X = extractor.scaler.transform(X)

    # Save scaler
    extractor.save_scaler()

    logger.info(f"Prepared {X.shape[0]} samples with {X.shape[1]} features")
    logger.info(f"Class distribution: {np.bincount(y)}")

    return X, y


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Feature Extractor")
    parser.add_argument('--input', '-i', required=True,
                       help='Input PCAP file or directory')
    parser.add_argument('--output', '-o', default=None,
                       help='Output .npy file for features')
    parser.add_argument('--prepare-training', action='store_true',
                       help='Prepare training data from directory')

    args = parser.parse_args()

    input_path = Path(args.input)

    if args.prepare_training:
        if not input_path.is_dir():
            print("Error: --prepare-training requires a directory")
            sys.exit(1)

        X, y = prepare_training_data(str(input_path))
        print(f"Features shape: {X.shape}")
        print(f"Labels shape: {y.shape}")

        if args.output:
            np.savez(args.output, features=X, labels=y)
            print(f"Saved to {args.output}")

    else:
        if input_path.is_file():
            features = process_pcap_to_features(str(input_path))
            print(f"Extracted {features.shape[0]} feature vectors")
            print(f"Feature dimension: {features.shape[1]}")

            if args.output:
                np.save(args.output, features)
                print(f"Saved to {args.output}")
        else:
            print(f"File not found: {input_path}")
