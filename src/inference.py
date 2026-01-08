"""
Inference - Real-time CSI activity recognition and CSV output

This module handles real-time inference of human activities from
WiFi CSI data and outputs predictions to a CSV file.

Pipeline:
    CSI Capture -> Feature Extraction -> Model Inference -> CSV Output
"""

import time
import csv
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Deque, Tuple
from collections import deque
import logging
import threading
import signal
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    WINDOW_SIZE,
    SMOOTHING_WINDOW,
    MIN_CONFIDENCE,
    RESULTS_CSV_PATH,
    CSV_COLUMNS,
    MODEL_PATH,
    SCALER_PATH,
    ACTIVITY_LABELS,
    N_CLASSES,
)
from src.csi_capture import CSICapture
from src.feature_extractor import FeatureExtractor
from src.classifier import PostureNet

logger = logging.getLogger(__name__)


class CSIInference:
    """
    Real-time CSI activity recognition.

    This class manages the inference pipeline from CSI capture to
    CSV output with temporal smoothing.
    """

    def __init__(self,
                 model_path: str = str(MODEL_PATH),
                 scaler_path: str = str(SCALER_PATH),
                 output_path: str = str(RESULTS_CSV_PATH),
                 smoothing_window: int = SMOOTHING_WINDOW,
                 device: str = 'cpu'):
        """
        Initialize inference pipeline.

        Args:
            model_path: Path to trained model
            scaler_path: Path to feature scaler
            output_path: Path for output CSV
            smoothing_window: Window size for majority voting
            device: Device for inference ('cpu' or 'cuda')
        """
        self.model_path = Path(model_path)
        self.scaler_path = Path(scaler_path)
        self.output_path = Path(output_path)
        self.smoothing_window = smoothing_window
        self.device = torch.device(device)

        # Initialize components
        self.model = None
        self.extractor = None
        self.capture = None

        # Buffers
        self.csi_buffer: Deque[np.ndarray] = deque(maxlen=WINDOW_SIZE)
        self.prediction_buffer: Deque[int] = deque(maxlen=smoothing_window)

        # State
        self._running = False
        self._csv_file = None
        self._csv_writer = None

        # Statistics
        self.total_predictions = 0
        self.start_time = None

    def load_model(self):
        """Load the trained model and scaler."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        # Load model
        checkpoint = torch.load(self.model_path, map_location=self.device)
        self.model = PostureNet(
            input_dim=checkpoint.get('input_dim', 1404),
            n_classes=checkpoint.get('n_classes', N_CLASSES)
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        logger.info(f"Model loaded from {self.model_path}")

        # Load scaler
        self.extractor = FeatureExtractor()
        if self.scaler_path.exists():
            self.extractor.load_scaler(str(self.scaler_path))
        else:
            logger.warning(f"Scaler not found: {self.scaler_path}, features won't be normalized")

    def _setup_csv(self):
        """Set up CSV output file."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Check if file exists to determine if we need header
        write_header = not self.output_path.exists()

        self._csv_file = open(self.output_path, 'a', newline='')
        self._csv_writer = csv.writer(self._csv_file)

        if write_header:
            self._csv_writer.writerow(CSV_COLUMNS)
            self._csv_file.flush()

        logger.info(f"CSV output: {self.output_path}")

    def _close_csv(self):
        """Close CSV file."""
        if self._csv_file:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None

    def add_csi_sample(self, amplitude: np.ndarray) -> bool:
        """
        Add a CSI amplitude sample to the buffer.

        Args:
            amplitude: Amplitude array for one packet

        Returns:
            True if buffer is full and ready for inference
        """
        self.csi_buffer.append(amplitude)
        return len(self.csi_buffer) >= WINDOW_SIZE

    def extract_features(self) -> np.ndarray:
        """
        Extract features from the current buffer.

        Returns:
            Feature vector of shape (1, feature_dim)
        """
        # Convert buffer to numpy array
        amplitude_data = np.array(list(self.csi_buffer))

        # Extract features (single window)
        features = self.extractor.extract_features(amplitude_data)

        # Normalize if scaler is available
        if self.extractor.is_fitted:
            features = self.extractor.scaler.transform(features.reshape(1, -1))
        else:
            features = features.reshape(1, -1)

        return features

    def predict(self, features: np.ndarray) -> Tuple[int, float, np.ndarray]:
        """
        Make prediction from features.

        Args:
            features: Feature vector of shape (1, feature_dim)

        Returns:
            Tuple of (predicted_class, confidence, all_probabilities)
        """
        with torch.no_grad():
            x = torch.FloatTensor(features).to(self.device)
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)

            predicted_class = torch.argmax(probs, dim=1).item()
            confidence = probs[0, predicted_class].item()
            all_probs = probs[0].cpu().numpy()

        return predicted_class, confidence, all_probs

    def apply_smoothing(self, prediction: int) -> int:
        """
        Apply temporal smoothing using majority voting.

        Args:
            prediction: Current prediction

        Returns:
            Smoothed prediction
        """
        self.prediction_buffer.append(prediction)

        if len(self.prediction_buffer) < self.smoothing_window:
            return prediction

        # Majority voting
        counts = np.bincount(list(self.prediction_buffer), minlength=N_CLASSES)
        return np.argmax(counts)

    def write_prediction(self,
                         timestamp: float,
                         predicted_class: int,
                         confidence: float,
                         probabilities: np.ndarray,
                         packets_processed: int,
                         inference_time_ms: float):
        """
        Write a prediction to the CSV file.

        Args:
            timestamp: Unix timestamp
            predicted_class: Predicted class ID
            confidence: Prediction confidence
            probabilities: Array of class probabilities
            packets_processed: Number of CSI packets in window
            inference_time_ms: Inference time in milliseconds
        """
        class_name = ACTIVITY_LABELS.get(predicted_class, "unknown")

        row = [
            timestamp,
            class_name,
            f"{confidence:.4f}",
        ]

        # Add per-class probabilities
        for i in range(N_CLASSES):
            row.append(f"{probabilities[i]:.4f}")

        row.extend([
            packets_processed,
            f"{inference_time_ms:.2f}",
        ])

        self._csv_writer.writerow(row)
        self._csv_file.flush()

        self.total_predictions += 1

    def run_inference_loop(self, duration: Optional[float] = None):
        """
        Run the main inference loop.

        Args:
            duration: Optional duration in seconds (None for indefinite)
        """
        if self.model is None:
            self.load_model()

        self._setup_csv()
        self._running = True
        self.start_time = time.time()

        # Initialize CSI capture
        self.capture = CSICapture()

        if not self.capture.setup_monitor_mode():
            logger.error("Failed to set up monitor mode")
            return

        self.capture.start_capture()

        logger.info("Starting inference loop...")

        try:
            for timestamp, amplitude in self.capture.stream_csi(duration=duration):
                if not self._running:
                    break

                # Add to buffer
                if self.add_csi_sample(amplitude):
                    # Buffer full - run inference
                    start_time = time.time()

                    features = self.extract_features()
                    pred_class, confidence, probs = self.predict(features)

                    # Apply smoothing
                    smoothed_class = self.apply_smoothing(pred_class)

                    inference_time = (time.time() - start_time) * 1000

                    # Write to CSV (use smoothed class but original confidence)
                    if confidence >= MIN_CONFIDENCE:
                        self.write_prediction(
                            timestamp=timestamp,
                            predicted_class=smoothed_class,
                            confidence=confidence,
                            probabilities=probs,
                            packets_processed=len(self.csi_buffer),
                            inference_time_ms=inference_time
                        )

                    # Log periodically
                    if self.total_predictions % 10 == 0:
                        class_name = ACTIVITY_LABELS.get(smoothed_class, "unknown")
                        logger.info(
                            f"Prediction #{self.total_predictions}: {class_name} "
                            f"(conf: {confidence:.2f}, time: {inference_time:.1f}ms)"
                        )

                    # Clear half the buffer for next window (50% overlap)
                    for _ in range(WINDOW_SIZE // 2):
                        if self.csi_buffer:
                            self.csi_buffer.popleft()

        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            self.stop()

    def stop(self):
        """Stop the inference loop."""
        self._running = False

        if self.capture:
            self.capture.stop_capture()
            stats = self.capture.get_statistics()
            logger.info(f"Capture stats: {stats}")

        self._close_csv()

        elapsed = time.time() - self.start_time if self.start_time else 0
        rate = self.total_predictions / elapsed if elapsed > 0 else 0

        logger.info(f"Inference stopped. Total predictions: {self.total_predictions}, "
                   f"Rate: {rate:.2f} Hz")

    def run_on_pcap(self, pcap_path: str):
        """
        Run inference on a pre-recorded PCAP file.

        Args:
            pcap_path: Path to PCAP file
        """
        from src.csi_parser import load_pcap_amplitudes

        if self.model is None:
            self.load_model()

        self._setup_csv()

        logger.info(f"Running inference on: {pcap_path}")

        # Load all amplitudes
        amplitudes = load_pcap_amplitudes(pcap_path)

        if len(amplitudes) == 0:
            logger.warning("No CSI data found in PCAP")
            return

        logger.info(f"Loaded {len(amplitudes)} CSI packets")

        # Process in windows
        n_windows = (len(amplitudes) - WINDOW_SIZE) // (WINDOW_SIZE // 2) + 1

        for i in range(n_windows):
            start_idx = i * (WINDOW_SIZE // 2)
            end_idx = start_idx + WINDOW_SIZE

            if end_idx > len(amplitudes):
                break

            window = amplitudes[start_idx:end_idx]

            # Simulate adding to buffer
            self.csi_buffer.clear()
            for amp in window:
                self.csi_buffer.append(amp)

            start_time = time.time()

            features = self.extract_features()
            pred_class, confidence, probs = self.predict(features)
            smoothed_class = self.apply_smoothing(pred_class)

            inference_time = (time.time() - start_time) * 1000

            # Use window index as timestamp proxy
            timestamp = time.time()

            if confidence >= MIN_CONFIDENCE:
                self.write_prediction(
                    timestamp=timestamp,
                    predicted_class=smoothed_class,
                    confidence=confidence,
                    probabilities=probs,
                    packets_processed=WINDOW_SIZE,
                    inference_time_ms=inference_time
                )

        self._close_csv()

        logger.info(f"Processed {self.total_predictions} windows, results saved to {self.output_path}")


def run_demo_inference(duration: float = 30.0):
    """
    Run a demo inference session.

    Args:
        duration: Duration in seconds
    """
    inference = CSIInference()

    # Set up signal handler for graceful shutdown
    def signal_handler(sig, frame):
        logger.info("Shutdown signal received")
        inference.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    inference.run_inference_loop(duration=duration)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    parser = argparse.ArgumentParser(description="CSI Activity Recognition Inference")
    parser.add_argument('--duration', '-d', type=float, default=None,
                       help='Inference duration in seconds (None for indefinite)')
    parser.add_argument('--pcap', '-p', default=None,
                       help='Run inference on PCAP file instead of live capture')
    parser.add_argument('--output', '-o', default=str(RESULTS_CSV_PATH),
                       help='Output CSV path')
    parser.add_argument('--model', '-m', default=str(MODEL_PATH),
                       help='Model path')

    args = parser.parse_args()

    inference = CSIInference(
        model_path=args.model,
        output_path=args.output
    )

    if args.pcap:
        inference.run_on_pcap(args.pcap)
    else:
        run_demo_inference(duration=args.duration)
