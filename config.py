"""
WiFi CSI Human Activity Recognition - Configuration

This module contains all configuration settings for the WiFi CSI
human activity recognition system using Nexmon on Raspberry Pi 4.
"""

import os
from pathlib import Path

# =============================================================================
# PATHS
# =============================================================================

# Base directory (where this config file is located)
BASE_DIR = Path(__file__).parent.absolute()

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Model directory
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "posture_model.pth"
SCALER_PATH = MODELS_DIR / "feature_scaler.pkl"

# Results directory
RESULTS_DIR = BASE_DIR / "results"
RESULTS_CSV_PATH = RESULTS_DIR / "har_results.csv"

# =============================================================================
# WIFI CONFIGURATION
# =============================================================================

# WiFi channel settings
WIFI_CHANNEL = 36           # 5GHz channel (less interference)
WIFI_BANDWIDTH = 80         # MHz (80MHz gives 256 subcarriers)
WIFI_FREQUENCY = 5180       # MHz (channel 36)

# Packet transmission settings
PACKET_RATE = 100           # packets per second
PACKET_INTERVAL_MS = 10     # milliseconds between packets (1000/PACKET_RATE)
TX_MAC_ADDRESS = "AA:BB:CC:DD:EE:FF"  # Spoofed TX MAC for identification

# Network interface names
MONITOR_INTERFACE = "mon0"  # Monitor mode interface for CSI capture
WLAN_INTERFACE = "wlan0"    # Normal wireless interface

# =============================================================================
# CSI CONFIGURATION
# =============================================================================

# Nexmon CSI settings
N_SUBCARRIERS = 256         # Number of OFDM subcarriers (80MHz bandwidth)
N_ANTENNAS = 1              # Number of antenna pairs (simplified)
CSI_HEADER_SIZE = 18        # Nexmon CSI header size in bytes

# Null subcarrier indices to remove (edge subcarriers with no data)
NULL_SUBCARRIERS = list(range(0, 6)) + list(range(122, 134)) + list(range(250, 256))
VALID_SUBCARRIERS = [i for i in range(N_SUBCARRIERS) if i not in NULL_SUBCARRIERS]
N_VALID_SUBCARRIERS = len(VALID_SUBCARRIERS)  # ~234 valid subcarriers

# =============================================================================
# SIGNAL PROCESSING
# =============================================================================

# Windowing parameters
WINDOW_SIZE = 100           # Number of packets per window (~1 second at 100pps)
WINDOW_OVERLAP = 0.5        # 50% overlap between consecutive windows
WINDOW_STRIDE = int(WINDOW_SIZE * (1 - WINDOW_OVERLAP))  # 50 packets

# Filtering parameters
MOVING_AVG_WINDOW = 5       # Moving average filter window size
LOWPASS_CUTOFF_HZ = 20      # Optional lowpass filter cutoff

# =============================================================================
# FEATURE EXTRACTION
# =============================================================================

# Feature types to extract per subcarrier
FEATURE_TYPES = [
    "mean",         # Mean amplitude
    "std",          # Standard deviation
    "max",          # Maximum amplitude
    "min",          # Minimum amplitude
    "diff_mean",    # Mean of first difference (motion indicator)
    "diff_std",     # Std of first difference (motion intensity)
]

# Total feature dimension: valid_subcarriers × features_per_subcarrier
N_FEATURES_PER_SUBCARRIER = len(FEATURE_TYPES)
FEATURE_DIM = N_VALID_SUBCARRIERS * N_FEATURES_PER_SUBCARRIER  # ~1404

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

# Activity classes
ACTIVITY_LABELS = {
    0: "empty",         # No person in detection zone
    1: "stationary",    # Person standing/sitting still
    2: "moving",        # Person walking/moving around
}
N_CLASSES = len(ACTIVITY_LABELS)

# PostureNet architecture
HIDDEN_DIMS = [512, 256, 128]  # Hidden layer dimensions
DROPOUT_RATE = 0.3             # Dropout probability
USE_BATCH_NORM = True          # Use batch normalization

# Training parameters
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
BATCH_SIZE = 32
N_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10

# Data split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# =============================================================================
# INFERENCE CONFIGURATION
# =============================================================================

# Temporal smoothing
SMOOTHING_WINDOW = 5        # Number of predictions for majority voting
MIN_CONFIDENCE = 0.5        # Minimum confidence to report prediction

# Update rate
INFERENCE_RATE_HZ = 2       # Target inference rate (with 50% overlap)

# =============================================================================
# DATA COLLECTION
# =============================================================================

# Recording settings
DEFAULT_RECORDING_DURATION = 30  # seconds
PCAP_BUFFER_SIZE = 65536         # tcpdump buffer size

# Labeling
COLLECTION_ACTIVITIES = ["empty", "stationary", "moving"]
RECORDINGS_PER_ACTIVITY = 5

# =============================================================================
# LOGGING
# =============================================================================

DEBUG_MODE = False
LOG_LEVEL = "INFO"

# CSV output format
CSV_COLUMNS = [
    "timestamp",
    "predicted_class",
    "confidence",
    "empty_prob",
    "stationary_prob",
    "moving_prob",
    "packets_processed",
    "inference_time_ms",
]


def ensure_directories():
    """Create all required directories if they don't exist."""
    for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR,
                      MODELS_DIR, RESULTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def get_activity_name(class_id: int) -> str:
    """Get activity name from class ID."""
    return ACTIVITY_LABELS.get(class_id, "unknown")


def get_activity_id(activity_name: str) -> int:
    """Get class ID from activity name."""
    for class_id, name in ACTIVITY_LABELS.items():
        if name == activity_name:
            return class_id
    return -1


if __name__ == "__main__":
    # Print configuration summary
    print("WiFi CSI HAR Configuration")
    print("=" * 50)
    print(f"Base directory: {BASE_DIR}")
    print(f"WiFi channel: {WIFI_CHANNEL} ({WIFI_BANDWIDTH}MHz)")
    print(f"Subcarriers: {N_VALID_SUBCARRIERS} (of {N_SUBCARRIERS})")
    print(f"Window size: {WINDOW_SIZE} packets")
    print(f"Feature dimension: {FEATURE_DIM}")
    print(f"Classes: {N_CLASSES} - {list(ACTIVITY_LABELS.values())}")
    print(f"Model architecture: {FEATURE_DIM} -> {HIDDEN_DIMS} -> {N_CLASSES}")
