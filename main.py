#!/usr/bin/env python3
"""
WiFi CSI Human Activity Recognition - Main Entry Point

This is the main CLI entry point for the WiFi CSI HAR system.
It provides commands for data preparation, training, and inference.

Usage:
    python3 main.py --help                  # Show help
    python3 main.py --prepare-training      # Prepare training data from PCAPs
    python3 main.py --train                 # Train the model
    python3 main.py --inference             # Run real-time inference
    python3 main.py --test <pcap_file>      # Test on a PCAP file

Examples:
    # Prepare training data from collected PCAPs
    python3 main.py --prepare-training --data-dir data/raw

    # Train model on prepared data
    python3 main.py --train --epochs 50

    # Run real-time inference
    python3 main.py --inference --duration 60

    # Test on a recorded file
    python3 main.py --test data/raw/walking_20250107_120000.pcap
"""

import sys
import argparse
import logging
from pathlib import Path

# Add project directory to path
PROJECT_DIR = Path(__file__).parent.absolute()
sys.path.insert(0, str(PROJECT_DIR))

from config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODEL_PATH,
    RESULTS_CSV_PATH,
    N_EPOCHS,
    ensure_directories,
    ACTIVITY_LABELS,
)


def setup_logging(verbose: bool = False):
    """Set up logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def prepare_training_data(data_dir: str, output_file: str = None):
    """
    Prepare training data from PCAP files.

    Args:
        data_dir: Directory containing PCAP files
        output_file: Output .npz file path
    """
    from src.feature_extractor import prepare_training_data

    print("\n" + "="*50)
    print("  Preparing Training Data")
    print("="*50 + "\n")

    data_dir = Path(data_dir)
    if not data_dir.exists():
        print(f"Error: Data directory not found: {data_dir}")
        print("\nTo collect data, run:")
        print("  ./scripts/collect_data.sh empty 30")
        print("  ./scripts/collect_data.sh stationary 30")
        print("  ./scripts/collect_data.sh moving 30")
        return

    # List available files
    pcap_files = list(data_dir.glob("*.pcap"))
    if not pcap_files:
        print(f"Error: No PCAP files found in {data_dir}")
        return

    print(f"Found {len(pcap_files)} PCAP files:")
    for f in sorted(pcap_files):
        print(f"  - {f.name}")

    print("\nPreparing features...")
    X, y = prepare_training_data(str(data_dir))

    print(f"\nData prepared:")
    print(f"  Features shape: {X.shape}")
    print(f"  Labels shape: {y.shape}")
    print(f"  Class distribution:")
    import numpy as np
    for class_id, count in enumerate(np.bincount(y)):
        class_name = ACTIVITY_LABELS.get(class_id, f"class_{class_id}")
        print(f"    {class_name}: {count} samples")

    # Save to file
    if output_file is None:
        output_file = PROCESSED_DATA_DIR / "training_data.npz"

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    np.savez(output_file, features=X, labels=y)
    print(f"\nSaved to: {output_file}")


def train_model(data_file: str = None, epochs: int = N_EPOCHS, device: str = 'cpu'):
    """
    Train the PostureNet model.

    Args:
        data_file: Path to .npz file with training data
        epochs: Number of training epochs
        device: Device to train on ('cpu' or 'cuda')
    """
    import numpy as np
    from src.classifier import train_model as do_training

    print("\n" + "="*50)
    print("  Training PostureNet Model")
    print("="*50 + "\n")

    if data_file is None:
        data_file = PROCESSED_DATA_DIR / "training_data.npz"

    data_file = Path(data_file)
    if not data_file.exists():
        print(f"Error: Training data not found: {data_file}")
        print("\nRun --prepare-training first to prepare data.")
        return

    # Load data
    data = np.load(data_file)
    X = data['features']
    y = data['labels']

    print(f"Loaded training data:")
    print(f"  Features: {X.shape}")
    print(f"  Labels: {y.shape}")
    print(f"  Device: {device}")
    print(f"  Epochs: {epochs}")
    print()

    # Train
    model, history = do_training(X, y, n_epochs=epochs, device=device)

    print("\n" + "="*50)
    print("  Training Complete!")
    print("="*50)
    print(f"\n  Test Accuracy: {history['accuracy']:.4f}")
    print(f"  Model saved to: {MODEL_PATH}")


def run_inference(duration: float = None, output: str = None):
    """
    Run real-time inference.

    Args:
        duration: Inference duration in seconds
        output: Output CSV path
    """
    from src.inference import CSIInference

    print("\n" + "="*50)
    print("  Running Real-time Inference")
    print("="*50 + "\n")

    if not MODEL_PATH.exists():
        print(f"Error: Model not found: {MODEL_PATH}")
        print("\nRun --train first to train a model.")
        return

    output = output or str(RESULTS_CSV_PATH)

    print(f"Model: {MODEL_PATH}")
    print(f"Output: {output}")
    if duration:
        print(f"Duration: {duration}s")
    else:
        print("Duration: indefinite (Ctrl+C to stop)")
    print()

    inference = CSIInference(output_path=output)
    inference.run_inference_loop(duration=duration)


def test_on_file(pcap_file: str, output: str = None):
    """
    Test inference on a PCAP file.

    Args:
        pcap_file: Path to PCAP file
        output: Output CSV path
    """
    from src.inference import CSIInference

    print("\n" + "="*50)
    print("  Testing on PCAP File")
    print("="*50 + "\n")

    pcap_file = Path(pcap_file)
    if not pcap_file.exists():
        print(f"Error: PCAP file not found: {pcap_file}")
        return

    if not MODEL_PATH.exists():
        print(f"Error: Model not found: {MODEL_PATH}")
        print("\nRun --train first to train a model.")
        return

    output = output or str(RESULTS_CSV_PATH)

    print(f"Input: {pcap_file}")
    print(f"Model: {MODEL_PATH}")
    print(f"Output: {output}")
    print()

    inference = CSIInference(output_path=output)
    inference.run_on_pcap(str(pcap_file))

    print(f"\nResults saved to: {output}")


def show_status():
    """Show system status and data summary."""
    print("\n" + "="*50)
    print("  WiFi CSI HAR System Status")
    print("="*50 + "\n")

    # Check directories
    print("Directories:")
    for name, path in [("Raw data", RAW_DATA_DIR),
                       ("Processed", PROCESSED_DATA_DIR),
                       ("Models", MODEL_PATH.parent),
                       ("Results", RESULTS_CSV_PATH.parent)]:
        exists = path.exists() if isinstance(path, Path) else Path(path).exists()
        status = "OK" if exists else "Missing"
        print(f"  {name}: {path} [{status}]")

    # Check raw data
    print("\nCollected Data:")
    if RAW_DATA_DIR.exists():
        pcap_files = list(RAW_DATA_DIR.glob("*.pcap"))
        if pcap_files:
            for f in sorted(pcap_files)[:10]:
                size = f.stat().st_size / 1024  # KB
                print(f"  - {f.name} ({size:.1f} KB)")
            if len(pcap_files) > 10:
                print(f"  ... and {len(pcap_files) - 10} more files")
        else:
            print("  No PCAP files found")
    else:
        print("  Data directory not found")

    # Check model
    print("\nModel:")
    if MODEL_PATH.exists():
        import torch
        checkpoint = torch.load(MODEL_PATH, map_location='cpu')
        print(f"  Path: {MODEL_PATH}")
        print(f"  Input dim: {checkpoint.get('input_dim', 'unknown')}")
        print(f"  Classes: {checkpoint.get('n_classes', 'unknown')}")
    else:
        print("  Not trained yet")

    # Check results
    print("\nResults:")
    if RESULTS_CSV_PATH.exists():
        with open(RESULTS_CSV_PATH) as f:
            lines = sum(1 for _ in f) - 1  # Subtract header
        print(f"  File: {RESULTS_CSV_PATH}")
        print(f"  Predictions: {lines}")
    else:
        print("  No results yet")

    print()


def main():
    parser = argparse.ArgumentParser(
        description="WiFi CSI Human Activity Recognition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Prepare training data:
    python3 main.py --prepare-training --data-dir data/raw

  Train model:
    python3 main.py --train --epochs 50

  Run real-time inference:
    python3 main.py --inference --duration 60

  Test on PCAP file:
    python3 main.py --test data/raw/moving_20250107_120000.pcap

  Show system status:
    python3 main.py --status
        """
    )

    # Mode selection
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument('--prepare-training', action='store_true',
                           help='Prepare training data from PCAP files')
    mode_group.add_argument('--train', action='store_true',
                           help='Train the model')
    mode_group.add_argument('--inference', action='store_true',
                           help='Run real-time inference')
    mode_group.add_argument('--test', metavar='PCAP',
                           help='Test on a PCAP file')
    mode_group.add_argument('--status', action='store_true',
                           help='Show system status')

    # Options
    parser.add_argument('--data-dir', default=str(RAW_DATA_DIR),
                       help='Directory with PCAP files (for --prepare-training)')
    parser.add_argument('--epochs', type=int, default=N_EPOCHS,
                       help=f'Training epochs (default: {N_EPOCHS})')
    parser.add_argument('--duration', type=float, default=None,
                       help='Inference duration in seconds')
    parser.add_argument('--output', '-o', default=None,
                       help='Output file path')
    parser.add_argument('--device', default='cpu',
                       help='Device for training/inference (cpu or cuda)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')

    args = parser.parse_args()

    # Setup
    setup_logging(args.verbose)
    ensure_directories()

    # Execute command
    if args.prepare_training:
        prepare_training_data(args.data_dir, args.output)
    elif args.train:
        train_model(args.output, args.epochs, args.device)
    elif args.inference:
        run_inference(args.duration, args.output)
    elif args.test:
        test_on_file(args.test, args.output)
    elif args.status:
        show_status()


if __name__ == "__main__":
    main()
