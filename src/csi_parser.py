"""
CSI Parser - Parse Nexmon CSI data from PCAP files

This module handles parsing of WiFi CSI data captured using Nexmon
on Raspberry Pi 4 with BCM43455 chipset.

Nexmon CSI Frame Format:
- Header (18 bytes):
  - Magic number (2 bytes): 0x1111
  - RSSI (1 byte): Signed dBm
  - Frame control (2 bytes)
  - Source MAC (6 bytes)
  - Sequence number (2 bytes)
  - Core/Spatial stream (2 bytes)
  - Channel spec (2 bytes)
  - Chip version (1 byte)
- CSI Data (variable):
  - Complex samples: [I, Q] pairs as int16
  - Number of samples depends on bandwidth (256 for 80MHz)
"""

import struct
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Generator
import logging

try:
    from scapy.all import rdpcap, UDP
except ImportError:
    rdpcap = None
    UDP = None

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    N_SUBCARRIERS,
    CSI_HEADER_SIZE,
    NULL_SUBCARRIERS,
    VALID_SUBCARRIERS,
    MOVING_AVG_WINDOW,
)

logger = logging.getLogger(__name__)


class CSIParser:
    """
    Parser for Nexmon CSI data.

    Extracts CSI amplitude information from PCAP files or raw bytes
    captured using Nexmon on Raspberry Pi 4.
    """

    # Nexmon magic number for CSI frames
    NEXMON_MAGIC = 0x1111

    def __init__(self, n_subcarriers: int = N_SUBCARRIERS):
        """
        Initialize CSI parser.

        Args:
            n_subcarriers: Number of OFDM subcarriers (256 for 80MHz)
        """
        self.n_subcarriers = n_subcarriers
        self.valid_subcarriers = VALID_SUBCARRIERS
        self.null_subcarriers = NULL_SUBCARRIERS

    def parse_csi_header(self, data: bytes) -> dict:
        """
        Parse Nexmon CSI header.

        Args:
            data: Raw bytes containing CSI frame (at least 18 bytes)

        Returns:
            Dictionary with header fields
        """
        if len(data) < CSI_HEADER_SIZE:
            raise ValueError(f"Data too short for CSI header: {len(data)} < {CSI_HEADER_SIZE}")

        # Unpack header fields
        magic = struct.unpack('<H', data[0:2])[0]
        rssi = struct.unpack('<b', data[2:3])[0]  # Signed byte
        fc = struct.unpack('<H', data[3:5])[0]
        src_mac = data[5:11].hex(':')
        seq_num = struct.unpack('<H', data[11:13])[0]
        core_spatial = struct.unpack('<H', data[13:15])[0]
        chan_spec = struct.unpack('<H', data[15:17])[0]
        chip_version = struct.unpack('<B', data[17:18])[0]

        return {
            'magic': magic,
            'rssi': rssi,
            'frame_control': fc,
            'src_mac': src_mac,
            'seq_num': seq_num,
            'core_spatial': core_spatial,
            'chan_spec': chan_spec,
            'chip_version': chip_version,
        }

    def parse_csi_data(self, data: bytes) -> np.ndarray:
        """
        Parse CSI complex values from raw bytes.

        Args:
            data: Raw bytes containing CSI frame (header + CSI data)

        Returns:
            Complex numpy array of shape (n_subcarriers,)
        """
        if len(data) < CSI_HEADER_SIZE:
            raise ValueError(f"Data too short: {len(data)}")

        # Skip header
        csi_bytes = data[CSI_HEADER_SIZE:]

        # Expected CSI data size: 2 bytes (I) + 2 bytes (Q) per subcarrier
        expected_size = self.n_subcarriers * 4

        if len(csi_bytes) < expected_size:
            # Pad with zeros if data is short
            csi_bytes = csi_bytes + bytes(expected_size - len(csi_bytes))

        # Parse as int16 I/Q pairs
        iq_values = np.frombuffer(csi_bytes[:expected_size], dtype=np.int16)

        # Reshape to (n_subcarriers, 2) - [I, Q] pairs
        iq_values = iq_values.reshape(-1, 2)

        # Convert to complex
        csi_complex = iq_values[:, 0].astype(np.float32) + 1j * iq_values[:, 1].astype(np.float32)

        return csi_complex

    def extract_amplitude(self, csi_complex: np.ndarray) -> np.ndarray:
        """
        Extract amplitude from complex CSI values.

        Args:
            csi_complex: Complex CSI array of shape (n_subcarriers,)

        Returns:
            Amplitude array of shape (n_subcarriers,)
        """
        return np.abs(csi_complex)

    def remove_null_subcarriers(self, amplitude: np.ndarray) -> np.ndarray:
        """
        Remove null/invalid subcarriers from amplitude array.

        Args:
            amplitude: Full amplitude array of shape (n_subcarriers,)

        Returns:
            Filtered amplitude array with only valid subcarriers
        """
        return amplitude[self.valid_subcarriers]

    def apply_moving_average(self, data: np.ndarray, window: int = MOVING_AVG_WINDOW) -> np.ndarray:
        """
        Apply moving average filter along time axis.

        Args:
            data: Array of shape (n_packets, n_subcarriers)
            window: Moving average window size

        Returns:
            Smoothed array of same shape
        """
        if len(data.shape) == 1:
            # Single packet, return as-is
            return data

        kernel = np.ones(window) / window
        smoothed = np.zeros_like(data)

        for i in range(data.shape[1]):
            smoothed[:, i] = np.convolve(data[:, i], kernel, mode='same')

        return smoothed

    def parse_frame(self, data: bytes) -> Tuple[dict, np.ndarray]:
        """
        Parse a complete CSI frame.

        Args:
            data: Raw bytes containing CSI frame

        Returns:
            Tuple of (header_dict, amplitude_array)
        """
        header = self.parse_csi_header(data)

        if header['magic'] != self.NEXMON_MAGIC:
            raise ValueError(f"Invalid magic number: {header['magic']:04x}")

        csi_complex = self.parse_csi_data(data)
        amplitude = self.extract_amplitude(csi_complex)
        amplitude_valid = self.remove_null_subcarriers(amplitude)

        return header, amplitude_valid

    def parse_pcap(self, pcap_path: str,
                   filter_mac: Optional[str] = None) -> Tuple[List[dict], np.ndarray]:
        """
        Parse all CSI frames from a PCAP file.

        Args:
            pcap_path: Path to PCAP file
            filter_mac: Optional source MAC to filter (format: "aa:bb:cc:dd:ee:ff")

        Returns:
            Tuple of (list of headers, amplitude matrix of shape (n_packets, n_valid_subcarriers))
        """
        if rdpcap is None:
            raise ImportError("scapy is required for PCAP parsing. Install with: pip install scapy")

        pcap_path = Path(pcap_path)
        if not pcap_path.exists():
            raise FileNotFoundError(f"PCAP file not found: {pcap_path}")

        logger.info(f"Parsing PCAP file: {pcap_path}")

        # Read PCAP file
        packets = rdpcap(str(pcap_path))

        headers = []
        amplitudes = []

        for pkt in packets:
            try:
                # Extract UDP payload (Nexmon CSI is typically sent via UDP)
                if UDP in pkt:
                    payload = bytes(pkt[UDP].payload)
                else:
                    # Try raw bytes
                    payload = bytes(pkt)

                if len(payload) < CSI_HEADER_SIZE + 4:
                    continue

                # Check for Nexmon magic
                magic = struct.unpack('<H', payload[0:2])[0]
                if magic != self.NEXMON_MAGIC:
                    continue

                header, amplitude = self.parse_frame(payload)

                # Filter by MAC if specified
                if filter_mac and header['src_mac'].lower() != filter_mac.lower():
                    continue

                headers.append(header)
                amplitudes.append(amplitude)

            except Exception as e:
                logger.debug(f"Failed to parse packet: {e}")
                continue

        if not amplitudes:
            logger.warning("No valid CSI packets found in PCAP")
            return [], np.array([])

        amplitude_matrix = np.vstack(amplitudes)
        logger.info(f"Parsed {len(headers)} CSI packets, shape: {amplitude_matrix.shape}")

        return headers, amplitude_matrix

    def stream_from_bytes(self, data_generator: Generator[bytes, None, None]) -> Generator[Tuple[dict, np.ndarray], None, None]:
        """
        Stream CSI data from a generator of raw bytes.

        Args:
            data_generator: Generator yielding raw CSI frame bytes

        Yields:
            Tuple of (header_dict, amplitude_array) for each valid frame
        """
        for data in data_generator:
            try:
                header, amplitude = self.parse_frame(data)
                yield header, amplitude
            except Exception as e:
                logger.debug(f"Failed to parse frame: {e}")
                continue


def load_pcap_amplitudes(pcap_path: str,
                         filter_mac: Optional[str] = None,
                         apply_smoothing: bool = True) -> np.ndarray:
    """
    Convenience function to load amplitude data from PCAP.

    Args:
        pcap_path: Path to PCAP file
        filter_mac: Optional source MAC filter
        apply_smoothing: Whether to apply moving average filter

    Returns:
        Amplitude matrix of shape (n_packets, n_valid_subcarriers)
    """
    parser = CSIParser()
    headers, amplitudes = parser.parse_pcap(pcap_path, filter_mac)

    if len(amplitudes) == 0:
        return np.array([])

    if apply_smoothing:
        amplitudes = parser.apply_moving_average(amplitudes)

    return amplitudes


if __name__ == "__main__":
    # Test with a sample file
    import sys

    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) > 1:
        pcap_file = sys.argv[1]
        amplitudes = load_pcap_amplitudes(pcap_file)
        print(f"Loaded amplitudes shape: {amplitudes.shape}")
        if len(amplitudes) > 0:
            print(f"Amplitude range: [{amplitudes.min():.2f}, {amplitudes.max():.2f}]")
            print(f"Mean amplitude: {amplitudes.mean():.2f}")
    else:
        print("Usage: python csi_parser.py <pcap_file>")
        print("\nCSI Parser initialized successfully.")
        parser = CSIParser()
        print(f"Valid subcarriers: {len(parser.valid_subcarriers)}")
