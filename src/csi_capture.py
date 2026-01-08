"""
CSI Capture - Real-time CSI capture using tcpdump and Nexmon

This module handles real-time capture of WiFi CSI data using
tcpdump on a monitor mode interface configured with Nexmon.

The capture pipeline:
1. Start tcpdump on monitor interface (mon0)
2. Read packets in real-time
3. Parse Nexmon CSI frames
4. Buffer and yield CSI data for processing
"""

import subprocess
import threading
import queue
import time
import os
import signal
from datetime import datetime
from pathlib import Path
from typing import Optional, Generator, Tuple
import logging
import struct

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    MONITOR_INTERFACE,
    WIFI_CHANNEL,
    WIFI_BANDWIDTH,
    RAW_DATA_DIR,
    PCAP_BUFFER_SIZE,
    PACKET_RATE,
    WINDOW_SIZE,
)
from src.csi_parser import CSIParser

logger = logging.getLogger(__name__)


class CSICapture:
    """
    Real-time CSI capture using tcpdump and Nexmon.

    This class manages the capture of WiFi CSI data from a monitor
    mode interface and provides streaming access to CSI frames.
    """

    def __init__(self,
                 interface: str = MONITOR_INTERFACE,
                 channel: int = WIFI_CHANNEL,
                 bandwidth: int = WIFI_BANDWIDTH,
                 buffer_size: int = WINDOW_SIZE * 2):
        """
        Initialize CSI capture.

        Args:
            interface: Monitor mode interface name (e.g., "mon0")
            channel: WiFi channel number
            bandwidth: Channel bandwidth in MHz
            buffer_size: Number of CSI frames to buffer
        """
        self.interface = interface
        self.channel = channel
        self.bandwidth = bandwidth
        self.buffer_size = buffer_size

        self.parser = CSIParser()
        self.csi_queue = queue.Queue(maxsize=buffer_size)

        self._capture_process = None
        self._reader_thread = None
        self._running = False

        # Statistics
        self.packets_captured = 0
        self.packets_dropped = 0
        self.start_time = None

    def setup_monitor_mode(self) -> bool:
        """
        Set up monitor mode interface with Nexmon.

        Returns:
            True if setup successful, False otherwise
        """
        try:
            # Check if interface already exists
            result = subprocess.run(
                ['ip', 'link', 'show', self.interface],
                capture_output=True,
                text=True
            )

            if result.returncode != 0:
                # Create monitor interface
                logger.info(f"Creating monitor interface: {self.interface}")

                # Add monitor interface
                subprocess.run(
                    ['sudo', 'iw', 'phy', 'phy0', 'interface', 'add',
                     self.interface, 'type', 'monitor'],
                    check=True
                )

            # Bring interface up
            subprocess.run(
                ['sudo', 'ip', 'link', 'set', self.interface, 'up'],
                check=True
            )

            # Set channel
            bw_str = f"{self.bandwidth}MHz" if self.bandwidth > 20 else ""
            cmd = ['sudo', 'iw', 'dev', self.interface, 'set', 'channel',
                   str(self.channel)]
            if bw_str:
                cmd.append(bw_str)

            subprocess.run(cmd, check=True)

            logger.info(f"Monitor mode set up on {self.interface}, "
                       f"channel {self.channel} ({self.bandwidth}MHz)")
            return True

        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to set up monitor mode: {e}")
            return False

    def start_capture(self, pcap_file: Optional[str] = None) -> bool:
        """
        Start capturing CSI data.

        Args:
            pcap_file: Optional path to save PCAP file (for later analysis)

        Returns:
            True if capture started successfully
        """
        if self._running:
            logger.warning("Capture already running")
            return False

        # Build tcpdump command
        cmd = [
            'sudo', 'tcpdump',
            '-i', self.interface,
            '-B', str(PCAP_BUFFER_SIZE),  # Buffer size
            '-U',  # Unbuffered output
            '-w', '-',  # Write to stdout
        ]

        if pcap_file:
            # Also save to file using tee
            cmd = f"{' '.join(cmd)} | tee {pcap_file}"
            shell = True
        else:
            shell = False

        try:
            logger.info(f"Starting tcpdump capture on {self.interface}")

            self._capture_process = subprocess.Popen(
                cmd if not shell else cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=shell,
            )

            self._running = True
            self.start_time = time.time()
            self.packets_captured = 0
            self.packets_dropped = 0

            # Start reader thread
            self._reader_thread = threading.Thread(
                target=self._read_packets,
                daemon=True
            )
            self._reader_thread.start()

            return True

        except Exception as e:
            logger.error(f"Failed to start capture: {e}")
            return False

    def _read_packets(self):
        """
        Background thread to read packets from tcpdump.
        """
        # PCAP global header
        pcap_header = self._capture_process.stdout.read(24)

        if len(pcap_header) < 24:
            logger.error("Failed to read PCAP header")
            return

        while self._running and self._capture_process.poll() is None:
            try:
                # Read PCAP packet header (16 bytes)
                pkt_header = self._capture_process.stdout.read(16)
                if len(pkt_header) < 16:
                    continue

                # Parse packet header
                ts_sec, ts_usec, incl_len, orig_len = struct.unpack(
                    '<IIII', pkt_header
                )

                # Read packet data
                pkt_data = self._capture_process.stdout.read(incl_len)
                if len(pkt_data) < incl_len:
                    continue

                # Try to parse as CSI frame
                try:
                    # Skip Ethernet/Radiotap header and find CSI payload
                    # This is a simplified approach - actual offset may vary
                    for offset in [0, 24, 42, 58]:  # Common offsets
                        if offset + 18 > len(pkt_data):
                            continue

                        magic = struct.unpack('<H', pkt_data[offset:offset+2])[0]
                        if magic == CSIParser.NEXMON_MAGIC:
                            header, amplitude = self.parser.parse_frame(
                                pkt_data[offset:]
                            )

                            timestamp = ts_sec + ts_usec / 1e6

                            # Add to queue
                            try:
                                self.csi_queue.put_nowait((timestamp, header, amplitude))
                                self.packets_captured += 1
                            except queue.Full:
                                self.packets_dropped += 1
                            break

                except Exception:
                    pass

            except Exception as e:
                if self._running:
                    logger.debug(f"Error reading packet: {e}")

    def stop_capture(self):
        """Stop the capture process."""
        self._running = False

        if self._capture_process:
            try:
                self._capture_process.terminate()
                self._capture_process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._capture_process.kill()
            self._capture_process = None

        if self._reader_thread:
            self._reader_thread.join(timeout=2)
            self._reader_thread = None

        logger.info(f"Capture stopped. Packets: {self.packets_captured}, "
                   f"Dropped: {self.packets_dropped}")

    def get_csi_frame(self, timeout: float = 1.0) -> Optional[Tuple[float, dict, np.ndarray]]:
        """
        Get a single CSI frame from the buffer.

        Args:
            timeout: Maximum time to wait in seconds

        Returns:
            Tuple of (timestamp, header, amplitude) or None if timeout
        """
        try:
            return self.csi_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stream_csi(self, duration: Optional[float] = None) -> Generator[Tuple[float, np.ndarray], None, None]:
        """
        Stream CSI amplitude data.

        Args:
            duration: Optional capture duration in seconds

        Yields:
            Tuple of (timestamp, amplitude_array)
        """
        start_time = time.time()

        while self._running:
            if duration and (time.time() - start_time) >= duration:
                break

            frame = self.get_csi_frame(timeout=0.1)
            if frame:
                timestamp, header, amplitude = frame
                yield timestamp, amplitude

    def get_statistics(self) -> dict:
        """Get capture statistics."""
        elapsed = time.time() - self.start_time if self.start_time else 0
        rate = self.packets_captured / elapsed if elapsed > 0 else 0

        return {
            'packets_captured': self.packets_captured,
            'packets_dropped': self.packets_dropped,
            'elapsed_time': elapsed,
            'capture_rate': rate,
            'drop_rate': self.packets_dropped / max(1, self.packets_captured + self.packets_dropped),
        }

    def __enter__(self):
        self.start_capture()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop_capture()
        return False


def capture_to_file(output_path: str,
                    duration: float,
                    interface: str = MONITOR_INTERFACE,
                    channel: int = WIFI_CHANNEL) -> str:
    """
    Capture CSI data to a PCAP file.

    Args:
        output_path: Path for output PCAP file
        duration: Capture duration in seconds
        interface: Monitor interface name
        channel: WiFi channel

    Returns:
        Path to the saved PCAP file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Use tcpdump directly for file capture
    cmd = [
        'sudo', 'tcpdump',
        '-i', interface,
        '-B', str(PCAP_BUFFER_SIZE),
        '-w', str(output_path),
    ]

    logger.info(f"Capturing to {output_path} for {duration}s")

    try:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        time.sleep(duration)
        process.terminate()
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()

    logger.info(f"Capture saved to {output_path}")
    return str(output_path)


def collect_labeled_data(activity: str,
                         duration: float,
                         output_dir: str = str(RAW_DATA_DIR)) -> str:
    """
    Collect labeled CSI data for a specific activity.

    Args:
        activity: Activity label (e.g., "empty", "walking")
        duration: Recording duration in seconds
        output_dir: Directory to save PCAP file

    Returns:
        Path to the saved PCAP file
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{activity}_{timestamp}.pcap"
    output_path = output_dir / filename

    return capture_to_file(str(output_path), duration)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="CSI Capture Tool")
    parser.add_argument('--interface', '-i', default=MONITOR_INTERFACE,
                       help='Monitor interface name')
    parser.add_argument('--channel', '-c', type=int, default=WIFI_CHANNEL,
                       help='WiFi channel')
    parser.add_argument('--duration', '-d', type=float, default=10.0,
                       help='Capture duration in seconds')
    parser.add_argument('--output', '-o', default=None,
                       help='Output PCAP file path')
    parser.add_argument('--activity', '-a', default=None,
                       help='Activity label for data collection')

    args = parser.parse_args()

    if args.activity:
        # Labeled data collection mode
        output = collect_labeled_data(args.activity, args.duration)
        print(f"Saved to: {output}")
    elif args.output:
        # Capture to file
        capture_to_file(args.output, args.duration, args.interface, args.channel)
    else:
        # Real-time capture demo
        capture = CSICapture(interface=args.interface, channel=args.channel)

        if capture.setup_monitor_mode():
            capture.start_capture()

            try:
                count = 0
                for timestamp, amplitude in capture.stream_csi(duration=args.duration):
                    count += 1
                    if count % 100 == 0:
                        print(f"Received {count} CSI frames, "
                              f"amplitude range: [{amplitude.min():.1f}, {amplitude.max():.1f}]")
            finally:
                capture.stop_capture()
                stats = capture.get_statistics()
                print(f"\nCapture Statistics:")
                print(f"  Packets: {stats['packets_captured']}")
                print(f"  Rate: {stats['capture_rate']:.1f} pps")
                print(f"  Drop rate: {stats['drop_rate']*100:.1f}%")
        else:
            print("Failed to set up monitor mode. Is Nexmon installed?")
