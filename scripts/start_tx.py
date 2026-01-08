#!/usr/bin/env python3
"""
TX Packet Injector for WiFi CSI System

This script runs on the TX Raspberry Pi to continuously transmit
WiFi packets that the RX Pi will capture for CSI extraction.

The packets are UDP broadcasts sent at a configurable rate.
Each packet contains a sequence number for tracking packet loss.

Usage:
    sudo python3 start_tx.py [OPTIONS]

Options:
    --interface, -i    WiFi interface to use (default: wlan0)
    --channel, -c      WiFi channel (default: 36)
    --rate, -r         Packets per second (default: 100)
    --duration, -d     Duration in seconds (default: infinite)

Requirements:
    - Root privileges (sudo)
    - scapy library: pip install scapy
"""

import sys
import time
import signal
import argparse
import logging
import struct
from datetime import datetime
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from scapy.all import (
        sendp, Ether, IP, UDP, Raw,
        conf, get_if_hwaddr, get_if_list
    )
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False

from config import (
    WIFI_CHANNEL,
    WLAN_INTERFACE,
    PACKET_RATE,
    TX_MAC_ADDRESS,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class WiFiTXInjector:
    """
    WiFi packet transmitter for CSI collection.

    Transmits UDP broadcast packets at a specified rate for the
    RX Pi to capture and extract CSI from.
    """

    def __init__(self,
                 interface: str = WLAN_INTERFACE,
                 channel: int = WIFI_CHANNEL,
                 rate: int = PACKET_RATE,
                 src_mac: str = TX_MAC_ADDRESS):
        """
        Initialize TX injector.

        Args:
            interface: WiFi interface name
            channel: WiFi channel number
            rate: Packets per second
            src_mac: Source MAC address (can be spoofed)
        """
        self.interface = interface
        self.channel = channel
        self.rate = rate
        self.src_mac = src_mac
        self.interval = 1.0 / rate

        self._running = False
        self.packets_sent = 0
        self.start_time = None

        # Packet payload
        self.payload_template = b"CSI_PROBE_"

    def setup_interface(self) -> bool:
        """
        Set up the WiFi interface for transmission.

        Returns:
            True if setup successful
        """
        import subprocess

        try:
            # Check if interface exists
            if self.interface not in get_if_list():
                logger.error(f"Interface {self.interface} not found")
                logger.info(f"Available interfaces: {get_if_list()}")
                return False

            # Set channel
            logger.info(f"Setting channel {self.channel} on {self.interface}")
            result = subprocess.run(
                ['sudo', 'iw', 'dev', self.interface, 'set', 'channel', str(self.channel)],
                capture_output=True,
                text=True
            )

            if result.returncode != 0:
                logger.warning(f"Could not set channel: {result.stderr}")
                # This might fail if associated to AP, but TX might still work

            logger.info(f"Interface {self.interface} configured")
            return True

        except Exception as e:
            logger.error(f"Failed to set up interface: {e}")
            return False

    def create_packet(self, seq_num: int) -> bytes:
        """
        Create a probe packet.

        Args:
            seq_num: Sequence number

        Returns:
            Scapy packet
        """
        # Payload with sequence number
        payload = self.payload_template + struct.pack('<I', seq_num)

        # Create UDP broadcast packet
        packet = (
            Ether(dst="ff:ff:ff:ff:ff:ff", src=self.src_mac) /
            IP(dst="255.255.255.255", src="192.168.1.1") /
            UDP(sport=5500, dport=5500) /
            Raw(load=payload)
        )

        return packet

    def start(self, duration: float = None):
        """
        Start transmitting packets.

        Args:
            duration: Optional duration in seconds (None for infinite)
        """
        if not SCAPY_AVAILABLE:
            logger.error("scapy not available. Install with: pip install scapy")
            return

        if not self.setup_interface():
            logger.error("Failed to set up interface")
            return

        self._running = True
        self.start_time = time.time()
        self.packets_sent = 0

        logger.info(f"Starting TX at {self.rate} pps on {self.interface}")
        logger.info("Press Ctrl+C to stop")

        # Disable verbose output
        conf.verb = 0

        try:
            seq_num = 0

            while self._running:
                # Check duration
                if duration and (time.time() - self.start_time) >= duration:
                    break

                # Send packet
                packet = self.create_packet(seq_num)

                try:
                    sendp(packet, iface=self.interface, verbose=False)
                    self.packets_sent += 1
                    seq_num += 1

                    # Rate limiting with accurate timing
                    next_time = self.start_time + (self.packets_sent * self.interval)
                    sleep_time = next_time - time.time()

                    if sleep_time > 0:
                        time.sleep(sleep_time)

                except Exception as e:
                    logger.debug(f"Send error: {e}")

                # Log progress every second
                if self.packets_sent % self.rate == 0:
                    elapsed = time.time() - self.start_time
                    actual_rate = self.packets_sent / elapsed if elapsed > 0 else 0
                    logger.info(f"Sent {self.packets_sent} packets ({actual_rate:.1f} pps)")

        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            self.stop()

    def stop(self):
        """Stop transmitting."""
        self._running = False

        elapsed = time.time() - self.start_time if self.start_time else 0
        rate = self.packets_sent / elapsed if elapsed > 0 else 0

        logger.info(f"TX stopped. Sent {self.packets_sent} packets in {elapsed:.1f}s ({rate:.1f} pps)")

    def get_statistics(self) -> dict:
        """Get transmission statistics."""
        elapsed = time.time() - self.start_time if self.start_time else 0
        rate = self.packets_sent / elapsed if elapsed > 0 else 0

        return {
            'packets_sent': self.packets_sent,
            'elapsed_time': elapsed,
            'actual_rate': rate,
            'target_rate': self.rate,
        }


def simple_tx_loop(interface: str, channel: int, rate: int, duration: float = None):
    """
    Simple TX loop using raw sockets (fallback if scapy doesn't work).

    Args:
        interface: WiFi interface
        channel: WiFi channel
        rate: Packets per second
        duration: Optional duration in seconds
    """
    import socket
    import subprocess

    logger.info("Using simple socket-based TX")

    # Set channel
    try:
        subprocess.run(
            ['sudo', 'iw', 'dev', interface, 'set', 'channel', str(channel)],
            capture_output=True
        )
    except Exception as e:
        logger.warning(f"Could not set channel: {e}")

    # Create raw socket
    try:
        sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x0003))
        sock.bind((interface, 0))
    except PermissionError:
        logger.error("Permission denied. Run with sudo.")
        return

    interval = 1.0 / rate
    start_time = time.time()
    packets_sent = 0

    logger.info(f"Starting TX at {rate} pps")

    try:
        while True:
            if duration and (time.time() - start_time) >= duration:
                break

            # Create simple Ethernet frame
            dst_mac = bytes.fromhex("ffffffffffff")
            src_mac = bytes.fromhex(TX_MAC_ADDRESS.replace(":", ""))
            eth_type = b'\x08\x00'  # IP

            # Simple payload with sequence number
            payload = b"CSI_PROBE_" + struct.pack('<I', packets_sent)

            # Minimal IP/UDP headers (simplified)
            ip_header = bytes(20)  # Zeroed IP header
            udp_header = struct.pack('>HHHH', 5500, 5500, 8 + len(payload), 0)

            frame = dst_mac + src_mac + eth_type + ip_header + udp_header + payload

            try:
                sock.send(frame)
                packets_sent += 1
            except Exception:
                pass

            # Rate limiting
            next_time = start_time + (packets_sent * interval)
            sleep_time = next_time - time.time()
            if sleep_time > 0:
                time.sleep(sleep_time)

            if packets_sent % rate == 0:
                elapsed = time.time() - start_time
                actual_rate = packets_sent / elapsed if elapsed > 0 else 0
                logger.info(f"Sent {packets_sent} packets ({actual_rate:.1f} pps)")

    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
        elapsed = time.time() - start_time
        logger.info(f"Sent {packets_sent} packets in {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="WiFi TX Packet Injector for CSI")
    parser.add_argument('--interface', '-i', default=WLAN_INTERFACE,
                       help=f'WiFi interface (default: {WLAN_INTERFACE})')
    parser.add_argument('--channel', '-c', type=int, default=WIFI_CHANNEL,
                       help=f'WiFi channel (default: {WIFI_CHANNEL})')
    parser.add_argument('--rate', '-r', type=int, default=PACKET_RATE,
                       help=f'Packets per second (default: {PACKET_RATE})')
    parser.add_argument('--duration', '-d', type=float, default=None,
                       help='Duration in seconds (default: infinite)')
    parser.add_argument('--simple', action='store_true',
                       help='Use simple socket TX (no scapy)')

    args = parser.parse_args()

    # Signal handler
    def signal_handler(sig, frame):
        logger.info("Shutdown signal received")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Check if running as root
    import os
    if os.geteuid() != 0:
        logger.error("This script requires root privileges. Run with sudo.")
        sys.exit(1)

    if args.simple or not SCAPY_AVAILABLE:
        simple_tx_loop(args.interface, args.channel, args.rate, args.duration)
    else:
        tx = WiFiTXInjector(
            interface=args.interface,
            channel=args.channel,
            rate=args.rate
        )
        tx.start(duration=args.duration)


if __name__ == "__main__":
    main()
