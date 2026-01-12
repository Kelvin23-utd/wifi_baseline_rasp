#!/usr/bin/env python3
"""
Simple TX Test Script - No dependencies required!

This script sends UDP packets for basic connectivity testing.
Run this on the TX Pi to test if RX Pi can receive packets.

Usage:
    python3 test_tx_simple.py <RX_PI_IP>
    python3 test_tx_simple.py 192.168.1.100
    python3 test_tx_simple.py  # broadcast mode

On RX Pi, run:
    sudo tcpdump -i wlan0 udp port 5500 -v
"""

import socket
import time
import sys

def main():
    # Get target IP from command line or use broadcast
    if len(sys.argv) > 1:
        target_ip = sys.argv[1]
    else:
        target_ip = "255.255.255.255"  # Broadcast

    port = 5500

    # Create UDP socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    print("=" * 50)
    print("  Simple TX Test for WiFi CSI System")
    print("=" * 50)
    print(f"Target: {target_ip}:{port}")
    print(f"Rate: 100 packets/sec")
    print("Press Ctrl+C to stop")
    print("=" * 50)
    print()

    count = 0
    start_time = time.time()

    try:
        while True:
            # Create packet with sequence number
            msg = f"CSI_TEST_{count:08d}".encode()

            try:
                sock.sendto(msg, (target_ip, port))
                count += 1
            except Exception as e:
                print(f"Send error: {e}")

            # Print progress every 100 packets
            if count % 100 == 0:
                elapsed = time.time() - start_time
                rate = count / elapsed if elapsed > 0 else 0
                print(f"Sent {count} packets ({rate:.1f} pps)")

            # Rate limit to ~100 pps
            time.sleep(0.01)

    except KeyboardInterrupt:
        print()
        print("=" * 50)
        elapsed = time.time() - start_time
        rate = count / elapsed if elapsed > 0 else 0
        print(f"Stopped. Sent {count} packets in {elapsed:.1f}s ({rate:.1f} pps)")
        print("=" * 50)
    finally:
        sock.close()


if __name__ == "__main__":
    main()
