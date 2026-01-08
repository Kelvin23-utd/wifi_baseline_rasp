#!/bin/bash
#
# Nexmon CSI Installation Script for Raspberry Pi 4 (Bookworm)
#
# This script attempts to install Nexmon CSI using the community fork
# that supports kernel 6.x. If this fails, it falls back to the Picsi tool.
#
# Usage: sudo ./setup_nexmon.sh
#
# Prerequisites:
#   - Raspberry Pi 4 with BCM43455 WiFi chip
#   - Debian Bookworm (or compatible)
#   - sudo privileges
#

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

echo_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

echo_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if running as root
if [ "$EUID" -ne 0 ]; then
    echo_error "Please run as root (sudo ./setup_nexmon.sh)"
    exit 1
fi

# Check if running on Raspberry Pi
if ! grep -q "Raspberry Pi" /proc/cpuinfo 2>/dev/null; then
    echo_warn "This doesn't appear to be a Raspberry Pi"
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Get kernel version
KERNEL_VERSION=$(uname -r)
echo_info "Detected kernel: $KERNEL_VERSION"

# Check WiFi chip
WIFI_CHIP=$(lsmod | grep brcmfmac)
if [ -z "$WIFI_CHIP" ]; then
    echo_error "brcmfmac module not loaded. Is this a Pi 4 with BCM43455?"
    exit 1
fi
echo_info "WiFi chip detected: BCM43455 (brcmfmac)"

# Installation directory
NEXMON_DIR="$HOME/nexmon"

echo ""
echo "=========================================="
echo "  Nexmon CSI Installation for Pi 4"
echo "=========================================="
echo ""
echo "This script will:"
echo "  1. Install build dependencies"
echo "  2. Clone and build Nexmon (community fork for kernel 6.x)"
echo "  3. Install the CSI-enabled firmware"
echo ""
read -p "Continue with installation? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    exit 0
fi

# Step 1: Install dependencies
echo_info "Installing build dependencies..."
apt-get update
apt-get install -y \
    git \
    libgmp3-dev \
    gawk \
    qpdf \
    bison \
    flex \
    make \
    autoconf \
    libtool \
    texinfo \
    automake \
    build-essential \
    tcpdump \
    raspberrypi-kernel-headers \
    python3-pip

# Step 2: Clone Nexmon
echo_info "Cloning Nexmon (community fork)..."

if [ -d "$NEXMON_DIR" ]; then
    echo_warn "Nexmon directory already exists at $NEXMON_DIR"
    read -p "Remove and re-clone? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf "$NEXMON_DIR"
    else
        cd "$NEXMON_DIR"
        git pull || true
    fi
fi

if [ ! -d "$NEXMON_DIR" ]; then
    # Try community fork first (kernel 6.x support)
    git clone https://github.com/thau0x01/nexmon.git "$NEXMON_DIR" || {
        echo_warn "Community fork failed, trying official repo..."
        git clone https://github.com/seemoo-lab/nexmon.git "$NEXMON_DIR"
    }
fi

cd "$NEXMON_DIR"

# Step 3: Set up environment
echo_info "Setting up build environment..."
source setup_env.sh

# Step 4: Build ISL
echo_info "Building ISL (Integer Set Library)..."
cd buildtools/isl-0.10
./configure
make -j$(nproc)
make install
cd ../..

# Step 5: Build MPFR
echo_info "Building MPFR..."
cd buildtools/mpfr-3.1.4
autoreconf -f -i
./configure
make -j$(nproc)
make install
cd ../..

# Step 6: Build Nexmon base
echo_info "Building Nexmon base..."
make

# Step 7: Build CSI patch for BCM43455c0
echo_info "Building CSI patch for BCM43455c0 (Pi 4)..."
cd patches/bcm43455c0/7_45_206/nexmon_csi

# Try to build
if make install-firmware; then
    echo_info "Nexmon CSI firmware installed successfully!"
    INSTALL_SUCCESS=true
else
    echo_error "Firmware build failed. This may be due to kernel incompatibility."
    INSTALL_SUCCESS=false
fi

cd "$HOME"

# Fallback to Picsi if needed
if [ "$INSTALL_SUCCESS" = false ]; then
    echo ""
    echo_warn "Manual build failed. Trying Picsi tool..."
    echo ""

    pip3 install picsi || {
        echo_error "Failed to install picsi. Please try manual installation."
        exit 1
    }

    if picsi install; then
        echo_info "Picsi installation successful!"
        INSTALL_SUCCESS=true
    else
        echo_error "Picsi installation also failed."
        echo ""
        echo "Possible solutions:"
        echo "  1. Use Kali Linux 2025.3 which has official Nexmon support"
        echo "  2. Use a separate SD card with Raspbian Buster"
        echo "  3. Use ESP32 CSI instead (works on any OS)"
        exit 1
    fi
fi

# Step 8: Verify installation
echo ""
echo_info "Verifying installation..."

# Check if nexmon firmware is loaded
if dmesg | grep -qi nexmon; then
    echo_info "Nexmon firmware detected in dmesg"
else
    echo_warn "Nexmon not detected in dmesg (may need reboot)"
fi

# Try to create monitor interface
echo_info "Testing monitor mode..."

# Remove existing mon0 if present
ip link delete mon0 2>/dev/null || true

# Create monitor interface
if iw phy phy0 interface add mon0 type monitor 2>/dev/null; then
    ip link set mon0 up

    # Set channel (5GHz, channel 36, 80MHz)
    if iw dev mon0 set channel 36 80MHz 2>/dev/null; then
        echo_info "Monitor mode working on channel 36 (80MHz)"
    else
        echo_warn "Could not set 80MHz bandwidth, trying 20MHz..."
        iw dev mon0 set channel 36 2>/dev/null || echo_warn "Channel setting failed"
    fi

    # Test packet capture
    echo_info "Testing packet capture (5 seconds)..."
    timeout 5 tcpdump -i mon0 -c 10 2>/dev/null && echo_info "Packet capture working!" || echo_warn "No packets captured"

    # Clean up
    ip link set mon0 down
    iw dev mon0 del
    echo_info "Monitor interface cleaned up"
else
    echo_error "Failed to create monitor interface"
    echo "You may need to reboot for changes to take effect"
fi

echo ""
echo "=========================================="
echo "  Installation Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Reboot: sudo reboot"
echo "  2. After reboot, test with:"
echo "     sudo iw phy phy0 interface add mon0 type monitor"
echo "     sudo ip link set mon0 up"
echo "     sudo iw dev mon0 set channel 36 80MHz"
echo "     sudo tcpdump -i mon0 -c 10"
echo ""
echo "  3. Start TX on the other Pi"
echo "  4. Run the data collection scripts"
echo ""

# Suggest reboot
read -p "Reboot now? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    reboot
fi
