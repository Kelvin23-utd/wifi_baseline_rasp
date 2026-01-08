#!/bin/bash
#
# Data Collection Helper for WiFi CSI HAR
#
# This script helps collect labeled CSI data for training the
# activity recognition model.
#
# Usage:
#   ./collect_data.sh <activity> [duration]
#
# Examples:
#   ./collect_data.sh empty 30      # Collect 30s of empty room
#   ./collect_data.sh stationary    # Collect default duration (30s)
#   ./collect_data.sh moving 60     # Collect 60s of movement
#
# The script will:
#   1. Announce the activity to perform
#   2. Give a countdown
#   3. Start capturing CSI to a PCAP file
#   4. Stop after the specified duration
#

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DATA_DIR="$PROJECT_DIR/data/raw"

DEFAULT_DURATION=30
COUNTDOWN=3
INTERFACE="mon0"
CHANNEL=36

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# Function to announce with text-to-speech (if available)
announce() {
    echo -e "${BLUE}[ANNOUNCE]${NC} $1"
    # Try espeak if available
    if command -v espeak &> /dev/null; then
        espeak -v en "$1" 2>/dev/null &
    fi
}

# Function to print countdown
countdown() {
    local seconds=$1
    for ((i=seconds; i>0; i--)); do
        echo -e "${YELLOW}Starting in $i...${NC}"
        sleep 1
    done
    echo -e "${GREEN}GO!${NC}"
}

# Parse arguments
if [ $# -lt 1 ]; then
    echo "Usage: $0 <activity> [duration]"
    echo ""
    echo "Activities: empty, stationary, moving"
    echo "Duration: seconds (default: $DEFAULT_DURATION)"
    echo ""
    echo "Examples:"
    echo "  $0 empty 30        # Empty room for 30 seconds"
    echo "  $0 stationary 30   # Person standing/sitting still"
    echo "  $0 moving 30       # Person walking around"
    exit 1
fi

ACTIVITY=$1
DURATION=${2:-$DEFAULT_DURATION}

# Validate activity
case $ACTIVITY in
    empty|stationary|moving)
        ;;
    *)
        echo -e "${RED}Error: Unknown activity '$ACTIVITY'${NC}"
        echo "Valid activities: empty, stationary, moving"
        exit 1
        ;;
esac

# Create data directory
mkdir -p "$DATA_DIR"

# Generate filename with timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
FILENAME="${ACTIVITY}_${TIMESTAMP}.pcap"
OUTPUT_PATH="$DATA_DIR/$FILENAME"

echo ""
echo "=========================================="
echo "  WiFi CSI Data Collection"
echo "=========================================="
echo ""
echo -e "Activity:  ${GREEN}$ACTIVITY${NC}"
echo -e "Duration:  ${GREEN}${DURATION}s${NC}"
echo -e "Output:    ${GREEN}$OUTPUT_PATH${NC}"
echo ""

# Check if monitor interface exists
if ! ip link show $INTERFACE &> /dev/null; then
    echo -e "${YELLOW}Monitor interface $INTERFACE not found. Creating...${NC}"

    # Try to create monitor interface
    sudo iw phy phy0 interface add $INTERFACE type monitor 2>/dev/null || {
        echo -e "${RED}Error: Could not create monitor interface.${NC}"
        echo "Is Nexmon installed? Run: sudo ./setup_nexmon.sh"
        exit 1
    }
fi

# Bring up interface
sudo ip link set $INTERFACE up 2>/dev/null || true

# Set channel
echo "Setting channel $CHANNEL..."
sudo iw dev $INTERFACE set channel $CHANNEL 80MHz 2>/dev/null || \
    sudo iw dev $INTERFACE set channel $CHANNEL 2>/dev/null || true

# Activity-specific instructions
echo ""
case $ACTIVITY in
    empty)
        echo -e "${BLUE}Instructions:${NC}"
        echo "  - Leave the detection zone empty"
        echo "  - No people or moving objects"
        echo "  - Close doors to prevent interference"
        ;;
    stationary)
        echo -e "${BLUE}Instructions:${NC}"
        echo "  - Stand or sit still in the detection zone"
        echo "  - Vary your position (center, left, right)"
        echo "  - Minimize movement (normal breathing is fine)"
        ;;
    moving)
        echo -e "${BLUE}Instructions:${NC}"
        echo "  - Walk naturally within the detection zone"
        echo "  - Move in different directions"
        echo "  - Maintain normal walking pace"
        ;;
esac

echo ""
read -p "Press Enter when ready to start..."

# Announce activity
announce "Collecting $ACTIVITY data for $DURATION seconds"

# Countdown
countdown $COUNTDOWN

# Start capture
echo ""
echo -e "${GREEN}Recording...${NC}"
echo -e "Output: $OUTPUT_PATH"
echo ""

# Run tcpdump for specified duration
sudo timeout ${DURATION}s tcpdump -i $INTERFACE \
    -B 65536 \
    -w "$OUTPUT_PATH" 2>/dev/null &
TCPDUMP_PID=$!

# Progress indicator
for ((i=1; i<=DURATION; i++)); do
    REMAINING=$((DURATION - i))
    printf "\r${BLUE}Recording: ${NC}%3ds remaining " $REMAINING
    sleep 1
done
printf "\n"

# Wait for tcpdump to finish
wait $TCPDUMP_PID 2>/dev/null || true

# Announce completion
announce "Recording complete"

# Get file size
if [ -f "$OUTPUT_PATH" ]; then
    SIZE=$(du -h "$OUTPUT_PATH" | cut -f1)
    PACKETS=$(tcpdump -r "$OUTPUT_PATH" 2>/dev/null | wc -l || echo "unknown")

    echo ""
    echo -e "${GREEN}Recording saved!${NC}"
    echo -e "  File: $OUTPUT_PATH"
    echo -e "  Size: $SIZE"
    echo -e "  Packets: $PACKETS"
else
    echo -e "${RED}Error: Recording failed${NC}"
    exit 1
fi

# List all collected data
echo ""
echo "All collected data:"
ls -lh "$DATA_DIR"/*.pcap 2>/dev/null | while read line; do
    echo "  $line"
done

# Calculate total
TOTAL_FILES=$(ls -1 "$DATA_DIR"/*.pcap 2>/dev/null | wc -l)
echo ""
echo -e "Total recordings: $TOTAL_FILES"

# Suggest next steps
echo ""
echo -e "${BLUE}Next steps:${NC}"
echo "  - Collect more data for other activities"
echo "  - When done, run: python3 main.py --prepare-training"
