#!/bin/bash
# Script để theo dõi training progress real-time

LOG_FILE="training.log"
CHECKPOINT_DIR="checkpoints"

echo "=========================================="
echo "THEO DÕI TRAINING PROGRESS"
echo "=========================================="
echo ""

# Function để hiển thị thông tin checkpoint
show_checkpoint_info() {
    if [ -f "$CHECKPOINT_DIR/best_model.pt" ]; then
        echo "✓ Best model: $(ls -lh $CHECKPOINT_DIR/best_model.pt | awk '{print $5, $6, $7, $8}')"
    fi
    
    # Tìm checkpoint mới nhất
    LATEST_CHECKPOINT=$(ls -t $CHECKPOINT_DIR/checkpoint_epoch_*.pt 2>/dev/null | head -1)
    if [ -n "$LATEST_CHECKPOINT" ]; then
        EPOCH=$(echo $LATEST_CHECKPOINT | grep -oP 'epoch_\K\d+')
        echo "✓ Latest checkpoint: Epoch $EPOCH ($(ls -lh $LATEST_CHECKPOINT | awk '{print $5, $6, $7, $8}'))"
    fi
}

# Function để hiển thị log mới nhất
show_latest_logs() {
    if [ -f "$LOG_FILE" ]; then
        echo ""
        echo "--- LOG MỚI NHẤT (10 dòng cuối) ---"
        tail -10 "$LOG_FILE" | grep -E "(Epoch|loss=|ppl=|Validation|Tiếp tục|BẮT ĐẦU|Device|Starting)" || tail -10 "$LOG_FILE"
    else
        echo "⚠️  Chưa có log file: $LOG_FILE"
    fi
}

# Function để hiển thị GPU usage
show_gpu_usage() {
    if command -v nvidia-smi &> /dev/null; then
        echo ""
        echo "--- GPU USAGE ---"
        nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits | \
        awk -F', ' '{printf "GPU %s: %s | Usage: %s%% | Memory: %s/%s MB | Temp: %s°C\n", $1, $2, $3, $4, $5, $6}'
    fi
}

# Main loop
while true; do
    clear
    echo "=========================================="
    echo "THEO DÕI TRAINING PROGRESS - $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=========================================="
    
    show_checkpoint_info
    show_latest_logs
    show_gpu_usage
    
    echo ""
    echo "=========================================="
    echo "Nhấn Ctrl+C để thoát"
    echo "Tự động cập nhật mỗi 5 giây..."
    echo "=========================================="
    
    sleep 5
done
