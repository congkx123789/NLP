#!/usr/bin/env python3
"""
Script để theo dõi training progress real-time
"""

import os
import time
import re
from pathlib import Path
from datetime import datetime

LOG_FILE = "training.log"
CHECKPOINT_DIR = "checkpoints"
RESULTS_DIR = "results"

def get_latest_checkpoint():
    """Tìm checkpoint mới nhất"""
    checkpoint_dir = Path(CHECKPOINT_DIR)
    if not checkpoint_dir.exists():
        return None, None
    
    checkpoints = list(checkpoint_dir.glob("checkpoint_epoch_*.pt"))
    if not checkpoints:
        return None, None
    
    # Sắp xếp theo thời gian sửa đổi
    latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
    
    # Lấy số epoch
    match = re.search(r'epoch_(\d+)', latest.name)
    epoch = int(match.group(1)) if match else None
    
    return latest, epoch

def get_best_model():
    """Lấy thông tin best model"""
    best_model = Path(CHECKPOINT_DIR) / "best_model.pt"
    if best_model.exists():
        size_mb = best_model.stat().st_size / (1024 * 1024)
        mtime = datetime.fromtimestamp(best_model.stat().st_mtime)
        return size_mb, mtime
    return None, None

def parse_training_log():
    """Parse log file để lấy thông tin training"""
    if not Path(LOG_FILE).exists():
        return None
    
    with open(LOG_FILE, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    if not lines:
        return None
    
    # Tìm dòng epoch mới nhất
    current_epoch = None
    current_loss = None
    current_ppl = None
    current_lr = None
    progress = None
    
    # Đọc từ cuối lên
    for line in reversed(lines[-100:]):  # Chỉ xem 100 dòng cuối
        # Tìm dòng epoch summary
        epoch_match = re.search(r'Epoch (\d+)/(\d+)', line)
        if epoch_match:
            current_epoch = int(epoch_match.group(1))
            total_epochs = int(epoch_match.group(2))
            # Tìm loss và ppl trong cùng dòng
            loss_match = re.search(r'Train Loss: ([\d.]+)', line)
            ppl_match = re.search(r'Train PPL: ([\d.]+)', line)
            val_loss_match = re.search(r'Val Loss: ([\d.]+)', line)
            val_ppl_match = re.search(r'Val PPL: ([\d.]+)', line)
            lr_match = re.search(r'LR: ([\d.]+)', line)
            
            if loss_match:
                current_loss = float(loss_match.group(1))
            if ppl_match:
                current_ppl = float(ppl_match.group(1))
            if lr_match:
                current_lr = float(lr_match.group(1))
            
            return {
                'epoch': current_epoch,
                'total_epochs': total_epochs,
                'train_loss': current_loss,
                'train_ppl': current_ppl,
                'val_loss': float(val_loss_match.group(1)) if val_loss_match else None,
                'val_ppl': float(val_ppl_match.group(1)) if val_ppl_match else None,
                'lr': current_lr,
                'line': line.strip()
            }
        
        # Tìm progress bar trong training
        progress_match = re.search(r'Epoch (\d+):\s+(\d+)%\|', line)
        if progress_match and current_epoch is None:
            current_epoch = int(progress_match.group(1))
            progress = int(progress_match.group(2))
            
            # Tìm loss, ppl, lr trong progress bar
            loss_match = re.search(r'loss=([\d.]+)', line)
            ppl_match = re.search(r'ppl=([\d.]+)', line)
            lr_match = re.search(r'lr=([\d.]+)', line)
            
            if loss_match:
                current_loss = float(loss_match.group(1))
            if ppl_match:
                current_ppl = float(ppl_match.group(1))
            if lr_match:
                current_lr = float(lr_match.group(1))
    
    if current_epoch is not None:
        return {
            'epoch': current_epoch,
            'progress': progress,
            'train_loss': current_loss,
            'train_ppl': current_ppl,
            'lr': current_lr,
            'status': 'training'
        }
    
    return None

def get_gpu_info():
    """Lấy thông tin GPU"""
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu', 
             '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=2
        )
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            gpu_info = []
            for line in lines:
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 6:
                    gpu_info.append({
                        'index': parts[0],
                        'name': parts[1],
                        'util': parts[2],
                        'mem_used': parts[3],
                        'mem_total': parts[4],
                        'temp': parts[5]
                    })
            return gpu_info
    except:
        pass
    return None

def display_status():
    """Hiển thị trạng thái training"""
    os.system('clear' if os.name != 'nt' else 'cls')
    
    print("=" * 80)
    print("THEO DÕI TRAINING PROGRESS - " + datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    print("=" * 80)
    print()
    
    # Checkpoint info
    latest_checkpoint, checkpoint_epoch = get_latest_checkpoint()
    if latest_checkpoint:
        size_mb = latest_checkpoint.stat().st_size / (1024 * 1024)
        mtime = datetime.fromtimestamp(latest_checkpoint.stat().st_mtime)
        print(f"✓ Latest Checkpoint: Epoch {checkpoint_epoch} ({size_mb:.1f} MB, {mtime.strftime('%Y-%m-%d %H:%M:%S')})")
    else:
        print("⚠️  Chưa có checkpoint")
    
    best_size, best_mtime = get_best_model()
    if best_size:
        print(f"✓ Best Model: {best_size:.1f} MB (Updated: {best_mtime.strftime('%Y-%m-%d %H:%M:%S')})")
    else:
        print("⚠️  Chưa có best model")
    
    print()
    
    # Training log info
    log_info = parse_training_log()
    if log_info:
        print("--- TRAINING STATUS ---")
        if 'total_epochs' in log_info:
            print(f"Epoch: {log_info['epoch']}/{log_info['total_epochs']}")
        else:
            print(f"Epoch: {log_info['epoch']}")
            if 'progress' in log_info:
                print(f"Progress: {log_info['progress']}%")
        
        if log_info.get('train_loss'):
            print(f"Train Loss: {log_info['train_loss']:.4f}")
        if log_info.get('train_ppl'):
            print(f"Train PPL: {log_info['train_ppl']:.2f}")
        if log_info.get('val_loss'):
            print(f"Val Loss: {log_info['val_loss']:.4f}")
        if log_info.get('val_ppl'):
            print(f"Val PPL: {log_info['val_ppl']:.2f}")
        if log_info.get('lr'):
            print(f"Learning Rate: {log_info['lr']:.6f}")
        
        if 'line' in log_info:
            print(f"\nLast Summary: {log_info['line']}")
    else:
        print("⚠️  Chưa có thông tin training (đang chờ log...)")
    
    print()
    
    # GPU info
    gpu_info = get_gpu_info()
    if gpu_info:
        print("--- GPU STATUS ---")
        for gpu in gpu_info:
            mem_pct = (int(gpu['mem_used']) / int(gpu['mem_total'])) * 100 if gpu['mem_total'] != 'N/A' else 0
            print(f"GPU {gpu['index']}: {gpu['name']}")
            print(f"  Usage: {gpu['util']}% | Memory: {gpu['mem_used']}/{gpu['mem_total']} MB ({mem_pct:.1f}%) | Temp: {gpu['temp']}°C")
    else:
        print("⚠️  Không thể lấy thông tin GPU")
    
    print()
    print("=" * 80)
    print("Nhấn Ctrl+C để thoát | Tự động cập nhật mỗi 5 giây")
    print("=" * 80)

def main():
    """Main loop"""
    try:
        while True:
            display_status()
            time.sleep(5)
    except KeyboardInterrupt:
        print("\n\nĐã dừng theo dõi.")

if __name__ == "__main__":
    main()

