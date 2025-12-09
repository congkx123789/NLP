from __future__ import annotations

"""
PHẦN C: HUẤN LUYỆN VÀ ĐÁNH GIÁ (FIXED)
Training loop, Loss function, Optimizer, Learning Rate Scheduler
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import _LRScheduler
from torch.cuda.amp import autocast, GradScaler
import math
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================================
# 1. LABEL SMOOTHING CROSS ENTROPY LOSS (FIXED)
# ============================================================================

class LabelSmoothingLoss(nn.Module):
    """
    Label Smoothing Cross Entropy Loss
    
    Làm mịn nhãn để tránh overfitting:
    - True label: 1 - smoothing
    - Other labels: smoothing / (vocab_size - 1)
    
    Args:
        vocab_size: Kích thước vocabulary
        pad_idx: Index của padding token (không tính loss)
        smoothing: Label smoothing factor (mặc định 0.1)
    """
    def __init__(self, vocab_size, pad_idx=0, smoothing=0.1):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
        
    def forward(self, pred, target):
        """
        Args:
            pred: Predictions [batch_size, seq_len, vocab_size]
            target: Target labels [batch_size, seq_len]
            
        Returns:
            loss: Scalar loss value
        """
        batch_size, seq_len, vocab_size = pred.size()
        
        # Reshape - FIXED: use .reshape() instead of .view() for non-contiguous tensors
        pred = pred.reshape(-1, vocab_size)  # [batch*seq_len, vocab_size]
        target = target.reshape(-1)  # [batch*seq_len]
        
        # Log softmax
        log_probs = torch.log_softmax(pred, dim=-1)
        
        # Tạo smoothed labels
        smoothed_targets = torch.zeros_like(log_probs)
        smoothed_targets.fill_(self.smoothing / (vocab_size - 2))  # -2 vì trừ true label và pad
        smoothed_targets.scatter_(1, target.unsqueeze(1), self.confidence)
        smoothed_targets[:, self.pad_idx] = 0  # Không tính loss cho padding
        
        # Mask padding
        mask = (target != self.pad_idx).float()
        
        # Tính loss
        loss = -(smoothed_targets * log_probs).sum(dim=-1)
        loss = (loss * mask).sum() / mask.sum()
        
        return loss

# ============================================================================
# 2. LEARNING RATE SCHEDULER - WARMUP + DECAY
# ============================================================================

class TransformerLRScheduler(_LRScheduler):
    """
    Learning Rate Scheduler với Warmup + Decay cho Adam optimizer
    
    lr = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5)) * decay_factor
    
    Args:
        optimizer: PyTorch optimizer
        d_model: Dimension của model
        warmup_steps: Số steps warmup (mặc định 4000)
        factor: Scaling factor (mặc định 1.0)
        decay_factor: Decay factor sau warmup (mặc định 0.8, giảm 20% mỗi epoch)
    """
    def __init__(self, optimizer, d_model, warmup_steps=4000, factor=1.0, decay_factor=0.95):
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.factor = factor
        self.decay_factor = decay_factor
        self.num_steps = 0
        self.last_epoch = 0
        
        super().__init__(optimizer)
        
    def get_lr(self):
        """
        Tính learning rate cho step hiện tại với decay
        """
        self.num_steps += 1
        
        # Base Transformer schedule
        base_lr = self.factor * (
            self.d_model ** (-0.5) *
            min(self.num_steps ** (-0.5), 
                self.num_steps * self.warmup_steps ** (-1.5))
        )
        
        # Apply decay after warmup (giảm dần sau khi warmup xong)
        if self.num_steps > self.warmup_steps:
            decay_steps = (self.num_steps - self.warmup_steps) // (self.warmup_steps // 2)
            lr = base_lr * (self.decay_factor ** decay_steps)
        else:
            lr = base_lr
        
        return [lr for _ in self.base_lrs]

# ============================================================================
# 3. PERPLEXITY METRIC
# ============================================================================

def calculate_perplexity(loss):
    """
    Tính Perplexity từ loss
    
    Perplexity = exp(loss)
    
    Args:
        loss: Cross-entropy loss
        
    Returns:
        perplexity: Perplexity score
    """
    return math.exp(min(loss, 100))  # Cap để tránh overflow

# ============================================================================
# 4. TRAINING FUNCTION
# ============================================================================

def train_epoch(
    model,
    train_loader,
    optimizer,
    scheduler,
    criterion,
    device,
    epoch,
    grad_accum_steps=1,
    use_amp=False,
    use_bf16=False,
    scaler: GradScaler | None = None,
):
    """
    Train một epoch
    
    Args:
        model: Transformer model
        train_loader: Training DataLoader
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        criterion: Loss function
        device: Device (cuda/cpu)
        epoch: Epoch number
        use_amp: Use float16 mixed precision (requires GradScaler)
        use_bf16: Use bfloat16 mixed precision (no GradScaler needed)
        scaler: GradScaler for float16 (not needed for bf16)
        
    Returns:
        avg_loss: Average loss
        avg_perplexity: Average perplexity
    """
    model.train()
    
    total_loss = 0
    total_tokens = 0
    
    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch}', ncols=120, file=None, dynamic_ncols=False)
    
    optimizer.zero_grad(set_to_none=True)
    # Chỉ dùng GradScaler cho float16, không cần cho bf16
    if use_amp and not use_bf16:
        scaler = scaler or GradScaler(enabled=True)
    num_batches = len(train_loader)

    for batch_idx, (src, tgt, src_len, tgt_len) in enumerate(progress_bar):
        # Move to device
        src = src.to(device)
        tgt = tgt.to(device)
        
        # Target input (bỏ token cuối) và output (bỏ token đầu)
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]
        
        # Autocast với dtype phù hợp
        if use_bf16:
            with autocast(enabled=True, dtype=torch.bfloat16):
                output = model(src, tgt_input)
                loss = criterion(output, tgt_output)
                loss_to_backward = loss / grad_accum_steps
        elif use_amp:
            with autocast(enabled=True):
                output = model(src, tgt_input)
                loss = criterion(output, tgt_output)
                loss_to_backward = loss / grad_accum_steps
        else:
            output = model(src, tgt_input)
            loss = criterion(output, tgt_output)
            loss_to_backward = loss / grad_accum_steps
        
        # Backward pass
        if use_amp and not use_bf16:
            scaler.scale(loss_to_backward).backward()
        else:
            loss_to_backward.backward()
        
        should_step = (
            ((batch_idx + 1) % grad_accum_steps == 0) or (batch_idx + 1 == num_batches)
        )
        
        if should_step:
            if use_amp and not use_bf16:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            if use_amp and not use_bf16:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        
        # Statistics
        num_tokens = (tgt_output != criterion.pad_idx).sum().item()
        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens
        
        # Update progress bar
        current_loss = loss.item()
        current_ppl = calculate_perplexity(current_loss)
        current_lr = scheduler.get_last_lr()[0]
        
        progress_bar.set_postfix({
            'loss': f'{current_loss:.4f}',
            'ppl': f'{current_ppl:.2f}',
            'lr': f'{current_lr:.6f}'
        })
    
    avg_loss = total_loss / total_tokens
    avg_perplexity = calculate_perplexity(avg_loss)
    
    return avg_loss, avg_perplexity

# ============================================================================
# 5. VALIDATION FUNCTION
# ============================================================================

def validate(model, val_loader, criterion, device, use_amp=False, use_bf16=False):
    """
    Đánh giá trên validation set
    
    Args:
        model: Transformer model
        val_loader: Validation DataLoader
        criterion: Loss function
        device: Device (cuda/cpu)
        use_amp: Use float16 mixed precision
        use_bf16: Use bfloat16 mixed precision
        
    Returns:
        avg_loss: Average loss
        avg_perplexity: Average perplexity
    """
    model.eval()
    
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for src, tgt, src_len, tgt_len in tqdm(val_loader, desc='Validation', ncols=120, file=None, dynamic_ncols=False):
            # Move to device
            src = src.to(device)
            tgt = tgt.to(device)
            
            # Target input và output
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            # Forward pass với dtype phù hợp
            if use_bf16:
                with autocast(enabled=True, dtype=torch.bfloat16):
                    output = model(src, tgt_input)
                    loss = criterion(output, tgt_output)
            elif use_amp:
                with autocast(enabled=True):
                    output = model(src, tgt_input)
                    loss = criterion(output, tgt_output)
            else:
                output = model(src, tgt_input)
                loss = criterion(output, tgt_output)
            
            # Statistics
            num_tokens = (tgt_output != criterion.pad_idx).sum().item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
    
    avg_loss = total_loss / total_tokens
    avg_perplexity = calculate_perplexity(avg_loss)
    
    return avg_loss, avg_perplexity

# ============================================================================
# 6. TRAINING LOOP
# ============================================================================

def train_model(
    model,
    train_loader,
    val_loader,
    num_epochs,
    device,
    d_model,
    warmup_steps=4000,
    label_smoothing=0.1,
    grad_accum_steps=1,
    precision='amp',
    checkpoint_dir='checkpoints',
    save_every=1,
    resume_from=None
):
    """
    Huấn luyện model hoàn chỉnh
    Args:
        model: Transformer model
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        num_epochs: Số epochs
        device: Device (cuda/cpu)
        d_model: Model dimension (để setup scheduler)
        warmup_steps: Warmup steps cho scheduler
        label_smoothing: Label smoothing factor
        checkpoint_dir: Directory để lưu checkpoints
        save_every: Lưu checkpoint mỗi N epochs
        resume_from: Path to checkpoint to resume from (optional)
        
    Returns:
        history: Dictionary chứa training history
    """
    use_amp = precision == 'amp' and device.type == 'cuda'
    use_bf16 = precision == 'bf16' and device.type == 'cuda'
    # Chỉ dùng GradScaler cho float16, bf16 không cần
    scaler = GradScaler(enabled=use_amp and not use_bf16) if use_amp and not use_bf16 else None

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=1.0,  # Sẽ được điều chỉnh bởi scheduler
        betas=(0.9, 0.98),
        eps=1e-9
    )
    
    # Setup scheduler with standard learning rate (factor=1.0)
    scheduler = TransformerLRScheduler(
        optimizer,
        d_model=d_model,
        warmup_steps=warmup_steps,
        factor=1.0
    )
    
    # Setup loss function
    criterion = LabelSmoothingLoss(
        vocab_size=model.output_layer.out_features if hasattr(model, 'output_layer') else model.decoder.fc_out.out_features,
        pad_idx=model.pad_idx,
        smoothing=label_smoothing
    )
    
    # Training history
    history = {
        'train_loss': [],
        'train_ppl': [],
        'val_loss': [],
        'val_ppl': [],
        'lr': []
    }
    
    best_val_loss = float('inf')
    start_epoch = 1
    
    # Resume from checkpoint if provided
    if resume_from and Path(resume_from).exists():
        print(f"\n→ Đang tiếp tục từ checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        history = checkpoint.get('history', history)
        best_val_loss = min(history.get('val_loss', [float('inf')]))
        print(f"→ Tiếp tục từ epoch {start_epoch}")
        print(f"→ Best validation loss trước đó: {best_val_loss:.4f}")
    
    print("="*70)
    print("BẮT ĐẦU HUẤN LUYỆN")
    print("="*70)
    print(f"Device: {device}")
    print(f"Number of epochs: {num_epochs}")
    print(f"Starting from epoch: {start_epoch}")
    print(f"Warmup steps: {warmup_steps}")
    print(f"Label smoothing: {label_smoothing}")
    print(f"Grad accumulation steps: {grad_accum_steps}")
    if use_bf16:
        print(f"Precision: BF16 (bfloat16 - recommended for stability)")
    elif use_amp:
        print(f"Precision: AMP (float16 mixed precision)")
    else:
        print(f"Precision: FP32")
    print("="*70 + "\n")
    
    for epoch in range(start_epoch, num_epochs + 1):
        epoch_start_time = time.time()
        
        # Training
        train_loss, train_ppl = train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            criterion,
            device,
            epoch,
            grad_accum_steps=grad_accum_steps,
            use_amp=use_amp,
            use_bf16=use_bf16,
            scaler=scaler,
        )
        
        # Validation
        val_loss, val_ppl = validate(
            model,
            val_loader,
            criterion,
            device,
            use_amp=use_amp,
            use_bf16=use_bf16,
        )
        
        epoch_time = time.time() - epoch_start_time
        
        # Lưu history
        history['train_loss'].append(train_loss)
        history['train_ppl'].append(train_ppl)
        history['val_loss'].append(val_loss)
        history['val_ppl'].append(val_ppl)
        history['lr'].append(scheduler.get_last_lr()[0])
        
        # In kết quả - single line format
        checkpoint_msg = ""
        best_msg = ""
        
        # Lưu checkpoint
        if epoch % save_every == 0:
            checkpoint_path = checkpoint_dir / f'checkpoint_epoch_{epoch}.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'history': history
            }, checkpoint_path)
            checkpoint_msg = " | ✓ Saved checkpoint"
        
        # Lưu best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = checkpoint_dir / 'best_model.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
                'val_ppl': val_ppl
            }, best_model_path)
            best_msg = " | ✓ New best model!"
        
        print(f"Epoch {epoch}/{num_epochs} | Time: {epoch_time:.2f}s | Train Loss: {train_loss:.4f} | Train PPL: {train_ppl:.2f} | Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f} | LR: {scheduler.get_last_lr()[0]:.6f}{checkpoint_msg}{best_msg}")
    
    print("\n" + "="*70)
    print("HOÀN TẤT HUẤN LUYỆN")
    print("="*70)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation perplexity: {calculate_perplexity(best_val_loss):.2f}")
    
    return history

# ============================================================================
# 7. PLOT TRAINING HISTORY
# ============================================================================

def plot_training_history(history, save_path='training_history.png'):
    """
    Vẽ đồ thị training history
    
    Args:
        history: Training history dictionary
        save_path: Path để lưu hình
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Plot Loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot Perplexity
    axes[1].plot(epochs, history['train_ppl'], 'b-', label='Train PPL')
    axes[1].plot(epochs, history['val_ppl'], 'r-', label='Val PPL')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Perplexity')
    axes[1].set_title('Training and Validation Perplexity')
    axes[1].legend()
    axes[1].grid(True)
    
    # Plot Learning Rate
    axes[2].plot(epochs, history['lr'], 'g-')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Learning Rate')
    axes[2].set_title('Learning Rate Schedule')
    axes[2].grid(True)
    
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved training history plot to {save_path}")
    plt.close()

# ============================================================================
# 8. LOAD CHECKPOINT
# ============================================================================

def load_checkpoint(model, checkpoint_path, device):
    """
    Load checkpoint
    
    Args:
        model: Transformer model
        checkpoint_path: Path to checkpoint
        device: Device
        
    Returns:
        model: Model with loaded weights
        checkpoint: Checkpoint dictionary
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded checkpoint from {checkpoint_path}")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Val Loss: {checkpoint.get('val_loss', 'N/A'):.4f}")
    
    return model, checkpoint