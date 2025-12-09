"""
MAIN PIPELINE - HOÀN CHỈNH (FIXED)
Script chính để chạy toàn bộ pipeline: Data → Train → Evaluate
"""

import torch
import argparse
import os
import pickle
import json
from pathlib import Path

# Import modules - IMPORTANT: Import Vocabulary class
from data_preprocessing import main as prepare_data, Vocabulary
from dataloader_module import create_dataloaders_with_bucketing, load_data_and_vocab
from complete_transformer import create_model, print_model_info
from training_module import train_model, plot_training_history, load_checkpoint
from inference_evaluation import (
    evaluate_model, print_sample_translations, 
    save_translations, interactive_translation
)

# ============================================================================
# PATH SETUP & CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
CHECKPOINT_DIR = PROJECT_ROOT / 'checkpoints'
RESULTS_DIR = PROJECT_ROOT / 'results'
LOGS_DIR = PROJECT_ROOT / 'logs'


class Config:
    """
    Configuration cho training
    """
    # Data
    data_dir = DATA_DIR
    checkpoint_dir = CHECKPOINT_DIR
    results_dir = RESULTS_DIR
    logs_dir = LOGS_DIR
    
    # Model
    # Cấu hình cho 1M dataset: ~25M parameters, 32k shared vocab
    model_size = 'medium'  # 'tiny', 'small', 'medium' (~25M), 'base', 'large'
    use_weight_tying = True   # Weight tying enabled (tiết kiệm ~50% vocab params)
    
    # Training - Tối ưu cho RTX 5060 Ti 16GB
    num_epochs = 20
    batch_size = 128  # Batch size lớn để tận dụng GPU
    grad_accum_steps = 2  # Effective batch = 128 * 2 = 256
    warmup_steps = 4000
    label_smoothing = 0.1
    gradient_clip = 1.0
    precision = 'bf16'  # 'bf16' (recommended), 'amp' (float16), hoặc 'fp32'
    
    # Decoding
    beam_size = 5
    max_decode_len = 100
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Num workers - set to 0 on Windows to avoid multiprocessing issues
    import platform
    num_workers = 0 if platform.system() == 'Windows' else 2
    
    # Checkpoint
    save_every = 1
    
    def __str__(self):
        config_str = "\n" + "="*70 + "\n"
        config_str += "CONFIGURATION\n"
        config_str += "="*70 + "\n"
        for key, value in self.__dict__.items():
            if not key.startswith('_'):
                config_str += f"{key}: {value}\n"
        config_str += "="*70 + "\n"
        return config_str

# ============================================================================
# MAIN FUNCTIONS
# ============================================================================

def setup_directories():
    """
    Tạo các thư mục cần thiết
    """
    for directory in [CHECKPOINT_DIR, RESULTS_DIR, LOGS_DIR]:
        os.makedirs(directory, exist_ok=True)
    print("✓ Created directories")

def stage_1_prepare_data():
    """
    STAGE 1: Chuẩn bị dữ liệu (Shared Vocabulary) - 1M dataset từ MTet
    """
    print("\n" + "="*70)
    print("STAGE 1: CHUẨN BỊ DỮ LIỆU (SHARED VOCABULARY - 1M DATASET)")
    print("="*70 + "\n")
    
    # Kiểm tra xem đã có shared vocab data chưa
    shared_data_files = [
        PROCESSED_DATA_DIR / 'tokenizer_shared.json',
        PROCESSED_DATA_DIR / 'processed_data_shared.pkl',
        PROCESSED_DATA_DIR / 'shared_vocab_info.json'
    ]
    
    if all(os.path.exists(f) for f in shared_data_files):
        print("✓ Shared vocabulary data đã được chuẩn bị trước đó")
        print(f"  - Tokenizer: {shared_data_files[0]}")
        print(f"  - Processed data: {shared_data_files[1]}")
        print(f"  - Vocab info: {shared_data_files[2]}")
        
        # Kiểm tra số lượng data
        import pickle
        with open(shared_data_files[1], 'rb') as f:
            data = pickle.load(f)
        train_size = len(data.get('train', []))
        print(f"  - Train samples: {train_size:,}")
        
        if train_size < 500000:
            print(f"\n⚠️  Dataset hiện tại chỉ có {train_size:,} câu")
            print("   Để train 1M dataset, cần tạo lại từ MTet CSV")
            response = input("Bạn có muốn tạo lại với 1M câu từ MTet không? (y/n): ")
            if response.lower() == 'y':
                print("\n→ Đang tạo lại với 1M câu từ MTet...")
                import os
                os.environ['MTET_MAX_ROWS'] = '1000000'
                # Chạy lại build vocab và encode
                from subprocess import run
                run(['python3', 'src/1_build_shared_vocab.py'], check=True)
                run(['python3', 'src/2_encode_data.py'], check=True)
                print("✓ Đã tạo lại với 1M câu!")
        else:
            response = input("Bạn có muốn chuẩn bị lại không? (y/n): ")
            if response.lower() != 'y':
                print("→ Bỏ qua stage 1")
                return
    else:
        # Tự động setup với 1M câu từ MTet
        print("📝 Tự động setup shared vocabulary với 1M câu từ MTet...")
        import os
        os.environ['MTET_MAX_ROWS'] = '1000000'
        
        print("\n→ Chạy: python src/1_build_shared_vocab.py")
        from subprocess import run
        try:
            run(['python3', 'src/1_build_shared_vocab.py'], check=True)
            print("\n→ Chạy: python src/2_encode_data.py")
            run(['python3', 'src/2_encode_data.py'], check=True)
            print("\n✓ Đã setup xong với 1M câu!")
        except Exception as e:
            print(f"\n⚠️  Lỗi khi setup: {e}")
            print("Vui lòng chạy thủ công:")
            print("  1. export MTET_MAX_ROWS=1000000")
            print("  2. python src/1_build_shared_vocab.py")
            print("  3. python src/2_encode_data.py")
            return
    
    print("\n✓ HOÀN TẤT STAGE 1")

def stage_2_create_model(config):
    """
    STAGE 2: Tạo model với Shared Vocabulary
    """
    print("\n" + "="*70)
    print("STAGE 2: TẠO MODEL (SHARED VOCABULARY)")
    print("="*70 + "\n")
    
    # Load shared vocabulary
    from shared_vocab_utils import load_shared_vocab_info, create_shared_vocab_wrapper
    
    vocab_info = load_shared_vocab_info()
    vocab_size = vocab_info['vocab_size']
    pad_idx = vocab_info['pad_id']
    
    print(f"Loading shared vocabulary:")
    print(f"  - Vocab size: {vocab_size}")
    print(f"  - PAD ID: {pad_idx}")
    print(f"  - SOS ID: {vocab_info['sos_id']}")
    print(f"  - EOS ID: {vocab_info['eos_id']}")
    
    # Tạo shared vocab wrappers
    vi_vocab, en_vocab = create_shared_vocab_wrapper()
    
    print(f"\n✓ Shared vocabulary loaded (cả 2 ngôn ngữ dùng chung)")
    
    # Tạo model với shared vocab
    model, model_config = create_model(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        model_size=config.model_size,
        pad_idx=pad_idx,
        use_shared_vocab=True,
        use_weight_tying=config.use_weight_tying
    )
    
    # Print model info
    print_model_info(model, config.model_size, use_shared_vocab=True)
    
    # Move to device
    device = torch.device(config.device)
    model = model.to(device)
    
    print(f"\n✓ Model moved to {device}")
    print("✓ HOÀN TẤT STAGE 2")
    
    return model, vi_vocab, en_vocab, model_config

def stage_3_prepare_dataloaders(config):
    """
    STAGE 3: Chuẩn bị DataLoaders với Shared Vocabulary
    """
    print("\n" + "="*70)
    print("STAGE 3: CHUẨN BỊ DATALOADERS (SHARED VOCABULARY)")
    print("="*70 + "\n")
    
    # Load shared vocab data
    from dataloader_module import load_data_and_vocab
    
    processed_data, vi_vocab, en_vocab = load_data_and_vocab(use_shared_vocab=True)
    
    print(f"✓ Loaded shared vocab data:")
    print(f"  - Train: {len(processed_data['train']['src'])} cặp câu")
    print(f"  - Validation: {len(processed_data['validation']['src'])} cặp câu")
    print(f"  - Test: {len(processed_data['test']['src'])} cặp câu")
    
    # Tạo dataloaders
    train_loader, val_loader, test_loader = create_dataloaders_with_bucketing(
        processed_data,
        batch_size=config.batch_size,
        num_workers=config.num_workers
    )
    
    print("\n✓ HOÀN TẤT STAGE 3")
    
    return train_loader, val_loader, test_loader

def stage_4_train_model(model, train_loader, val_loader, config, model_config):
    """
    STAGE 4: Huấn luyện model
    """
    print("\n" + "="*70)
    print("STAGE 4: HUẤN LUYỆN MODEL")
    print("="*70 + "\n")
    
    # Kiểm tra có checkpoint không và tự động tiếp tục
    resume_from = None
    best_model_path = Path(config.checkpoint_dir) / 'best_model.pt'
    checkpoint_epoch_1 = Path(config.checkpoint_dir) / 'checkpoint_epoch_1.pt'
    
    # Tìm checkpoint mới nhất
    if checkpoint_epoch_1.exists():
        # Tìm epoch cao nhất
        max_epoch = 1
        for epoch_file in Path(config.checkpoint_dir).glob('checkpoint_epoch_*.pt'):
            try:
                epoch_num = int(epoch_file.stem.split('_')[-1])
                if epoch_num > max_epoch:
                    max_epoch = epoch_num
            except:
                pass
        if max_epoch > 0:
            resume_from = Path(config.checkpoint_dir) / f'checkpoint_epoch_{max_epoch}.pt'
            if resume_from.exists():
                print(f"→ Tìm thấy checkpoint: {resume_from}")
                print(f"→ Tự động tiếp tục training từ epoch {max_epoch + 1}")
    
    # Train
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config.num_epochs,
        device=torch.device(config.device),
        d_model=model_config['d_model'],
        warmup_steps=config.warmup_steps,
        label_smoothing=config.label_smoothing,
        grad_accum_steps=config.grad_accum_steps,
        precision=config.precision,
        checkpoint_dir=config.checkpoint_dir,
        save_every=config.save_every,
        resume_from=str(resume_from) if resume_from else None
    )
    
    # Plot history
    training_plot_path = Path(config.results_dir) / 'training_history.png'
    plot_training_history(history, save_path=training_plot_path)
    
    # Save history
    training_history_path = Path(config.results_dir) / 'training_history.json'
    with open(training_history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n✓ HOÀN TẤT STAGE 4")
    
    return history

def stage_5_evaluate_model(model, test_loader, vi_vocab, en_vocab, config):
    """
    STAGE 5: Đánh giá model
    """
    print("\n" + "="*70)
    print("STAGE 5: ĐÁNH GIÁ MODEL")
    print("="*70 + "\n")
    
    device = torch.device(config.device)
    
    # Load best model
    best_model_path = Path(config.checkpoint_dir) / 'best_model.pt'
    if os.path.exists(best_model_path):
        print("Loading best model...")
        model, _ = load_checkpoint(model, best_model_path, device)
    
    # Evaluate với Greedy Search
    print("\n--- GREEDY SEARCH ---")
    bleu_greedy, translations_greedy = evaluate_model(
        model, test_loader, vi_vocab, en_vocab, device,
        use_beam_search=False, max_len=config.max_decode_len
    )
    
    # Evaluate với Beam Search
    print("\n--- BEAM SEARCH ---")
    bleu_beam, translations_beam = evaluate_model(
        model, test_loader, vi_vocab, en_vocab, device,
        use_beam_search=True, beam_size=config.beam_size, max_len=config.max_decode_len
    )
    
    # In samples
    print("\n" + "="*70)
    print("GREEDY SEARCH SAMPLES")
    print("="*70)
    print_sample_translations(translations_greedy, num_samples=10)
    
    print("\n" + "="*70)
    print("BEAM SEARCH SAMPLES")
    print("="*70)
    print_sample_translations(translations_beam, num_samples=10)
    
    # Save translations
    save_translations(translations_greedy, Path(config.results_dir) / 'translations_greedy.txt')
    save_translations(translations_beam, Path(config.results_dir) / 'translations_beam.txt')
    
    # Save scores
    scores = {
        'greedy_bleu': bleu_greedy,
        'beam_bleu': bleu_beam,
        'beam_size': config.beam_size
    }
    
    with open(Path(config.results_dir) / 'bleu_scores.json', 'w') as f:
        json.dump(scores, f, indent=2)
    
    print("\n" + "="*70)
    print("KẾT QUẢ CUỐI CÙNG")
    print("="*70)
    print(f"Greedy Search BLEU: {bleu_greedy:.2f}")
    print(f"Beam Search BLEU: {bleu_beam:.2f}")
    print(f"Improvement: {bleu_beam - bleu_greedy:.2f}")
    print("="*70)
    
    print("\n✓ HOÀN TẤT STAGE 5")
    
    return bleu_greedy, bleu_beam

def stage_6_interactive_mode(model, vi_vocab, en_vocab, config):
    """
    STAGE 6: Chế độ dịch tương tác
    """
    print("\n" + "="*70)
    print("STAGE 6: CHẾ ĐỘ DỊCH TƯƠNG TÁC")
    print("="*70 + "\n")
    
    device = torch.device(config.device)
    
    # Load best model
    best_model_path = os.path.join(config.checkpoint_dir, 'best_model.pt')
    if os.path.exists(best_model_path):
        model, _ = load_checkpoint(model, best_model_path, device)
    
    # Interactive translation
    interactive_translation(
        model, vi_vocab, en_vocab, device,
        use_beam_search=True, beam_size=config.beam_size
    )
    
    print("\n✓ HOÀN TẤT STAGE 6")

# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    """
    Main pipeline
    """
    # Parse arguments
    parser = argparse.ArgumentParser(description='Transformer Machine Translation')
    parser.add_argument('--stage', type=str, default='all', 
                       help='Which stage to run: all, 1, 2, 3, 4, 5, 6')
    parser.add_argument('--model_size', type=str, default='medium',
                       help='Model size: tiny, small, medium (~25M), base, large')
    parser.add_argument('--epochs', type=int, default=20,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--beam_size', type=int, default=5,
                       help='Beam size for beam search')
    parser.add_argument('--grad_accum_steps', type=int, default=2,
                       help='Gradient accumulation steps (effective batch = batch_size * grad_accum_steps)')
    parser.add_argument('--precision', type=str, default='bf16', choices=['bf16', 'amp', 'fp32'],
                       help='Training precision: bf16 (bfloat16, recommended), amp (float16), or fp32')
    parser.add_argument('--no_weight_tying', action='store_true',
                       help='Disable weight tying (default: weight tying enabled)')
    args = parser.parse_args()
    
    # Setup config
    config = Config()
    config.model_size = args.model_size
    config.num_epochs = args.epochs
    config.batch_size = args.batch_size
    config.beam_size = args.beam_size
    config.grad_accum_steps = max(1, args.grad_accum_steps)
    config.precision = args.precision
    config.use_weight_tying = not args.no_weight_tying
    
    print(config)
    
    # Setup directories
    setup_directories()
    
    # Run stages
    stage = args.stage.lower()
    
    if stage in ['all', '1']:
        stage_1_prepare_data()
    
    if stage in ['all', '2', '3', '4', '5', '6']:
        model, vi_vocab, en_vocab, model_config = stage_2_create_model(config)
    
    if stage in ['all', '3', '4', '5']:
        train_loader, val_loader, test_loader = stage_3_prepare_dataloaders(config)
    
    if stage in ['all', '4']:
        history = stage_4_train_model(model, train_loader, val_loader, config, model_config)
    
    if stage in ['all', '5']:
        bleu_greedy, bleu_beam = stage_5_evaluate_model(
            model, test_loader, vi_vocab, en_vocab, config
        )
    
    if stage in ['6', 'interactive']:
        stage_6_interactive_mode(model, vi_vocab, en_vocab, config)
    
    print("\n" + "="*70)
    print("🎉 HOÀN TẤT TOÀN BỘ PIPELINE!")
    print("="*70)

# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    main()