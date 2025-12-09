"""
BƯỚC 1: TẠO BỘ TỪ ĐIỂN CHUNG (SHARED VOCABULARY)
Train BPE tokenizer từ text gốc để tạo shared vocabulary cho cả tiếng Việt và tiếng Anh
"""

from pathlib import Path
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

# ============================================================================
# PATH CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'

# ============================================================================
# BUILD SHARED VOCABULARY
# ============================================================================

def build_shared_vocab(
    vocab_size=32000,
    min_frequency=2,
    special_tokens=None,
    output_path=None
):
    """
    Train BPE tokenizer từ text files để tạo shared vocabulary
    
    Args:
        vocab_size: Kích thước vocabulary (mặc định 32000)
        min_frequency: Tần suất tối thiểu để giữ lại token
        special_tokens: List special tokens [PAD, SOS, EOS, UNK]
        output_path: Đường dẫn lưu tokenizer
        
    Returns:
        tokenizer: Trained tokenizer
    """
    if special_tokens is None:
        # Quan trọng: Đặt Special Tokens ĐÚNG THỨ TỰ
        # 0=PAD, 1=SOS, 2=EOS, 3=UNK (phải khớp với code hiện tại)
        special_tokens = ["<pad>", "<sos>", "<eos>", "<unk>"]
    
    if output_path is None:
        output_path = PROCESSED_DATA_DIR / 'tokenizer_shared.json'
    
    print("="*70)
    print("TẠO SHARED VOCABULARY (BPE TOKENIZER)")
    print("="*70)
    
    # 1. Cấu hình Tokenizer BPE
    print("\n1. Khởi tạo BPE Tokenizer...")
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    
    # Pre-tokenizer: ByteLevel (xử lý Unicode tốt)
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    
    # 2. Trainer configuration
    print(f"2. Cấu hình trainer:")
    print(f"   - Vocab size: {vocab_size}")
    print(f"   - Min frequency: {min_frequency}")
    print(f"   - Special tokens: {special_tokens}")
    
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        min_frequency=min_frequency,
        show_progress=True
    )
    
    # 3. Tìm file text gốc
    # Ưu tiên: MTet CSV (nếu có MTET_MAX_ROWS) > Raw files > cleaned_data.json
    files = []
    
    # Option 0: Dùng MTet CSV nếu có MTET_MAX_ROWS set
    from data_preprocessing import CUSTOM_CSV_PATH, CUSTOM_CSV_MAX_ROWS
    if CUSTOM_CSV_PATH.exists() and CUSTOM_CSV_MAX_ROWS and CUSTOM_CSV_MAX_ROWS > 0:
        print(f"\n3. Ưu tiên dùng MTet CSV với {CUSTOM_CSV_MAX_ROWS:,} câu:")
        print(f"   - {CUSTOM_CSV_PATH}")
        print(f"   Tạo temporary text files từ CSV...")
        
        import json
        import tempfile
        import pandas as pd
        
        # Đọc CSV
        df = pd.read_csv(CUSTOM_CSV_PATH, nrows=CUSTOM_CSV_MAX_ROWS)
        if {'src', 'tgt'}.issubset(df.columns):
            df = df.rename(columns={'src': 'vi', 'tgt': 'en'})
        elif {'vi', 'en'}.issubset(df.columns):
            pass
        else:
            raise ValueError("CSV cần có cột 'src'/'tgt' hoặc 'vi'/'en'")
        
        df = df[['vi', 'en']].dropna().reset_index(drop=True)
        
        # Tạo temp files
        temp_dir = Path(tempfile.mkdtemp())
        temp_vi = temp_dir / 'train.vi'
        temp_en = temp_dir / 'train.en'
        
        with open(temp_vi, 'w', encoding='utf-8') as f_vi, \
             open(temp_en, 'w', encoding='utf-8') as f_en:
            for _, row in df.iterrows():
                f_vi.write(str(row['vi']).strip() + '\n')
                f_en.write(str(row['en']).strip() + '\n')
        
        files = [str(temp_vi), str(temp_en)]
        print(f"   ✓ Đã tạo temp files: {len(df):,} cặp câu từ MTet CSV")
    
    # Option 1: Dùng raw files
    elif (RAW_DATA_DIR / 'train.vi').exists() and (RAW_DATA_DIR / 'train.en').exists():
        train_vi = RAW_DATA_DIR / 'train.vi'
        train_en = RAW_DATA_DIR / 'train.en'
        files = [str(train_vi), str(train_en)]
        print(f"\n3. Tìm thấy raw files:")
        print(f"   - {train_vi}")
        print(f"   - {train_en}")
    
    # Option 2: Fallback - dùng cleaned_data.json
    else:
        # Dùng cleaned_data.json nếu có
        cleaned_data_path = PROCESSED_DATA_DIR / 'cleaned_data.json'
        if cleaned_data_path.exists():
            print(f"\n3. Không tìm thấy raw files, dùng cleaned_data.json")
            print(f"   Tạo temporary text files từ cleaned_data.json...")
            
            import json
            import tempfile
            
            with open(cleaned_data_path, 'r', encoding='utf-8') as f:
                cleaned_data = json.load(f)
            
            # Tạo temp files
            temp_dir = Path(tempfile.mkdtemp())
            temp_vi = temp_dir / 'train.vi'
            temp_en = temp_dir / 'train.en'
            
            with open(temp_vi, 'w', encoding='utf-8') as f_vi, \
                 open(temp_en, 'w', encoding='utf-8') as f_en:
                for item in cleaned_data.get('train', []):
                    f_vi.write(item['vi'] + '\n')
                    f_en.write(item['en'] + '\n')
            
            files = [str(temp_vi), str(temp_en)]
            print(f"   ✓ Đã tạo temp files: {len(cleaned_data.get('train', []))} cặp câu")
        else:
            raise FileNotFoundError(
                f"Không tìm thấy dữ liệu để train tokenizer!\n"
                f"Vui lòng đảm bảo có một trong các file sau:\n"
                f"  - {train_vi} và {train_en}\n"
                f"  - {cleaned_data_path}"
            )
    
    # 4. Train tokenizer
    print(f"\n4. Đang train tokenizer từ {len(files)} file(s)...")
    print(f"   (Quá trình này có thể mất 5-10 phút tùy kích thước dữ liệu)")
    
    tokenizer.train(files, trainer)
    
    # 5. Lưu tokenizer
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path))
    
    print(f"\n5. ✓ Đã lưu tokenizer: {output_path}")
    
    # 6. Kiểm tra special tokens
    print(f"\n6. Kiểm tra Special Tokens:")
    print(f"   - PAD (<pad>): ID {tokenizer.token_to_id('<pad>')} (phải là 0)")
    print(f"   - SOS (<sos>): ID {tokenizer.token_to_id('<sos>')} (phải là 1)")
    print(f"   - EOS (<eos>): ID {tokenizer.token_to_id('<eos>')} (phải là 2)")
    print(f"   - UNK (<unk>): ID {tokenizer.token_to_id('<unk>')} (phải là 3)")
    
    # 7. Thống kê
    vocab_size_actual = tokenizer.get_vocab_size()
    print(f"\n7. Thống kê:")
    print(f"   - Vocab size thực tế: {vocab_size_actual}")
    print(f"   - File output: {output_path}")
    
    print("\n" + "="*70)
    print("✓ HOÀN TẤT TẠO SHARED VOCABULARY!")
    print("="*70)
    
    return tokenizer

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Build Shared Vocabulary')
    parser.add_argument('--vocab_size', type=int, default=32000,
                       help='Vocabulary size (default: 32000)')
    parser.add_argument('--min_frequency', type=int, default=2,
                       help='Minimum token frequency (default: 2)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output path for tokenizer (default: data/processed/tokenizer_shared.json)')
    
    args = parser.parse_args()
    
    tokenizer = build_shared_vocab(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        output_path=args.output
    )
    
    print("\n📝 BƯỚC TIẾP THEO:")
    print("   Chạy: python src/2_encode_data.py")
    print("   để encode lại dữ liệu với shared vocabulary này")

