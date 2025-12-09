"""
BƯỚC 2: ENCODE LẠI DỮ LIỆU VỚI SHARED VOCABULARY
Dùng tokenizer_shared.json để encode lại tất cả dữ liệu từ text gốc
"""

import json
import pickle
from pathlib import Path
from tokenizers import Tokenizer
from tqdm import tqdm

# ============================================================================
# PATH CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'

# ============================================================================
# ENCODE DATA WITH SHARED VOCABULARY
# ============================================================================

def encode_file_with_shared_vocab(src_file, tgt_file, tokenizer, split_name='train'):
    """
    Encode một cặp file (source và target) với shared tokenizer
    
    Args:
        src_file: Path to source file (Vietnamese)
        tgt_file: Path to target file (English)
        tokenizer: Shared tokenizer
        split_name: Name of split (train/validation/test)
        
    Returns:
        data: List of (src_ids, tgt_ids) tuples
    """
    print(f"\nĐang encode {split_name} set...")
    
    # Lấy special token IDs
    SOS_ID = tokenizer.token_to_id("<sos>")  # Thường là 1
    EOS_ID = tokenizer.token_to_id("<eos>")  # Thường là 2
    
    if SOS_ID is None or EOS_ID is None:
        raise ValueError("Không tìm thấy <sos> hoặc <eos> trong tokenizer!")
    
    data = []
    
    # Đọc và encode từng cặp câu
    with open(src_file, 'r', encoding='utf-8') as f_src, \
         open(tgt_file, 'r', encoding='utf-8') as f_tgt:
        
        src_lines = f_src.readlines()
        tgt_lines = f_tgt.readlines()
        
        if len(src_lines) != len(tgt_lines):
            print(f"⚠️  Warning: Số dòng không khớp ({len(src_lines)} vs {len(tgt_lines)})")
            min_len = min(len(src_lines), len(tgt_lines))
            src_lines = src_lines[:min_len]
            tgt_lines = tgt_lines[:min_len]
        
        # Encode từng cặp
        for src_text, tgt_text in tqdm(zip(src_lines, tgt_lines), 
                                       total=len(src_lines), 
                                       desc=f"Encoding {split_name}"):
            # Clean và encode
            src_text = src_text.strip()
            tgt_text = tgt_text.strip()
            
            if not src_text or not tgt_text:
                continue
            
            # Encode text -> IDs
            src_encoded = tokenizer.encode(src_text)
            tgt_encoded = tokenizer.encode(tgt_text)
            
            src_ids = src_encoded.ids
            tgt_ids = tgt_encoded.ids
            
            # Thêm SOS và EOS thủ công để đảm bảo đúng format
            # Format: [SOS, ...token_ids..., EOS]
            src_full = [SOS_ID] + src_ids + [EOS_ID]
            tgt_full = [SOS_ID] + tgt_ids + [EOS_ID]
            
            # Filter quá dài (giới hạn 100 tokens)
            if len(src_full) > 100:
                src_full = src_full[:99] + [EOS_ID]
            if len(tgt_full) > 100:
                tgt_full = tgt_full[:99] + [EOS_ID]
            
            data.append((src_full, tgt_full))
    
    print(f"  ✓ Đã encode {len(data)} cặp câu")
    return data

def encode_from_cleaned_data(tokenizer, cleaned_data_path):
    """
    Encode từ cleaned_data.json nếu không có raw files
    
    Args:
        tokenizer: Shared tokenizer
        cleaned_data_path: Path to cleaned_data.json
        
    Returns:
        processed_data: Dict với keys 'train', 'validation', 'test'
    """
    print("\nĐang encode từ cleaned_data.json...")
    
    with open(cleaned_data_path, 'r', encoding='utf-8') as f:
        cleaned_data = json.load(f)
    
    SOS_ID = tokenizer.token_to_id("<sos>")
    EOS_ID = tokenizer.token_to_id("<eos>")
    
    processed_data = {
        'train': [],
        'validation': [],
        'test': []
    }
    
    for split in ['train', 'validation', 'test']:
        print(f"\nĐang encode {split} set...")
        
        for item in tqdm(cleaned_data.get(split, []), desc=f"Encoding {split}"):
            src_text = item['vi'].strip()
            tgt_text = item['en'].strip()
            
            if not src_text or not tgt_text:
                continue
            
            # Encode
            src_encoded = tokenizer.encode(src_text)
            tgt_encoded = tokenizer.encode(tgt_text)
            
            src_ids = [SOS_ID] + src_encoded.ids + [EOS_ID]
            tgt_ids = [SOS_ID] + tgt_encoded.ids + [EOS_ID]
            
            # Filter quá dài
            if len(src_ids) > 100:
                src_ids = src_ids[:99] + [EOS_ID]
            if len(tgt_ids) > 100:
                tgt_ids = tgt_ids[:99] + [EOS_ID]
            
            processed_data[split].append((src_ids, tgt_ids))
        
        print(f"  ✓ {split}: {len(processed_data[split])} cặp câu")
    
    return processed_data

def main():
    """
    Main function để encode lại toàn bộ dữ liệu
    """
    print("="*70)
    print("ENCODE LẠI DỮ LIỆU VỚI SHARED VOCABULARY")
    print("="*70)
    
    # 1. Load shared tokenizer
    tokenizer_path = PROCESSED_DATA_DIR / 'tokenizer_shared.json'
    
    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy tokenizer_shared.json!\n"
            f"Vui lòng chạy: python src/1_build_shared_vocab.py trước"
        )
    
    print(f"\n1. Đang load tokenizer từ: {tokenizer_path}")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    print(f"   ✓ Vocab size: {tokenizer.get_vocab_size()}")
    
    # 2. Kiểm tra và encode data
    # Ưu tiên: MTet CSV (nếu có MTET_MAX_ROWS) > Raw files > cleaned_data.json
    processed_data = {}
    
    # Option 0: Dùng MTet CSV nếu có MTET_MAX_ROWS set
    from data_preprocessing import CUSTOM_CSV_PATH, CUSTOM_CSV_MAX_ROWS
    if CUSTOM_CSV_PATH.exists() and CUSTOM_CSV_MAX_ROWS and CUSTOM_CSV_MAX_ROWS > 0:
        print("\n2. Ưu tiên dùng MTet CSV với 1M câu...")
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
        total = len(df)
        
        # Split: 90% train, 5% val, 5% test
        train_end = int(total * 0.90)
        val_end = train_end + int(total * 0.05)
        
        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]
        
        print(f"   - Total: {total:,} cặp câu")
        print(f"   - Train: {len(train_df):,} ({len(train_df)/total*100:.1f}%)")
        print(f"   - Validation: {len(val_df):,} ({len(val_df)/total*100:.1f}%)")
        print(f"   - Test: {len(test_df):,} ({len(test_df)/total*100:.1f}%)")
        
        # Encode từng split
        SOS_ID = tokenizer.token_to_id("<sos>")
        EOS_ID = tokenizer.token_to_id("<eos>")
        
        def encode_split(split_df, split_name):
            data = []
            for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Encoding {split_name}"):
                src_text = str(row['vi']).strip()
                tgt_text = str(row['en']).strip()
                
                if not src_text or not tgt_text:
                    continue
                
                src_encoded = tokenizer.encode(src_text)
                tgt_encoded = tokenizer.encode(tgt_text)
                
                src_ids = [SOS_ID] + src_encoded.ids + [EOS_ID]
                tgt_ids = [SOS_ID] + tgt_encoded.ids + [EOS_ID]
                
                if len(src_ids) > 100:
                    src_ids = src_ids[:99] + [EOS_ID]
                if len(tgt_ids) > 100:
                    tgt_ids = tgt_ids[:99] + [EOS_ID]
                
                data.append((src_ids, tgt_ids))
            return data
        
        processed_data['train'] = encode_split(train_df, 'train')
        processed_data['validation'] = encode_split(val_df, 'validation')
        processed_data['test'] = encode_split(test_df, 'test')
    
    # Option 1: Có raw files
    elif all(f.exists() for f in [RAW_DATA_DIR / 'train.vi', RAW_DATA_DIR / 'train.en']):
        train_vi = RAW_DATA_DIR / 'train.vi'
        train_en = RAW_DATA_DIR / 'train.en'
        dev_vi = RAW_DATA_DIR / 'dev.vi'
        dev_en = RAW_DATA_DIR / 'dev.en'
        test_vi = RAW_DATA_DIR / 'test.vi'
        test_en = RAW_DATA_DIR / 'test.en'
        print("\n2. Tìm thấy raw files, đang encode...")
        
        # Encode train
        train_data = encode_file_with_shared_vocab(
            train_vi, train_en, tokenizer, 'train'
        )
        processed_data['train'] = train_data
        
        # Encode validation (nếu có)
        if dev_vi.exists() and dev_en.exists():
            val_data = encode_file_with_shared_vocab(
                dev_vi, dev_en, tokenizer, 'validation'
            )
            processed_data['validation'] = val_data
        else:
            print("\n⚠️  Không tìm thấy dev files, bỏ qua validation set")
            processed_data['validation'] = []
        
        # Encode test (nếu có)
        if test_vi.exists() and test_en.exists():
            test_data = encode_file_with_shared_vocab(
                test_vi, test_en, tokenizer, 'test'
            )
            processed_data['test'] = test_data
        else:
            print("\n⚠️  Không tìm thấy test files, bỏ qua test set")
            processed_data['test'] = []
    
    # Option 2: Dùng cleaned_data.json
    else:
        cleaned_data_path = PROCESSED_DATA_DIR / 'cleaned_data.json'
        
        if not cleaned_data_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy raw files hoặc cleaned_data.json!\n"
                f"Vui lòng đảm bảo có một trong các file sau:\n"
                f"  - {train_vi}, {train_en}\n"
                f"  - {cleaned_data_path}"
            )
        
        print("\n2. Không tìm thấy raw files, dùng cleaned_data.json...")
        processed_data = encode_from_cleaned_data(tokenizer, cleaned_data_path)
    
    # 3. Lưu processed data
    print("\n3. Đang lưu processed data...")
    
    # Format: {'train': [(src_ids, tgt_ids), ...], ...}
    output_path = PROCESSED_DATA_DIR / 'processed_data_shared.pkl'
    
    with open(output_path, 'wb') as f:
        pickle.dump(processed_data, f)
    
    print(f"   ✓ Đã lưu: {output_path}")
    
    # 4. Thống kê
    print("\n4. Thống kê:")
    print(f"   - Train: {len(processed_data['train'])} cặp câu")
    print(f"   - Validation: {len(processed_data['validation'])} cặp câu")
    print(f"   - Test: {len(processed_data['test'])} cặp câu")
    
    # 5. Lưu thông tin tokenizer (để dùng sau)
    tokenizer_info = {
        'vocab_size': tokenizer.get_vocab_size(),
        'sos_id': tokenizer.token_to_id("<sos>"),
        'eos_id': tokenizer.token_to_id("<eos>"),
        'pad_id': tokenizer.token_to_id("<pad>"),
        'unk_id': tokenizer.token_to_id("<unk>"),
        'tokenizer_path': str(tokenizer_path)
    }
    
    info_path = PROCESSED_DATA_DIR / 'shared_vocab_info.json'
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(tokenizer_info, f, indent=2)
    
    print(f"   ✓ Đã lưu tokenizer info: {info_path}")
    
    print("\n" + "="*70)
    print("✓ HOÀN TẤT ENCODE DỮ LIỆU!")
    print("="*70)
    
    print("\n📝 BƯỚC TIẾP THEO:")
    print("   1. Cập nhật model để hỗ trợ shared vocabulary")
    print("   2. Chạy training với shared vocab mode")

# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    main()

