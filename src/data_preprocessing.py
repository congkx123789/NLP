"""
DATA PREPROCESSING - PHIÊN BẢN ĐƠN GIẢN
Load dữ liệu từ nhiều nguồn
"""

import re
import json
import pickle
import os
from collections import Counter
from typing import List, Dict

import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path

# ============================================================================
# PATH CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
CUSTOM_CSV_PATH = PROJECT_ROOT / 'mtet_cleaned.csv'
# Set to 0 or negative to use all rows, or a positive number to limit
# Default: 0 (use all rows) - change to a number like '500000' to limit
_max_rows_env = os.environ.get('MTET_MAX_ROWS', '0')
CUSTOM_CSV_MAX_ROWS = int(_max_rows_env) if _max_rows_env and int(_max_rows_env) > 0 else None

# ============================================================================
# 1. LOAD DATASET
# ============================================================================

def load_iwslt_data():
    """
    Load IWSLT dataset với nhiều fallback options
    """
    # Option 0: Custom CSV (e.g., MTet mirror)
    if CUSTOM_CSV_PATH.exists():
        print("Đang tải dataset từ custom CSV:", CUSTOM_CSV_PATH)
        try:
            return load_custom_csv(CUSTOM_CSV_PATH)
        except Exception as e:  # noqa: BLE001
            print(f"  ✗ Failed custom CSV: {e}")

    print("Đang tải dataset IWSLT Vi-En...")
    
    # Option 1: Thử load từ Hugging Face
    try:
        from datasets import load_dataset
        print("  Thử Option 1: Hugging Face mt_eng_vietnamese...")
        dataset = load_dataset("mt_eng_vietnamese", "iwslt2015-vi-en", trust_remote_code=True)
        print("  ✓ Loaded successfully!")
        return dataset
    except Exception as e:
        print(f"  ✗ Failed: {e}")
    
    # Option 2: Thử dataset khác
    try:
        from datasets import load_dataset
        print("  Thử Option 2: Hugging Face iwslt2017...")
        dataset = load_dataset("iwslt2017", "iwslt2017-vi-en", trust_remote_code=True)
        print("  ✓ Loaded successfully!")
        return dataset
    except Exception as e:
        print(f"  ✗ Failed: {e}")
    
    # Option 3: Load từ local files (nếu đã download)
    try:
        print("  Thử Option 3: Load từ local files...")
        dataset = load_from_local()
        print("  ✓ Loaded successfully!")
        return dataset
    except Exception as e:
        print(f"  ✗ Failed: {e}")
    
    # Option 4: Tạo sample dataset nhỏ
    print("  ⚠️  Dùng Option 4: Sample dataset (chỉ để test)")
    print("  📝 Tải dataset thật từ: https://nlp.stanford.edu/projects/nmt/")
    return create_sample_dataset()

def load_from_local():
    """
    Load dataset từ file local
    Yêu cầu: Đã download và đặt trong data/raw/
    """
    from datasets import Dataset, DatasetDict
    
    data_dir = RAW_DATA_DIR
    
    # Đọc các file
    splits = {}
    for split in ['train', 'dev', 'test']:
        vi_file = data_dir / f'{split}.vi'
        en_file = data_dir / f'{split}.en'
        
        if not vi_file.exists() or not en_file.exists():
            raise FileNotFoundError(f"Không tìm thấy {vi_file} hoặc {en_file}")
        
        with open(vi_file, 'r', encoding='utf-8') as f:
            vi_lines = f.readlines()
        
        with open(en_file, 'r', encoding='utf-8') as f:
            en_lines = f.readlines()
        
        # Tạo dataset
        translations = [
            {'vi': vi.strip(), 'en': en.strip()}
            for vi, en in zip(vi_lines, en_lines)
        ]
        
        splits[split if split != 'dev' else 'validation'] = Dataset.from_dict({
            'translation': translations
        })
    
    return DatasetDict(splits)


def load_custom_csv(csv_path, train_ratio=0.98, val_ratio=0.01, seed=42, max_rows=None):
    """
    Load dataset từ CSV custom (ví dụ MTet) với cột src/tgt hoặc vi/en.
    """
    from datasets import Dataset, DatasetDict

    df = pd.read_csv(csv_path)
    if {'src', 'tgt'}.issubset(df.columns):
        df = df.rename(columns={'src': 'vi', 'tgt': 'en'})
    elif {'vi', 'en'}.issubset(df.columns):
        pass
    else:
        raise ValueError("CSV cần có cột 'src'/'tgt' hoặc 'vi'/'en'.")

    df = df[['vi', 'en']].dropna().reset_index(drop=True)
    if df.empty:
        raise ValueError("CSV không có dữ liệu hợp lệ.")

    original_total = len(df)
    max_rows = max_rows if max_rows is not None else CUSTOM_CSV_MAX_ROWS
    if max_rows is not None and max_rows > 0 and original_total > max_rows:
        print(f"  🔎 Sampling {max_rows} rows (từ {original_total}) để phù hợp bộ nhớ.")
        df = df.sample(n=max_rows, random_state=seed).reset_index(drop=True)
    elif max_rows is None or max_rows <= 0:
        print(f"  📊 Using all {original_total} rows from CSV.")

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    total = len(df)
    train_end = max(1, int(total * train_ratio))
    val_end = train_end + max(1, int(total * val_ratio))
    if val_end >= total:
        val_end = total - 1
    if val_end <= train_end:
        val_end = min(total - 1, train_end + 1)

    splits = {
        'train': df.iloc[:train_end],
        'validation': df.iloc[train_end:val_end],
        'test': df.iloc[val_end:]
    }

    dataset_dict = {}
    for split, split_df in splits.items():
        examples = [{'vi': row['vi'], 'en': row['en']} for _, row in split_df.iterrows()]
        dataset_dict[split] = Dataset.from_dict({'translation': examples})

    hf_dataset = DatasetDict(dataset_dict)
    print(f"  📊 Custom CSV dataset: train={len(hf_dataset['train'])}, "
          f"val={len(hf_dataset['validation'])}, test={len(hf_dataset['test'])}")

    return hf_dataset
def create_sample_dataset():
    """
    Tạo dataset mẫu để test code
    """
    from datasets import Dataset, DatasetDict
    
    # Sample Vietnamese-English pairs
    samples = [
        ('xin chào', 'hello'),
        ('tạm biệt', 'goodbye'),
        ('cảm ơn', 'thank you'),
        ('xin lỗi', 'sorry'),
        ('tôi tên là Nam', 'my name is Nam'),
        ('tôi là sinh viên', 'i am a student'),
        ('hôm nay thời tiết đẹp', 'the weather is nice today'),
        ('tôi đang học tiếng Anh', 'i am learning English'),
        ('bạn khỏe không', 'how are you'),
        ('tôi yêu Việt Nam', 'i love Vietnam'),
        ('chúc bạn một ngày tốt lành', 'have a nice day'),
        ('rất vui được gặp bạn', 'nice to meet you'),
        ('tôi đang làm việc', 'i am working'),
        ('hãy giúp tôi', 'please help me'),
        ('tôi không hiểu', 'i do not understand'),
        ('bạn nói tiếng Anh không', 'do you speak English'),
        ('tôi đói bụng', 'i am hungry'),
        ('mấy giờ rồi', 'what time is it'),
        ('tôi muốn đi', 'i want to go'),
        ('đây là gì', 'what is this'),
    ]
    
    # Tạo train set (lớn hơn)
    train_data = []
    for _ in range(200):  # Nhân lên
        for vi, en in samples:
            train_data.append({'vi': vi, 'en': en})
    
    # Val và test
    val_data = [{'vi': vi, 'en': en} for vi, en in samples[:5]] * 10
    test_data = [{'vi': vi, 'en': en} for vi, en in samples[5:10]] * 10
    
    dataset = DatasetDict({
        'train': Dataset.from_dict({'translation': train_data}),
        'validation': Dataset.from_dict({'translation': val_data}),
        'test': Dataset.from_dict({'translation': test_data})
    })
    
    print(f"  📊 Sample dataset: {len(train_data)} train, {len(val_data)} val, {len(test_data)} test")
    
    return dataset

# ============================================================================
# 2. CLEANING
# ============================================================================

def clean_text(text: str, lang: str = 'vi') -> str:
    """Làm sạch văn bản"""
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    text = re.sub(r'([.,!?;:])', r' \1 ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

def clean_dataset(dataset):
    """Làm sạch toàn bộ dataset"""
    print("\n" + "="*70)
    print("LÀM SẠCH DỮ LIỆU")
    print("="*70)
    
    cleaned_data = {
        'train': [],
        'validation': [],
        'test': []
    }
    
    for split in ['train', 'validation', 'test']:
        print(f"\nĐang làm sạch {split} set...")
        
        for example in tqdm(dataset[split], desc=f"Cleaning {split}"):
            vi_text = clean_text(example['translation']['vi'], 'vi')
            en_text = clean_text(example['translation']['en'], 'en')
            
            # Filter
            vi_words = len(vi_text.split())
            en_words = len(en_text.split())
            
            if 1 <= vi_words <= 100 and 1 <= en_words <= 100:
                ratio = max(vi_words, en_words) / max(min(vi_words, en_words), 1)
                if ratio <= 3:
                    cleaned_data[split].append({
                        'vi': vi_text,
                        'en': en_text
                    })
        
        print(f"  Giữ lại: {len(cleaned_data[split])}/{len(dataset[split])} cặp câu")
    
    return cleaned_data

# ============================================================================
# 3. VOCABULARY
# ============================================================================

class Vocabulary:
    """Lớp xây dựng và quản lý từ điển"""
    def __init__(self, freq_threshold=2):
        self.freq_threshold = freq_threshold
        self.word2idx = {}
        self.idx2word = {}
        self.word_freq = Counter()
        
        self.PAD_TOKEN = '<pad>'
        self.SOS_TOKEN = '<sos>'
        self.EOS_TOKEN = '<eos>'
        self.UNK_TOKEN = '<unk>'
        
        self.PAD_IDX = 0
        self.SOS_IDX = 1
        self.EOS_IDX = 2
        self.UNK_IDX = 3
        
    def build_vocabulary(self, sentences: List[str]):
        """Xây dựng từ điển từ danh sách câu"""
        print("Đang xây dựng từ điển...")
        
        for sentence in tqdm(sentences, desc="Counting words"):
            for word in sentence.split():
                self.word_freq[word] += 1
        
        idx = 0
        for token in [self.PAD_TOKEN, self.SOS_TOKEN, self.EOS_TOKEN, self.UNK_TOKEN]:
            self.word2idx[token] = idx
            self.idx2word[idx] = token
            idx += 1
        
        for word, freq in self.word_freq.most_common():
            if freq >= self.freq_threshold:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1
        
        print(f"Kích thước từ điển: {len(self.word2idx)}")
        
    def encode(self, sentence: str) -> List[int]:
        """Chuyển câu thành chuỗi index"""
        tokens = [self.SOS_IDX]
        for word in sentence.split():
            tokens.append(self.word2idx.get(word, self.UNK_IDX))
        tokens.append(self.EOS_IDX)
        return tokens
    
    def decode(self, indices: List[int]) -> str:
        """Chuyển chuỗi index thành câu"""
        words = []
        for idx in indices:
            if idx == self.EOS_IDX:
                break
            if idx not in [self.PAD_IDX, self.SOS_IDX]:
                words.append(self.idx2word.get(idx, self.UNK_TOKEN))
        return ' '.join(words)
    
    def __len__(self):
        return len(self.word2idx)

# ============================================================================
# 4. PREPARE DATA
# ============================================================================

def prepare_data_with_padding(cleaned_data, vi_vocab, en_vocab, max_len=100):
    """Chuẩn bị dữ liệu với padding"""
    print("\n" + "="*70)
    print("CHUẨN BỊ DỮ LIỆU VỚI PADDING")
    print("="*70)
    
    processed_data = {}
    
    for split in ['train', 'validation', 'test']:
        print(f"\nĐang xử lý {split} set...")
        
        src_data = []
        tgt_data = []
        
        for item in tqdm(cleaned_data[split], desc=f"Processing {split}"):
            src_tokens = vi_vocab.encode(item['vi'])
            tgt_tokens = en_vocab.encode(item['en'])
            
            if len(src_tokens) > max_len:
                src_tokens = src_tokens[:max_len-1] + [vi_vocab.EOS_IDX]
            if len(tgt_tokens) > max_len:
                tgt_tokens = tgt_tokens[:max_len-1] + [en_vocab.EOS_IDX]
            
            src_data.append(src_tokens)
            tgt_data.append(tgt_tokens)
        
        processed_data[split] = {
            'src': src_data,
            'tgt': tgt_data
        }
        
        print(f"  Số mẫu: {len(src_data)}")
    
    return processed_data

# ============================================================================
# 5. SAVE
# ============================================================================

def save_data(cleaned_data, vi_vocab, en_vocab, processed_data):
    """Lưu dữ liệu và từ điển"""
    print("\n" + "="*70)
    print("LƯU DỮ LIỆU")
    print("="*70)
    
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    
    with open(PROCESSED_DATA_DIR / 'cleaned_data.json', 'w', encoding='utf-8') as f:
        json.dump(cleaned_data, f, ensure_ascii=False, indent=2)
    print("✓ Đã lưu cleaned_data.json")
    
    with open(PROCESSED_DATA_DIR / 'vi_vocab.pkl', 'wb') as f:
        pickle.dump(vi_vocab, f)
    print("✓ Đã lưu vi_vocab.pkl")
    
    with open(PROCESSED_DATA_DIR / 'en_vocab.pkl', 'wb') as f:
        pickle.dump(en_vocab, f)
    print("✓ Đã lưu en_vocab.pkl")
    
    with open(PROCESSED_DATA_DIR / 'processed_data.pkl', 'wb') as f:
        pickle.dump(processed_data, f)
    print("✓ Đã lưu processed_data.pkl")

# ============================================================================
# 6. MAIN
# ============================================================================

def main():
    """Pipeline xử lý dữ liệu hoàn chỉnh"""
    
    print("\n" + "="*70)
    print("DATA PREPROCESSING PIPELINE")
    print("="*70)
    
    # Load dataset
    dataset = load_iwslt_data()
    
    # Explore
    print("\n" + "="*70)
    print("THỐNG KÊ DỮ LIỆU")
    print("="*70)
    for split in dataset.keys():
        print(f"  - {split}: {len(dataset[split])} cặp câu")
    
    # Clean
    cleaned_data = clean_dataset(dataset)
    
    # Build vocabularies
    print("\n" + "="*70)
    print("XÂY DỰNG TỪ ĐIỂN")
    print("="*70)
    
    vi_sentences = [item['vi'] for item in cleaned_data['train']]
    en_sentences = [item['en'] for item in cleaned_data['train']]
    
    print("\nTiếng Việt:")
    vi_vocab = Vocabulary(freq_threshold=2)
    vi_vocab.build_vocabulary(vi_sentences)
    
    print("\nTiếng Anh:")
    en_vocab = Vocabulary(freq_threshold=2)
    en_vocab.build_vocabulary(en_sentences)
    
    # Prepare data
    processed_data = prepare_data_with_padding(cleaned_data, vi_vocab, en_vocab)
    
    # Save
    save_data(cleaned_data, vi_vocab, en_vocab, processed_data)
    
    print("\n" + "="*70)
    print("✓✓✓ HOÀN TẤT XỬ LÝ DỮ LIỆU! ✓✓✓")
    print("="*70)
    print(f"\nTóm tắt:")
    print(f"  - Kích thước từ điển VI: {len(vi_vocab)}")
    print(f"  - Kích thước từ điển EN: {len(en_vocab)}")
    print(f"  - Train samples: {len(processed_data['train']['src'])}")
    print(f"  - Validation samples: {len(processed_data['validation']['src'])}")
    print(f"  - Test samples: {len(processed_data['test']['src'])}")
    
    print("\n📝 LƯU Ý:")
    if len(processed_data['train']['src']) < 10000:
        print("  ⚠️  Đang dùng sample dataset nhỏ!")
        print("  📥 Để có BLEU tốt, hãy download dataset thật:")
        print("     1. Vào: https://nlp.stanford.edu/projects/nmt/")
        print("     2. Download: IWSLT'15 Vietnamese-English")
        print("     3. Đặt vào: data/raw/")
        print("     4. Chạy lại script này")

if __name__ == "__main__":
    main()