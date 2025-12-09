# Hướng dẫn cài đặt & chạy dự án

## 1) Chuẩn bị
- Checkpoint: `checkpoints/best_model.pt` (shared vocab 32k, cấu hình `custom_25m`).
- Tokenizer/vocab: `data/processed/tokenizer_shared.json` và `data/processed/shared_vocab_info.json`.
- Mã nguồn: thư mục `src/` và `requirements.txt`.

## 2) Tạo môi trường
```bash
cd /home/alida/Documents/Cursor/NLP
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 3) Dịch nhanh (CLI interactive)
```bash
python3 src/main_pipeline.py --stage 6 --model_size custom_25m --beam_size 5
```

## 4) Frontend Gradio
```bash
GRADIO_SERVER_PORT=7861 python3 src/app.py   # đổi port nếu 7860 bận
# hoặc: python3 src/app.py --server_port 7861
```
Mở URL in ra (ví dụ http://127.0.0.1:7861) và nhập câu tiếng Việt để dịch.

## 5) Evaluate / test (cần processed_data_shared.pkl)
```bash
python3 src/main_pipeline.py --stage 5 --model_size custom_25m --beam_size 5
```

## 6) Train tiếp / resume (tùy chọn)
```bash
python3 src/main_pipeline.py --stage 4 --model_size custom_25m --epochs 20 --batch_size 128 \
  --grad_accum_steps 2 --precision bf16
```

## 7) Thử nhanh bằng script
```bash
python3 - <<'PY'
import sys, torch
from pathlib import Path
root = Path('/home/alida/Documents/Cursor/NLP'); sys.path.append(str(root/'src'))
from complete_transformer import create_model
from shared_vocab_utils import load_shared_vocab_info, create_shared_vocab_wrapper
from inference_evaluation import translate_sentence
info = load_shared_vocab_info()
vi_vocab, en_vocab = create_shared_vocab_wrapper()
model, cfg = create_model(info['vocab_size'], info['vocab_size'], model_size='custom_25m',
                          pad_idx=info['pad_id'], use_shared_vocab=True, use_weight_tying=True)
ckpt = torch.load(root/'checkpoints'/'best_model.pt', map_location='cpu')
model.load_state_dict(ckpt['model_state_dict']); model.eval()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model.to(device)
for s in ["xin chào, hôm nay thời tiết thế nào?", "trí tuệ nhân tạo đang thay đổi thế giới."]:
    print("VI:", s)
    print("EN:", translate_sentence(model, s, vi_vocab, en_vocab, device, use_beam_search=True, beam_size=5), "\\n")
PY
```

Ghi chú:
- Không có CUDA vẫn chạy CPU (chậm hơn); nếu có GPU, ưu tiên bf16/amp.
- Giữ nguyên cấu trúc thư mục khi copy sang máy khác.
- Nếu dùng checkpoint khác, đổi tên/copy thành `checkpoints/best_model.pt` hoặc chỉnh đường dẫn trong code.

