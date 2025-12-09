"""
SETUP PROJECT - TỰ ĐỘNG TẠO CẤU TRÚC THƯ MỤC
Chạy script này để tạo toàn bộ cấu trúc project
"""

import os
import sys
from pathlib import Path

def create_directory_structure():
    """
    Tạo cấu trúc thư mục hoàn chỉnh
    """
    print("="*70)
    print("SETTING UP PROJECT STRUCTURE")
    print("="*70)
    
    # Định nghĩa cấu trúc
    directories = [
        # Source code
        'src',
        
        # Data directories
        'data/raw',
        'data/processed',
        'data/statistics',
        
        # Model checkpoints
        'checkpoints',
        
        # Results
        'results/translations',
        'results/scores',
        'results/visualizations',
        'results/analysis',
        
        # Logs
        'logs/tensorboard',
        'logs/wandb',
        
        # Notebooks
        'notebooks',
        
        # Scripts
        'scripts',
        
        # Tests
        'tests',
        
        # Documentation
        'docs',
        
        # Report
        'report/figures',
        'report/tables',
        'report/sections',
    ]
    
    # Tạo thư mục
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created: {directory}/")
    
    # Tạo __init__.py
    init_files = ['src/__init__.py', 'tests/__init__.py']
    for init_file in init_files:
        Path(init_file).touch()
        print(f"✓ Created: {init_file}")
    
    # Tạo .gitkeep cho empty folders
    gitkeep_dirs = [
        'data/raw',
        'checkpoints',
        'logs',
    ]
    for directory in gitkeep_dirs:
        gitkeep_file = Path(directory) / '.gitkeep'
        gitkeep_file.touch()
        print(f"✓ Created: {gitkeep_file}")
    
    print("\n" + "="*70)
    print("✓ DIRECTORY STRUCTURE CREATED SUCCESSFULLY!")
    print("="*70)

def create_gitignore():
    """
    Tạo .gitignore file
    """
    print("\nCreating .gitignore...")
    
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
*.egg-info/
dist/
build/

# Data (too large)
data/raw/
data/processed/*.pkl
data/processed/*.json

# Checkpoints (too large)
checkpoints/*.pt
!checkpoints/.gitkeep

# Logs
logs/*.txt
logs/tensorboard/
logs/wandb/

# Jupyter
.ipynb_checkpoints/
*.ipynb_checkpoints

# OS
.DS_Store
Thumbs.db
*.swp
*.swo

# IDE
.vscode/
.idea/
*.sublime-*

# Results (optional, có thể commit)
# results/translations/*.txt
# results/visualizations/*.png

# Keep structure
!data/.gitkeep
!checkpoints/.gitkeep
!logs/.gitkeep
!results/.gitkeep
"""
    
    with open('.gitignore', 'w') as f:
        f.write(gitignore_content)
    
    print("✓ Created: .gitignore")

def create_config_file():
    """
    Tạo config.py
    """
    print("\nCreating config.py...")
    
    config_content = '''"""
PROJECT CONFIGURATION
Central configuration file for all hyperparameters
"""

import torch
from pathlib import Path

class Config:
    """Global configuration"""
    
    # ========================================================================
    # PATHS
    # ========================================================================
    PROJECT_ROOT = Path(__file__).parent
    DATA_DIR = PROJECT_ROOT / 'data'
    CHECKPOINT_DIR = PROJECT_ROOT / 'checkpoints'
    RESULTS_DIR = PROJECT_ROOT / 'results'
    LOGS_DIR = PROJECT_ROOT / 'logs'
    
    # Data paths
    RAW_DATA_DIR = DATA_DIR / 'raw'
    PROCESSED_DATA_DIR = DATA_DIR / 'processed'
    
    VI_VOCAB_PATH = PROCESSED_DATA_DIR / 'vi_vocab.pkl'
    EN_VOCAB_PATH = PROCESSED_DATA_DIR / 'en_vocab.pkl'
    PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / 'processed_data.pkl'
    
    # ========================================================================
    # DATA PROCESSING
    # ========================================================================
    DATASET_NAME = 'mt_eng_vietnamese'
    DATASET_CONFIG = 'iwslt2015-vi-en'
    
    # Vocabulary
    MIN_FREQ = 2  # Minimum word frequency
    MAX_VOCAB_SIZE = None  # None = no limit
    
    # Sentence filtering
    MIN_LEN = 1
    MAX_LEN = 100
    MAX_LEN_RATIO = 3.0  # src_len / tgt_len
    
    # ========================================================================
    # MODEL ARCHITECTURE
    # ========================================================================
    MODEL_SIZE = 'base'  # 'tiny', 'small', 'base', 'large'
    
    # Model dimensions (will be overridden by MODEL_SIZE)
    D_MODEL = 512
    N_LAYERS = 6
    N_HEADS = 8
    D_FF = 2048
    DROPOUT = 0.1
    MAX_SEQ_LEN = 5000
    
    # Special tokens
    PAD_IDX = 0
    SOS_IDX = 1
    EOS_IDX = 2
    UNK_IDX = 3
    
    # ========================================================================
    # TRAINING
    # ========================================================================
    NUM_EPOCHS = 20
    BATCH_SIZE = 32
    NUM_WORKERS = 2
    
    # Optimizer
    LEARNING_RATE = 1.0  # Will be adjusted by scheduler
    BETAS = (0.9, 0.98)
    EPS = 1e-9
    WEIGHT_DECAY = 0.01
    
    # Learning rate scheduler
    WARMUP_STEPS = 4000
    LR_FACTOR = 1.0
    
    # Regularization
    LABEL_SMOOTHING = 0.1
    GRADIENT_CLIP = 1.0
    
    # Checkpointing
    SAVE_EVERY = 1  # Save every N epochs
    KEEP_LAST_N = 5  # Keep last N checkpoints
    
    # ========================================================================
    # INFERENCE
    # ========================================================================
    BEAM_SIZE = 5
    MAX_DECODE_LEN = 100
    LENGTH_PENALTY = 0.6
    
    # ========================================================================
    # IMPROVEMENTS (optional)
    # ========================================================================
    USE_MIXED_PRECISION = True
    USE_GRADIENT_ACCUMULATION = False
    ACCUMULATION_STEPS = 4
    USE_EMA = False
    
    # ========================================================================
    # DEVICE
    # ========================================================================
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # ========================================================================
    # LOGGING
    # ========================================================================
    LOG_INTERVAL = 100  # Log every N batches
    USE_TENSORBOARD = False
    USE_WANDB = False
    
    @classmethod
    def update_model_size(cls, size):
        """Update model dimensions based on size"""
        configs = {
            'tiny': {'d_model': 256, 'n_layers': 2, 'n_heads': 4, 'd_ff': 1024},
            'small': {'d_model': 256, 'n_layers': 4, 'n_heads': 8, 'd_ff': 1024},
            'base': {'d_model': 512, 'n_layers': 6, 'n_heads': 8, 'd_ff': 2048},
            'large': {'d_model': 1024, 'n_layers': 6, 'n_heads': 16, 'd_ff': 4096},
        }
        
        if size in configs:
            cls.MODEL_SIZE = size
            cls.D_MODEL = configs[size]['d_model']
            cls.N_LAYERS = configs[size]['n_layers']
            cls.N_HEADS = configs[size]['n_heads']
            cls.D_FF = configs[size]['d_ff']
    
    @classmethod
    def print_config(cls):
        """Print current configuration"""
        print("=" * 70)
        print("CONFIGURATION")
        print("=" * 70)
        print(f"Model Size: {cls.MODEL_SIZE}")
        print(f"  - d_model: {cls.D_MODEL}")
        print(f"  - n_layers: {cls.N_LAYERS}")
        print(f"  - n_heads: {cls.N_HEADS}")
        print(f"  - d_ff: {cls.D_FF}")
        print(f"\\nTraining:")
        print(f"  - epochs: {cls.NUM_EPOCHS}")
        print(f"  - batch_size: {cls.BATCH_SIZE}")
        print(f"  - warmup_steps: {cls.WARMUP_STEPS}")
        print(f"  - label_smoothing: {cls.LABEL_SMOOTHING}")
        print(f"\\nDevice: {cls.DEVICE}")
        print("=" * 70)

# Create default config instance
config = Config()
'''
    
    with open('config.py', 'w') as f:
        f.write(config_content)
    
    print("✓ Created: config.py")

def create_readme_scripts():
    """
    Tạo các shell scripts
    """
    print("\nCreating shell scripts...")
    
    # train.sh
    train_script = """#!/bin/bash
# Training script

echo "Starting training..."
python main_pipeline.py --stage 4 \\
    --model_size base \\
    --epochs 20 \\
    --batch_size 32

echo "Training completed!"
"""
    
    with open('scripts/train.sh', 'w') as f:
        f.write(train_script)
    os.chmod('scripts/train.sh', 0o755)
    print("✓ Created: scripts/train.sh")
    
    # evaluate.sh
    eval_script = """#!/bin/bash
# Evaluation script

echo "Starting evaluation..."
python main_pipeline.py --stage 5 \\
    --beam_size 5

echo "Evaluation completed!"
"""
    
    with open('scripts/evaluate.sh', 'w') as f:
        f.write(eval_script)
    os.chmod('scripts/evaluate.sh', 0o755)
    print("✓ Created: scripts/evaluate.sh")
    
    # run_all.sh
    run_all_script = """#!/bin/bash
# Run complete pipeline

echo "Running complete pipeline..."

# Data preparation
echo "Step 1: Data preparation"
python main_pipeline.py --stage 1

# Training
echo "Step 2: Training"
python main_pipeline.py --stage 4 --model_size base --epochs 20

# Evaluation
echo "Step 3: Evaluation"
python main_pipeline.py --stage 5 --beam_size 5

echo "Pipeline completed!"
"""
    
    with open('scripts/run_all.sh', 'w') as f:
        f.write(run_all_script)
    os.chmod('scripts/run_all.sh', 0o755)
    print("✓ Created: scripts/run_all.sh")

def create_readme_files():
    """
    Tạo README cho các thư mục
    """
    print("\nCreating README files...")
    
    readmes = {
        'data/README.md': """# Data Directory

## Structure
- `raw/` - Raw data from Hugging Face (not committed)
- `processed/` - Processed data, vocabularies
- `statistics/` - Data analysis and statistics

## Files
- `vi_vocab.pkl` - Vietnamese vocabulary
- `en_vocab.pkl` - English vocabulary
- `processed_data.pkl` - Tokenized and encoded data
""",
        
        'checkpoints/README.md': """# Checkpoints Directory

Contains model checkpoints saved during training.

## Files
- `best_model.pt` - Best model by validation loss
- `final_model.pt` - Final model after all epochs
- `checkpoint_epoch_N.pt` - Checkpoint at epoch N

## Note
These files are large (~250MB each) and not committed to Git.
Use Git LFS or cloud storage (Google Drive, Hugging Face Hub).
""",
        
        'results/README.md': """# Results Directory

Contains evaluation results and visualizations.

## Structure
- `translations/` - Translation outputs
- `scores/` - BLEU scores and metrics
- `visualizations/` - Plots and figures
- `analysis/` - Error analysis and statistics
""",
        
        'notebooks/README.md': """# Notebooks Directory

Jupyter notebooks for exploration and analysis.

## Notebooks
1. `01_data_exploration.ipynb` - Data analysis
2. `02_model_testing.ipynb` - Model testing
3. `03_training_analysis.ipynb` - Training analysis
4. `04_results_visualization.ipynb` - Results visualization
5. `05_interactive_demo.ipynb` - Interactive demo
""",
    }
    
    for path, content in readmes.items():
        with open(path, 'w') as f:
            f.write(content)
        print(f"✓ Created: {path}")

def create_sample_notebook():
    """
    Tạo sample notebook
    """
    print("\nCreating sample notebook...")
    
    notebook_content = '''{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Quick Test - Transformer Vi-En\\n",
    "\\n",
    "Notebook để test nhanh các components"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import sys\\n",
    "sys.path.append('..')\\n",
    "\\n",
    "import torch\\n",
    "from src.complete_transformer import create_model\\n",
    "from config import Config"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Test model creation\\n",
    "model, config = create_model(\\n",
    "    src_vocab_size=10000,\\n",
    "    tgt_vocab_size=8000,\\n",
    "    model_size='tiny'\\n",
    ")\\n",
    "\\n",
    "print(f'Model created: {model}')"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.8.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}'''
    
    with open('notebooks/00_quick_test.ipynb', 'w') as f:
        f.write(notebook_content)
    
    print("✓ Created: notebooks/00_quick_test.ipynb")

def print_next_steps():
    """
    In hướng dẫn các bước tiếp theo
    """
    print("\n" + "="*70)
    print("✅ PROJECT SETUP COMPLETE!")
    print("="*70)
    
    print("\n📋 NEXT STEPS:")
    print("\n1. Copy your code files:")
    print("   cp *.py src/")
    
    print("\n2. Install dependencies:")
    print("   pip install -r requirements.txt")
    
    print("\n3. Run data preparation:")
    print("   python main_pipeline.py --stage 1")
    
    print("\n4. Start training:")
    print("   bash scripts/train.sh")
    print("   # or")
    print("   python main_pipeline.py --stage 4 --model_size base --epochs 20")
    
    print("\n5. Evaluate:")
    print("   bash scripts/evaluate.sh")
    
    print("\n" + "="*70)
    print("📂 PROJECT STRUCTURE:")
    print("="*70)
    print("""
transformer-vi-en/
├── src/                  # Your Python code here
├── data/                 # Data will be downloaded here
├── checkpoints/          # Models saved here
├── results/              # Results saved here
├── notebooks/            # Jupyter notebooks
├── scripts/              # Shell scripts
├── config.py             # Configuration
└── main_pipeline.py      # Main script
    """)
    
    print("="*70)
    print("Good luck with your project! 🚀")
    print("="*70)

def main():
    """
    Main setup function
    """
    print("\n" + "="*70)
    print("TRANSFORMER VI-EN PROJECT SETUP")
    print("="*70)
    print("\nThis script will create the complete project structure.")
    print("Continue? (y/n): ", end='')
    
    response = input().lower()
    if response != 'y':
        print("Setup cancelled.")
        sys.exit(0)
    
    print()
    
    # Run setup steps
    create_directory_structure()
    create_gitignore()
    create_config_file()
    create_readme_scripts()
    create_readme_files()
    create_sample_notebook()
    print_next_steps()

if __name__ == "__main__":
    main()