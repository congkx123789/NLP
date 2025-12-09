"""
Utility script to pull the MTet dataset mirror from Hugging Face and save a
cleaned CSV for local training workflows.
"""

from __future__ import annotations

import argparse
import os
import pandas as pd
from datasets import load_dataset


def download_mtet_mirror(output_path: str, split: str = "train") -> None:
    """
    Download the MTet mirror (hiimbach/mtet) and save it to ``output_path``.
    """
    print(f"🚀 Downloading MTet ({split}) from hiimbach/mtet...")
    dataset = load_dataset("hiimbach/mtet", split=split)
    print(f"✅ Success! Loaded {len(dataset)} rows.")
    print("   Sample:", dataset[0])

    print("💾 Saving standard CSV...")
    df = pd.DataFrame(dataset)
    if {"vi", "en"}.issubset(df.columns):
        df = df.rename(columns={"vi": "src", "en": "tgt"})

    df.to_csv(output_path, index=False)
    print(f"🎉 Saved '{output_path}' - You are ready to train.")
    print(f"   File saved at: {os.path.abspath(output_path)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download MTet mirror and export cleaned CSV."
    )
    parser.add_argument(
        "--output",
        default="mtet_cleaned.csv",
        help="Destination CSV path (default: %(default)s)",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to export (default: %(default)s)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        download_mtet_mirror(args.output, args.split)
    except Exception as exc:  # noqa: BLE001
        print(f"❌ Error during download or processing: {exc}")


if __name__ == "__main__":
    main()

