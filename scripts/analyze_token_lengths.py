
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import sentencepiece as spm

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config


TOKENIZER_FILE = config.TOKENIZER_MODEL
SPLIT_DIR = config.SPLIT_DIR

REPORT_DIR = config.REPORT_DIR / "token_length_analysis"

MAX_LENGTH = config.MAX_SEQUENCE_LENGTH

SOURCE_LIMIT = MAX_LENGTH - 3
TARGET_LIMIT = MAX_LENGTH - 2

LANGUAGE_COLUMNS = [
    config.SOURCE_COLUMN,
    config.TARGET_COLUMN,
]

SPLITS = [
    "train",
    "valid",
    "test",
]


# ============================================================
# 2. LOAD AND VALIDATE TOKENIZER
# ============================================================

def load_tokenizer() -> spm.SentencePieceProcessor:

    if not TOKENIZER_FILE.is_file():
        raise FileNotFoundError(
            f"SentencePiece tokenizer not found: "
            f"{TOKENIZER_FILE}"
        )

    processor = spm.SentencePieceProcessor(
        model_file=str(TOKENIZER_FILE)
    )

    if processor.get_piece_size() != config.VOCAB_SIZE:
        raise ValueError(
            f"Vocabulary mismatch: "
            f"expected {config.VOCAB_SIZE}, "
            f"got {processor.get_piece_size()}"
        )

    expected_ids = {
        "pad": 0,
        "unk": 1,
        "bos": 2,
        "eos": 3,
        "am_to_om": 4,
        "om_to_am": 5,
    }

    actual_ids = {
        "pad": processor.pad_id(),
        "unk": processor.unk_id(),
        "bos": processor.bos_id(),
        "eos": processor.eos_id(),
        "am_to_om": processor.piece_to_id(
            config.DIRECTION_TOKEN_AM_TO_OM
        ),
        "om_to_am": processor.piece_to_id(
            config.DIRECTION_TOKEN_OM_TO_AM
        ),
    }

    if actual_ids != expected_ids:
        raise ValueError(
            f"Tokenizer special-token mismatch.\n"
            f"Expected: {expected_ids}\n"
            f"Actual: {actual_ids}"
        )

    print("Tokenizer loaded successfully.")
    print(f"Tokenizer: {TOKENIZER_FILE}")
    print(f"Vocabulary size: {processor.get_piece_size():,}")
    print(f"Special-token IDs: {actual_ids}")

    return processor


# ============================================================
# 3. LOAD AND VALIDATE SPLITS
# ============================================================

def load_split(split_name: str) -> pd.DataFrame:

    file_path = SPLIT_DIR / f"{split_name}.csv"

    if not file_path.is_file():
        raise FileNotFoundError(
            f"{split_name} split not found: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        encoding="utf-8",
    )

    missing_columns = [
        column
        for column in LANGUAGE_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{split_name} split is missing columns: "
            f"{missing_columns}"
        )

    if df.empty:
        raise ValueError(
            f"{split_name} split is empty."
        )

    for column in LANGUAGE_COLUMNS:

        if df[column].isna().any():
            raise ValueError(
                f"{split_name} contains missing values "
                f"in column '{column}'."
            )

    return df


# ============================================================
# 4. TEXT NORMALIZATION
# ============================================================

def normalize_text(value: str) -> str:

    return " ".join(
        str(value).split()
    )


# ============================================================
# 5. TOKEN-LENGTH CALCULATION
# ============================================================

def calculate_lengths(
    df: pd.DataFrame,
    column: str,
    processor: spm.SentencePieceProcessor,
) -> pd.Series:

    normalized_texts = df[column].apply(
        normalize_text
    )

    return normalized_texts.apply(
        lambda text: len(
            processor.encode(
                text,
                out_type=int,
            )
        )
    )


# ============================================================
# 6. ANALYZE ONE LANGUAGE COLUMN
# ============================================================

def analyze_column(
    df: pd.DataFrame,
    column: str,
    split_name: str,
    processor: spm.SentencePieceProcessor,
) -> dict:

    lengths = calculate_lengths(
        df,
        column,
        processor,
    )

    over_source = lengths > SOURCE_LIMIT
    over_target = lengths > TARGET_LIMIT

    print(f"\n{split_name.upper()} - {column.upper()}")
    print("-" * 65)

    print(f"Sentences:             {len(lengths):,}")
    print(f"Mean tokens:           {lengths.mean():.2f}")
    print(f"Median tokens:         {lengths.median():.0f}")
    print(f"95th percentile:       {lengths.quantile(0.95):.0f}")
    print(f"99th percentile:       {lengths.quantile(0.99):.0f}")
    print(f"Maximum tokens:        {lengths.max():,}")

    print(
        f"\nSource content limit ({SOURCE_LIMIT}):"
    )

    print(
        f"Over limit:            "
        f"{over_source.sum():,} "
        f"({over_source.mean() * 100:.3f}%)"
    )

    print(
        f"Target content limit ({TARGET_LIMIT}):"
    )

    print(
        f"Over limit:            "
        f"{over_target.sum():,} "
        f"({over_target.mean() * 100:.3f}%)"
    )

    return {
        "split": split_name,
        "language_column": column,
        "sentences": len(lengths),
        "mean_tokens": lengths.mean(),
        "median_tokens": lengths.median(),
        "p95_tokens": lengths.quantile(0.95),
        "p99_tokens": lengths.quantile(0.99),
        "maximum_tokens": lengths.max(),
        "source_content_limit": SOURCE_LIMIT,
        "over_source_limit": int(over_source.sum()),
        "over_source_percentage": (
            over_source.mean() * 100
        ),
        "target_content_limit": TARGET_LIMIT,
        "over_target_limit": int(over_target.sum()),
        "over_target_percentage": (
            over_target.mean() * 100
        ),
    }


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("BIDIRECTIONAL AMHARIC-AFAAN OROMO TOKEN LENGTH ANALYSIS")
    print("=" * 70)

    print(f"Maximum sequence length: {MAX_LENGTH}")
    print(f"Source content limit:    {SOURCE_LIMIT}")
    print(f"Target content limit:    {TARGET_LIMIT}")

    processor = load_tokenizer()

    all_results = []

    for split_name in SPLITS:

        print("\n" + "=" * 70)
        print(f"ANALYZING {split_name.upper()} SPLIT")
        print("=" * 70)

        df = load_split(split_name)

        print(f"Parallel pairs: {len(df):,}")

        for column in LANGUAGE_COLUMNS:

            result = analyze_column(
                df=df,
                column=column,
                split_name=split_name,
                processor=processor,
            )

            all_results.append(result)

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        REPORT_DIR / "token_length_analysis.csv"
    )

    report_df = pd.DataFrame(all_results)

    report_df.to_csv(
        report_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TOKEN LENGTH ANALYSIS SUMMARY")
    print("=" * 70)

    print(
        report_df[
            [
                "split",
                "language_column",
                "sentences",
                "mean_tokens",
                "p99_tokens",
                "maximum_tokens",
                "over_source_limit",
                "over_target_limit",
            ]
        ].to_string(index=False)
    )

    total_over_source = report_df[
        "over_source_limit"
    ].sum()

    total_over_target = report_df[
        "over_target_limit"
    ].sum()

    print("\nOverall truncation assessment")
    print("-" * 70)

    print(
        f"Language-split entries over source limit: "
        f"{total_over_source:,}"
    )

    print(
        f"Language-split entries over target limit: "
        f"{total_over_target:,}"
    )

    if total_over_source == 0 and total_over_target == 0:

        print(
            "\nRESULT: No analyzed language entries exceed "
            "the configured source or target content limits."
        )

    else:

        print(
            "\nRESULT: Some entries exceed the configured "
            "content limits and should be reviewed."
        )

    print(f"\nReport saved: {report_path}")

    print("\nToken length analysis completed.")


if __name__ == "__main__":
    main()
