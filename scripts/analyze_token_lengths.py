
from pathlib import Path
import pandas as pd
import sentencepiece as spm

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TOKENIZER_FILE = PROJECT_ROOT / "tokenizer" / "bidirectional_sp.model"
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"

sp = spm.SentencePieceProcessor()
sp.load(str(TOKENIZER_FILE))

MAX_LENGTH = 256


def analyze_column(df, column, split_name):
    lengths = df[column].fillna("").astype(str).apply(
        lambda text: len(sp.encode(text, out_type=int))
    )

    print(f"\n{split_name} - {column}")
    print("-" * 55)
    print(f"Sentences:       {len(lengths):,}")
    print(f"Mean tokens:     {lengths.mean():.2f}")
    print(f"Median tokens:   {lengths.median():.0f}")
    print(f"95th percentile:{lengths.quantile(0.95):.0f}")
    print(f"99th percentile:{lengths.quantile(0.99):.0f}")
    print(f"Maximum tokens:  {lengths.max()}")
    print(f"Over {MAX_LENGTH}: {(lengths > MAX_LENGTH).sum():,}")
    print(
        f"Percentage over {MAX_LENGTH}: "
        f"{(lengths > MAX_LENGTH).mean() * 100:.3f}%"
    )


def main():
    for split_name in ["train", "valid", "test"]:
        file_path = SPLIT_DIR / f"{split_name}.csv"

        df = pd.read_csv(file_path)

        print("\n" + "=" * 65)
        print(f"ANALYZING {split_name.upper()} SPLIT")
        print("=" * 65)

        analyze_column(df, "amharic", split_name)
        analyze_column(df, "oromo", split_name)


if __name__ == "__main__":
    main()
