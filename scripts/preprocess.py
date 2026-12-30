
from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_CSV = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "amharic_afaan_oromo_combined_238442.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
REMOVED_DIR = PROJECT_ROOT / "data" / "removed"
REPORT_DIR = PROJECT_ROOT / "data" / "reports" / "preprocessing"

CLEANED_CSV = PROCESSED_DIR / "am_or_cleaned.csv"
DOMAIN_TEMPLATE_CSV = PROCESSED_DIR / "domain_annotation_template.csv"

TRAIN_CSV = SPLITS_DIR / "train.csv"
VALID_CSV = SPLITS_DIR / "valid.csv"
TEST_CSV = SPLITS_DIR / "test.csv"

REMOVED_MISSING_CSV = REMOVED_DIR / "removed_missing.csv"
REMOVED_DUPLICATES_CSV = (
    REMOVED_DIR / "removed_exact_duplicate_pairs.csv"
)
REVIEW_CSV = REPORT_DIR / "quality_review.csv"

REPORT_JSON = REPORT_DIR / "preprocess_report.json"


# ============================================================
# 2. DATA CONFIGURATION
# ============================================================

SOURCE_COLUMN = "amharic"
TARGET_COLUMN = "oromo"
DOMAIN_COLUMN = "domain"

# The supplied raw file contains only the two translation columns.
# Domain is optional at input and is set to Unclassified when absent.
REQUIRED_COLUMNS = [
    SOURCE_COLUMN,
    TARGET_COLUMN,
]

DOMAIN_LABELS = [
    "General",
    "Agriculture",
    "Health",
    "Education",
    "Religion",
    "Business & Economy",
    "Government & Public Services",
    "Culture & Environment",
]
UNCLASSIFIED_DOMAIN = "Unclassified"

RANDOM_STATE = 42

TRAIN_RATIO = 0.80
VALID_RATIO = 0.10
TEST_RATIO = 0.10


# ============================================================
# 3. PREPROCESSING STATISTICS
# ============================================================

@dataclass
class PreprocessStats:
    raw_rows: int = 0
    removed_missing: int = 0
    removed_duplicate_pairs: int = 0
    cleaned_rows: int = 0
    review_rows: int = 0
    connected_components: int = 0
    largest_component: int = 0
    train_rows: int = 0
    valid_rows: int = 0
    test_rows: int = 0


# ============================================================
# 4. DIRECTORY AND OUTPUT HANDLING
# ============================================================

def ensure_directories() -> None:
    for directory in [
        PROCESSED_DIR,
        SPLITS_DIR,
        REMOVED_DIR,
        REPORT_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def expected_outputs() -> list[Path]:
    return [
        CLEANED_CSV,
        DOMAIN_TEMPLATE_CSV,
        TRAIN_CSV,
        VALID_CSV,
        TEST_CSV,
        REMOVED_MISSING_CSV,
        REMOVED_DUPLICATES_CSV,
        REVIEW_CSV,
        REPORT_JSON,
    ]


def check_existing_outputs(overwrite: bool) -> None:
    existing = [
        path for path in expected_outputs()
        if path.exists()
    ]

    if existing and not overwrite:
        print("\nExisting output files were found:")
        for path in existing:
            print(f"  - {path}")

        raise FileExistsError(
            "\nNothing was overwritten. "
            "If you intentionally want to replace these "
            "preprocessing outputs, rerun with --overwrite."
        )


# ============================================================
# 5. LOAD AND VALIDATE DATA
# ============================================================

def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Input dataset not found:\n{path}"
        )

    print(f"\nLoading dataset:\n{path}")

    df = pd.read_csv(path, encoding="utf-8")
    df.columns = [str(column).strip().lower()
                  for column in df.columns]

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    # This dataset currently has no domain column. Do not guess domains
    # from isolated keywords; retain an explicit reviewable placeholder.
    if DOMAIN_COLUMN not in df.columns:
        df[DOMAIN_COLUMN] = UNCLASSIFIED_DOMAIN
        print(
            f"Domain column not found. Added '{UNCLASSIFIED_DOMAIN}' "
            "for all rows; assign reviewed domain labels later."
        )
    else:
        df[DOMAIN_COLUMN] = (
            df[DOMAIN_COLUMN]
            .fillna(UNCLASSIFIED_DOMAIN)
            .astype(str)
            .str.strip()
            .replace("", UNCLASSIFIED_DOMAIN)
        )

    return df


# ============================================================
# 6. CONSERVATIVE TEXT NORMALIZATION
# ============================================================

def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""

    text = unicodedata.normalize("NFKC", str(value))

    # Normalize common whitespace characters.
    text = (
        text.replace("\u200b", "")
        .replace("\u00a0", " ")
        .replace("\t", " ")
        .replace("\r", " ")
        .replace("\n", " ")
    )

    # Collapse repeated whitespace.
    text = " ".join(text.split())

    # Preserve case, spelling and language-specific punctuation.
    return text.strip()


def normalize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()

    cleaned[SOURCE_COLUMN] = (
        cleaned[SOURCE_COLUMN].map(normalize_text)
    )

    cleaned[TARGET_COLUMN] = (
        cleaned[TARGET_COLUMN].map(normalize_text)
    )

    if DOMAIN_COLUMN in cleaned.columns:
        cleaned[DOMAIN_COLUMN] = (
            cleaned[DOMAIN_COLUMN]
            .map(normalize_text)
        )

    return cleaned


# ============================================================
# 7. MISSING VALUES AND DUPLICATE PAIRS
# ============================================================

def remove_missing_rows(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    missing_mask = (
        df[SOURCE_COLUMN].eq("")
        | df[TARGET_COLUMN].eq("")
    )

    removed = df.loc[missing_mask].copy()
    retained = df.loc[~missing_mask].copy()

    return retained.reset_index(drop=True), removed


def remove_duplicate_pairs(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    duplicate_mask = df.duplicated(
        subset=[SOURCE_COLUMN, TARGET_COLUMN],
        keep="first",
    )

    removed = df.loc[duplicate_mask].copy()
    retained = df.loc[~duplicate_mask].copy()

    return retained.reset_index(drop=True), removed


# ============================================================
# 8. QUALITY REVIEW FLAGS
#    These flags do NOT automatically delete a translation.
# ============================================================

def inspect_pair(source: str, target: str) -> list[str]:
    flags = []

    combined = source + " " + target

    if any(ord(char) < 32 and char not in "\t\n\r"
           for char in combined):
        flags.append("control_character")

    if "\uFFFD" in combined:
        flags.append("replacement_character")

    if "<" in combined and ">" in combined:
        flags.append("possible_html")

    if "http://" in combined or "https://" in combined:
        flags.append("possible_url")

    if "@" in combined:
        flags.append("possible_email")

    # Amharic should normally contain Ethiopic characters.
    if not any("\u1200" <= char <= "\u137F"
               for char in source):
        flags.append("check_amharic_script")

    # Afaan Oromo normally uses Latin script.
    if not any("A" <= char <= "Z" or "a" <= char <= "z"
               for char in target):
        flags.append("check_oromo_script")

    return flags


def create_quality_review(
    df: pd.DataFrame,
) -> pd.DataFrame:

    review_rows = []

    for index, row in df.iterrows():
        source = str(row[SOURCE_COLUMN])
        target = str(row[TARGET_COLUMN])

        flags = inspect_pair(source, target)

        if flags:
            review_rows.append({
                "row_index": int(index),
                "amharic": source,
                "oromo": target,
                "domain": row[DOMAIN_COLUMN],
                "review_flags": ";".join(flags),
            })

    return pd.DataFrame(
        review_rows,
        columns=[
            "row_index",
            "amharic",
            "oromo",
            "domain",
            "review_flags",
        ],
    )


# ============================================================
# 9. LEAKAGE-AWARE GROUPING
#
# Pairs sharing an Amharic sentence or sharing an Oromo
# sentence are placed in the same connected component.
#
# This prevents those exact sentences from crossing splits.
# ============================================================

class UnionFind:

    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        if self.parent[item] != item:
            self.parent[item] = self.find(
                self.parent[item]
            )

        return self.parent[item]

    def union(self, first: int, second: int) -> None:
        root_a = self.find(first)
        root_b = self.find(second)

        if root_a == root_b:
            return

        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a

        self.parent[root_b] = root_a

        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1


def build_leakage_groups(
    df: pd.DataFrame,
) -> tuple[list[int], Counter]:

    union_find = UnionFind(len(df))

    seen_sentences: dict[tuple[str, str], int] = {}

    for index, row in enumerate(
        df[[SOURCE_COLUMN, TARGET_COLUMN]].itertuples(
            index=False,
            name=None,
        )
    ):
        source, target = row

        # Language-specific keys prevent accidental matching
        # of identical strings across different languages.
        sentence_keys = [
            ("amharic", source),
            ("oromo", target),
        ]

        for key in sentence_keys:
            if key in seen_sentences:
                union_find.union(
                    index,
                    seen_sentences[key],
                )
            else:
                seen_sentences[key] = index

    roots = [
        union_find.find(index)
        for index in range(len(df))
    ]

    group_sizes = Counter(roots)

    return roots, group_sizes


# ============================================================
# 10. SPLIT ORIGINAL PAIRS BEFORE DIRECTIONAL CONVERSION
# ============================================================

def split_dataset(
    df: pd.DataFrame,
    groups: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    if len(df) < 10:
        raise ValueError(
            "Not enough translation pairs for splitting."
        )

    if len(set(groups)) < 3:
        raise ValueError(
            "Too few independent leakage groups to create "
            "three reliable splits. Inspect repeated sentences."
        )

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=VALID_RATIO + TEST_RATIO,
        random_state=RANDOM_STATE,
    )

    train_indices, temporary_indices = next(
        first_split.split(df, groups=groups)
    )

    temporary_df = df.iloc[temporary_indices].copy()
    temporary_groups = [
        groups[index] for index in temporary_indices
    ]

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_RATIO / (
            VALID_RATIO + TEST_RATIO
        ),
        random_state=RANDOM_STATE,
    )

    valid_relative, test_relative = next(
        second_split.split(
            temporary_df,
            groups=temporary_groups,
        )
    )

    train_df = df.iloc[train_indices].copy()
    valid_df = temporary_df.iloc[valid_relative].copy()
    test_df = temporary_df.iloc[test_relative].copy()

    return (
        train_df.reset_index(drop=True),
        valid_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


# ============================================================
# 11. SPLIT OVERLAP VERIFICATION
# ============================================================

def sentence_sets(
    df: pd.DataFrame,
) -> tuple[set[str], set[str]]:

    return (
        set(df[SOURCE_COLUMN]),
        set(df[TARGET_COLUMN]),
    )


def check_split_overlap(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict:

    train_am, train_om = sentence_sets(train_df)
    valid_am, valid_om = sentence_sets(valid_df)
    test_am, test_om = sentence_sets(test_df)

    return {
        "train_valid_amharic_overlap": len(
            train_am & valid_am
        ),
        "train_test_amharic_overlap": len(
            train_am & test_am
        ),
        "valid_test_amharic_overlap": len(
            valid_am & test_am
        ),
        "train_valid_oromo_overlap": len(
            train_om & valid_om
        ),
        "train_test_oromo_overlap": len(
            train_om & test_om
        ),
        "valid_test_oromo_overlap": len(
            valid_om & test_om
        ),
    }


# ============================================================
# 12. DATASET STATISTICS
# ============================================================

def dataset_summary(df: pd.DataFrame) -> dict:

    summary = {
        "rows": int(len(df)),
        "unique_amharic": int(
            df[SOURCE_COLUMN].nunique()
        ),
        "unique_oromo": int(
            df[TARGET_COLUMN].nunique()
        ),
        "average_amharic_characters": round(
            float(df[SOURCE_COLUMN].str.len().mean()), 2
        ),
        "average_oromo_characters": round(
            float(df[TARGET_COLUMN].str.len().mean()), 2
        ),
        "average_amharic_words": round(
            float(df[SOURCE_COLUMN].str.split().str.len().mean()), 2
        ),
        "average_oromo_words": round(
            float(df[TARGET_COLUMN].str.split().str.len().mean()), 2
        ),
    }

    if DOMAIN_COLUMN in df.columns:
        summary["domain_distribution"] = {
            str(key): int(value)
            for key, value in
            df[DOMAIN_COLUMN].value_counts(
                dropna=False
            ).items()
        }

    return summary


def split_domain_distribution(
    df: pd.DataFrame,
) -> dict:

    if DOMAIN_COLUMN not in df.columns:
        return {}

    return {
        str(key): int(value)
        for key, value in
        df[DOMAIN_COLUMN].value_counts(
            dropna=False
        ).items()
    }


# ============================================================
# 13. SAVE OUTPUTS
# ============================================================

def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        path,
        index=False,
        encoding="utf-8",
    )


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )


# ============================================================
# 14. MAIN PIPELINE
# ============================================================

def run_pipeline(
    input_path: Path,
    overwrite: bool = False,
) -> None:

    print("\n" + "=" * 65)
    print("AMHARIC ↔ AFAAN OROMO PREPROCESSING")
    print("=" * 65)

    ensure_directories()
    check_existing_outputs(overwrite)

    stats = PreprocessStats()

    # Load
    raw_df = load_dataset(input_path)
    stats.raw_rows = len(raw_df)

    print(f"\nOriginal pairs: {len(raw_df):,}")

    # Normalize
    cleaned_df = normalize_dataset(raw_df)

    # Remove missing translation pairs
    cleaned_df, missing_df = remove_missing_rows(
        cleaned_df
    )

    stats.removed_missing = len(missing_df)

    # Remove exact duplicate pairs
    cleaned_df, duplicate_df = remove_duplicate_pairs(
        cleaned_df
    )

    stats.removed_duplicate_pairs = len(duplicate_df)
    stats.cleaned_rows = len(cleaned_df)

    if cleaned_df.empty:
        raise ValueError(
            "No translation pairs remain after cleaning."
        )

    # Review suspicious data without automatically deleting it
    review_df = create_quality_review(cleaned_df)
    stats.review_rows = len(review_df)

    # Build groups for leakage-aware splitting
    print("\nChecking repeated sentences and leakage groups...")

    groups, group_sizes = build_leakage_groups(cleaned_df)

    stats.connected_components = len(group_sizes)
    stats.largest_component = max(group_sizes.values())

    # Split original pairs
    print("Creating leakage-aware 80/10/10 splits...")

    train_df, valid_df, test_df = split_dataset(
        cleaned_df,
        groups,
    )

    stats.train_rows = len(train_df)
    stats.valid_rows = len(valid_df)
    stats.test_rows = len(test_df)

    # Verify overlap
    overlap = check_split_overlap(
        train_df,
        valid_df,
        test_df,
    )

    # Save datasets. Keep a separate annotation template so manual
    # domain review never requires editing the raw source file.
    save_csv(cleaned_df, CLEANED_CSV)

    domain_template = cleaned_df[
        [SOURCE_COLUMN, TARGET_COLUMN]
    ].copy()
    domain_template.insert(
        0,
        "row_id",
        range(len(domain_template)),
    )
    domain_template[DOMAIN_COLUMN] = ""
    save_csv(domain_template, DOMAIN_TEMPLATE_CSV)

    save_csv(train_df, TRAIN_CSV)
    save_csv(valid_df, VALID_CSV)
    save_csv(test_df, TEST_CSV)

    save_csv(missing_df, REMOVED_MISSING_CSV)
    save_csv(duplicate_df, REMOVED_DUPLICATES_CSV)
    save_csv(review_df, REVIEW_CSV)

    # Prepare report
    report = {
        "project": "Amharic-Afaan Oromo Bidirectional NMT",
        "input_file": str(input_path),
        "configuration": {
            "random_state": RANDOM_STATE,
            "train_ratio_target": TRAIN_RATIO,
            "validation_ratio_target": VALID_RATIO,
            "test_ratio_target": TEST_RATIO,
            "normalization": "NFKC and whitespace only",
            "remove_exact_duplicate_pairs": True,
            "remove_repeated_individual_sentences": False,
            "quality_flags_are_automatic_removal": False,
            "split_method": "GroupShuffleSplit",
            "domain_labels": DOMAIN_LABELS,
            "unclassified_domain_policy": (
                "No automatic semantic domain assignment; "
                "unlabeled pairs remain Unclassified."
            ),
        },
        "statistics": asdict(stats),
        "dataset_summary": dataset_summary(cleaned_df),
        "split_sizes": {
            "train": len(train_df),
            "validation": len(valid_df),
            "test": len(test_df),
        },
        "split_domain_distribution": {
            "train": split_domain_distribution(train_df),
            "validation": split_domain_distribution(valid_df),
            "test": split_domain_distribution(test_df),
        },
        "leakage_check": overlap,
        "largest_component_warning": (
            stats.largest_component > 0.20 * len(cleaned_df)
        ),
        "output_files": {
            "cleaned": str(CLEANED_CSV),
            "domain_annotation_template": str(DOMAIN_TEMPLATE_CSV),
            "train": str(TRAIN_CSV),
            "validation": str(VALID_CSV),
            "test": str(TEST_CSV),
            "removed_missing": str(REMOVED_MISSING_CSV),
            "removed_duplicates": str(REMOVED_DUPLICATES_CSV),
            "quality_review": str(REVIEW_CSV),
        },
    }

    save_json(report, REPORT_JSON)

    # Print results
    print("\n" + "=" * 65)
    print("PREPROCESSING RESULTS")
    print("=" * 65)

    print(f"Original pairs            : {stats.raw_rows:,}")
    print(f"Removed missing pairs     : {stats.removed_missing:,}")
    print(f"Removed duplicate pairs   : {stats.removed_duplicate_pairs:,}")
    print(f"Cleaned pairs             : {stats.cleaned_rows:,}")
    print(f"Domain annotation template: {DOMAIN_TEMPLATE_CSV}")
    print(f"Pairs flagged for review  : {stats.review_rows:,}")

    print("\nLEAKAGE GROUPS")
    print("-" * 65)
    print(f"Connected components      : {stats.connected_components:,}")
    print(f"Largest component         : {stats.largest_component:,}")

    print("\nDATASET SPLITS")
    print("-" * 65)
    print(f"Training                  : {stats.train_rows:,}")
    print(f"Validation                : {stats.valid_rows:,}")
    print(f"Test                      : {stats.test_rows:,}")

    print("\nSPLIT OVERLAP CHECK")
    print("-" * 65)

    for key, value in overlap.items():
        print(f"{key:38}: {value:,}")

    if any(overlap.values()):
        print("\nWARNING: Sentence overlap was detected.")
    else:
        print("\nSUCCESS: No exact sentence overlap between splits.")

    if stats.largest_component > 0.20 * len(cleaned_df):
        print(
            "\nWARNING: A large connected component was found. "
            "Review the report before accepting these splits."
        )

    unclassified_count = int(
        cleaned_df[DOMAIN_COLUMN].eq(UNCLASSIFIED_DOMAIN).sum()
    )
    if unclassified_count:
        print(
            f"\nDOMAIN NOTICE: {unclassified_count:,} pairs are "
            f"'{UNCLASSIFIED_DOMAIN}'. The current raw file has no "
            "verified domain labels. Do not report eight-domain "
            "statistics until these rows are reviewed and labeled."
        )

    print("\nOUTPUT FILES")
    print("-" * 65)
    for path in expected_outputs():
        print(path)

    print("\n" + "=" * 65)
    print("PREPROCESSING COMPLETED")
    print("=" * 65)


# ============================================================
# 15. COMMAND-LINE ARGUMENTS
# ============================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Preprocess Amharic ↔ Afaan Oromo "
            "bidirectional translation data."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_CSV,
        help="Input classified parallel dataset.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of this script's existing outputs.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    run_pipeline(
        input_path=args.input,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
