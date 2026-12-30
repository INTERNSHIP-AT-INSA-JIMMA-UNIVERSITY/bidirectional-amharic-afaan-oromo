
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


# =========================================================
# 1. PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CLEANED_FILE = PROCESSED_DIR / "am_or_cleaned.csv"

DEFAULT_ANNOTATIONS = (
    PROCESSED_DIR / "domain_annotation_template.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR / "am_or_domain_labeled.csv"
)


# =========================================================
# 2. VALID DOMAIN LABELS
# =========================================================

VALID_DOMAINS = {
    "General",
    "Agriculture",
    "Health",
    "Education",
    "Religion",
    "Business & Economy",
    "Government & Public Services",
    "Culture & Environment",
}


# =========================================================
# 3. VALIDATE ROW IDS
# =========================================================

def validate_row_ids(
    annotations: pd.DataFrame,
    expected_count: int,
) -> pd.DataFrame:

    row_ids = pd.to_numeric(
        annotations["row_id"],
        errors="coerce",
    )

    if row_ids.isna().any():
        raise ValueError(
            "Annotation file contains missing or invalid row IDs."
        )

    if (row_ids < 0).any():
        raise ValueError(
            "Annotation file contains negative row IDs."
        )

    if not (row_ids == row_ids.astype(int)).all():
        raise ValueError(
            "Annotation row IDs must be integers."
        )

    annotations = annotations.copy()

    annotations["row_id"] = row_ids.astype(int)

    if annotations["row_id"].duplicated().any():
        raise ValueError(
            "Duplicate row_id values found in annotation file."
        )

    annotations = (
        annotations
        .sort_values("row_id")
        .reset_index(drop=True)
    )

    expected_ids = list(range(expected_count))

    if annotations["row_id"].tolist() != expected_ids:
        raise ValueError(
            "row_id values must cover every cleaned row "
            "from 0 to N-1 without gaps."
        )

    return annotations


# =========================================================
# 4. VERIFY SENTENCE ALIGNMENT
# =========================================================

def verify_alignment(
    cleaned: pd.DataFrame,
    annotations: pd.DataFrame,
) -> None:

    for column in ("amharic", "oromo"):

        cleaned_values = (
            cleaned[column]
            .fillna("")
            .astype(str)
            .tolist()
        )

        annotation_values = (
            annotations[column]
            .fillna("")
            .astype(str)
            .tolist()
        )

        if cleaned_values != annotation_values:
            raise ValueError(
                f"Annotation {column} values do not match "
                "the cleaned dataset order/content."
            )


# =========================================================
# 5. VALIDATE DOMAIN LABELS
# =========================================================

def validate_domain_labels(
    annotations: pd.DataFrame,
) -> pd.Series:

    labels = (
        annotations["domain"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    labels = labels.replace(
        {
            "": "",
            "Unclassified": "",
            "unclassified": "",
        }
    )

    missing = labels.eq("")

    if missing.any():
        raise ValueError(
            f"{int(missing.sum()):,} rows have no valid domain label. "
            "Every pair must be reviewed before applying labels."
        )

    invalid = sorted(
        set(labels) - VALID_DOMAINS
    )

    if invalid:
        raise ValueError(
            f"Invalid domain labels: {invalid}"
        )

    return labels


# =========================================================
# 6. MAIN
# =========================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Apply human-reviewed domain labels to "
            "the cleaned Amharic-Afaan Oromo corpus."
        )
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_ANNOTATIONS,
        help="Completed domain annotation template CSV.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_FILE,
        help="Output CSV containing reviewed domain labels.",
    )

    args = parser.parse_args()

    # -----------------------------------------------------
    # Check input files
    # -----------------------------------------------------

    if not CLEANED_FILE.is_file():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {CLEANED_FILE}"
        )

    if not args.annotations.is_file():
        raise FileNotFoundError(
            f"Annotation file not found: {args.annotations}"
        )

    # -----------------------------------------------------
    # Load datasets
    # -----------------------------------------------------

    cleaned = pd.read_csv(
        CLEANED_FILE,
        encoding="utf-8",
    )

    annotations = pd.read_csv(
        args.annotations,
        encoding="utf-8",
    )

    required_cleaned = {
        "amharic",
        "oromo",
    }

    required_annotations = {
        "row_id",
        "amharic",
        "oromo",
        "domain",
    }

    if not required_cleaned.issubset(cleaned.columns):
        raise ValueError(
            f"Cleaned dataset must contain: "
            f"{sorted(required_cleaned)}"
        )

    if not required_annotations.issubset(annotations.columns):
        raise ValueError(
            "Annotation file must contain: "
            "row_id, amharic, oromo, domain."
        )

    if cleaned.empty:
        raise ValueError(
            "Cleaned dataset contains no rows."
        )

    if cleaned[list(required_cleaned)].isna().any().any():
        raise ValueError(
            "Cleaned dataset contains missing language values."
        )

    # -----------------------------------------------------
    # Verify row count
    # -----------------------------------------------------

    if len(annotations) != len(cleaned):
        raise ValueError(
            f"Annotation row count ({len(annotations):,}) "
            f"does not match cleaned dataset "
            f"({len(cleaned):,})."
        )

    # -----------------------------------------------------
    # Validate IDs and alignment
    # -----------------------------------------------------

    annotations = validate_row_ids(
        annotations,
        expected_count=len(cleaned),
    )

    verify_alignment(
        cleaned,
        annotations,
    )

    # -----------------------------------------------------
    # Validate completed labels
    # -----------------------------------------------------

    labels = validate_domain_labels(
        annotations,
    )

    # -----------------------------------------------------
    # Create labeled dataset
    # -----------------------------------------------------

    result = cleaned.copy()

    result["domain"] = labels.tolist()

    # -----------------------------------------------------
    # Verify final output
    # -----------------------------------------------------

    if len(result) != len(cleaned):
        raise RuntimeError(
            "Final dataset row count changed unexpectedly."
        )

    if result["domain"].isna().any():
        raise RuntimeError(
            "Final dataset contains missing domain labels."
        )

    if not set(result["domain"]).issubset(VALID_DOMAINS):
        raise RuntimeError(
            "Final dataset contains invalid domain labels."
        )

    # -----------------------------------------------------
    # Save output
    # -----------------------------------------------------

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        args.output,
        index=False,
        encoding="utf-8",
    )

    # -----------------------------------------------------
    # Report
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("DOMAIN LABELS APPLIED SUCCESSFULLY")
    print("=" * 65)

    print(f"Original cleaned pairs: {len(cleaned):,}")
    print(f"Final labeled pairs:    {len(result):,}")
    print(f"Domain labels:          {result['domain'].nunique()}")
    print(f"Output file:            {args.output}")

    print("\nDomain distribution:")
    print(
        result["domain"]
        .value_counts()
        .to_string()
    )

    print("\nDomain percentages:")
    print(
        (
            result["domain"]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
            .astype(str)
            + "%"
        ).to_string()
    )

    print("\n" + "=" * 65)

    print(
        "The existing train/validation/test splits were not modified."
    )


if __name__ == "__main__":
    main()
