
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


# =========================================================
# 1. PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLEANED_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "am_or_cleaned.csv"
)

ANNOTATION_TEMPLATE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "domain_annotation_template.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "annotation"
)


# =========================================================
# 2. DOMAIN CATEGORIES
# =========================================================

DOMAINS = [
    "General",
    "Agriculture",
    "Health",
    "Education",
    "Religion",
    "Business & Economy",
    "Government & Public Services",
    "Culture & Environment",
]


# =========================================================
# 3. VALIDATION HELPERS
# =========================================================

def normalize_domain(value) -> str:

    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value.lower() in {"", "unclassified", "nan"}:
        return ""

    return value


def validate_row_ids(df: pd.DataFrame, source: str) -> None:

    if "row_id" not in df.columns:
        raise ValueError(
            f"{source} is missing the row_id column."
        )

    row_ids = pd.to_numeric(
        df["row_id"],
        errors="coerce",
    )

    if row_ids.isna().any():
        raise ValueError(
            f"{source} contains missing or invalid row IDs."
        )

    if (row_ids < 0).any():
        raise ValueError(
            f"{source} contains negative row IDs."
        )

    if not (row_ids == row_ids.astype(int)).all():
        raise ValueError(
            f"{source} contains non-integer row IDs."
        )

    if row_ids.duplicated().any():
        raise ValueError(
            f"{source} contains duplicate row IDs."
        )

    df["row_id"] = row_ids.astype(int)


def validate_domain_labels(df: pd.DataFrame) -> None:

    df["domain"] = df["domain"].apply(normalize_domain)

    invalid = sorted(
        set(df["domain"]) - set(DOMAINS) - {""}
    )

    if invalid:
        raise ValueError(
            f"Invalid domain labels found: {invalid}"
        )


# =========================================================
# 4. LOAD CLEANED DATASET AND ANNOTATION TEMPLATE
# =========================================================

def load_dataset() -> pd.DataFrame:

    if not CLEANED_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {CLEANED_FILE}"
        )

    cleaned = pd.read_csv(
        CLEANED_FILE,
        encoding="utf-8",
    )

    required = {"amharic", "oromo"}

    if not required.issubset(cleaned.columns):
        raise ValueError(
            "Cleaned dataset must contain amharic and oromo columns."
        )

    if cleaned[list(required)].isna().any().any():
        raise ValueError(
            "Cleaned dataset contains missing language values."
        )

    # Use the existing template when available.
    if ANNOTATION_TEMPLATE.exists():

        template = pd.read_csv(
            ANNOTATION_TEMPLATE,
            encoding="utf-8",
        )

        required_template = {
            "row_id",
            "amharic",
            "oromo",
            "domain",
        }

        if not required_template.issubset(template.columns):
            raise ValueError(
                "Annotation template is missing required columns."
            )

        if len(template) != len(cleaned):
            raise ValueError(
                "Template and cleaned dataset have different row counts."
            )

        template = template.copy()

        validate_row_ids(
            template,
            "Annotation template",
        )

        expected_ids = list(range(len(cleaned)))

        if template["row_id"].tolist() != expected_ids:
            raise ValueError(
                "Template row IDs do not match the expected "
                "dataset order (0 through N-1)."
            )

        # Verify exact sentence-pair alignment.
        same_amharic = (
            template["amharic"].fillna("").astype(str).tolist()
            == cleaned["amharic"].fillna("").astype(str).tolist()
        )

        same_oromo = (
            template["oromo"].fillna("").astype(str).tolist()
            == cleaned["oromo"].fillna("").astype(str).tolist()
        )

        if not same_amharic or not same_oromo:
            raise ValueError(
                "Template rows do not match the cleaned dataset. "
                "No annotation batch was created."
            )

        df = template[
            ["row_id", "amharic", "oromo", "domain"]
        ].copy()

    else:

        df = pd.DataFrame({
            "row_id": range(len(cleaned)),
            "amharic": cleaned["amharic"],
            "oromo": cleaned["oromo"],
            "domain": "",
        })

    validate_domain_labels(df)

    return df


# =========================================================
# 5. RESTORE EXISTING BATCH ANNOTATIONS
# =========================================================

def restore_previous_annotations(
    batch: pd.DataFrame,
    output_file: Path,
) -> pd.DataFrame:

    if not output_file.exists():
        return batch

    previous = pd.read_csv(
        output_file,
        encoding="utf-8",
    )

    required = {"row_id", "domain"}

    if not required.issubset(previous.columns):
        raise ValueError(
            f"Existing batch is missing required columns: "
            f"{sorted(required)}"
        )

    previous = previous.copy()

    validate_row_ids(
        previous,
        "Existing annotation batch",
    )

    previous["domain"] = previous["domain"].apply(
        normalize_domain
    )

    validate_domain_labels(previous)

    # Existing batch must refer to exactly the same row IDs.
    if set(previous["row_id"]) != set(batch["row_id"]):
        raise ValueError(
            "Existing batch row IDs do not match the requested batch."
        )

    # Restore labels and notes by row ID.
    restore_columns = ["row_id", "domain"]

    if "reviewer_notes" in previous.columns:
        restore_columns.append("reviewer_notes")

    if "review_status" in previous.columns:
        restore_columns.append("review_status")

    restored = previous[restore_columns].copy()

    batch = batch.drop(columns=["domain"])

    batch = batch.merge(
        restored,
        on="row_id",
        how="left",
        validate="one_to_one",
    )

    if "reviewer_notes" not in batch.columns:
        batch["reviewer_notes"] = ""

    batch["reviewer_notes"] = (
        batch["reviewer_notes"]
        .fillna("")
        .astype(str)
    )

    # Derive status from the actual annotation label.
    batch["review_status"] = batch["domain"].apply(
        lambda value: (
            "reviewed" if value in DOMAINS else "pending"
        )
    )

    return batch


# =========================================================
# 6. CREATE ANNOTATION BATCH
# =========================================================

def create_batch(
    batch_number: int,
    batch_size: int,
) -> None:

    if batch_number < 1:
        raise ValueError(
            "Batch number must be at least 1."
        )

    if batch_size < 1:
        raise ValueError(
            "Batch size must be positive."
        )

    df = load_dataset()

    start = (batch_number - 1) * batch_size
    end = min(start + batch_size, len(df))

    if start >= len(df):
        raise ValueError(
            f"Batch {batch_number} is outside the dataset. "
            f"Total rows: {len(df)}"
        )

    batch = df.iloc[start:end].copy()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        OUTPUT_DIR
        / f"domain_annotation_batch_{batch_number:03d}.csv"
    )

    batch = restore_previous_annotations(
        batch,
        output_file,
    )

    batch["review_status"] = batch["domain"].apply(
        lambda value: (
            "reviewed" if value in DOMAINS else "pending"
        )
    )

    columns = [
        "row_id",
        "amharic",
        "oromo",
        "domain",
        "review_status",
        "reviewer_notes",
    ]

    batch = batch[columns]

    batch.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig",
    )

    labelled_count = batch["domain"].isin(DOMAINS).sum()
    pending_count = (batch["review_status"] == "pending").sum()

    print("\n==========================================")
    print("DOMAIN ANNOTATION BATCH CREATED")
    print("==========================================")

    print(f"Dataset rows:       {len(df):,}")
    print(f"Batch number:       {batch_number}")
    print(f"Batch size:         {len(batch):,}")
    print(f"First row ID:       {batch['row_id'].iloc[0]}")
    print(f"Last row ID:        {batch['row_id'].iloc[-1]}")
    print(f"Already labelled:   {labelled_count:,}")
    print(f"Pending:            {pending_count:,}")
    print(f"Output file:        {output_file}")

    print("==========================================")

    print("\nAvailable domain labels:")

    for domain in DOMAINS:
        print(f" - {domain}")

    print(
        "\nReview the sentence pair before assigning its domain. "
        "Use the domain column for the verified label and "
        "reviewer_notes for comments."
    )


# =========================================================
# 7. MAIN
# =========================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Create human-review batches for "
            "Amharic-Afaan Oromo domain annotation."
        )
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=1,
        help="Batch number (default: 1)",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Number of sentence pairs per batch (default: 500)",
    )

    args = parser.parse_args()

    create_batch(
        batch_number=args.batch,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
