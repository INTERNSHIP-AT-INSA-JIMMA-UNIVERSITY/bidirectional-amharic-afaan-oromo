from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SPLIT_DIR = DATA_DIR / "splits"
REPORT_DIR = DATA_DIR / "reports"

CLEANED_FILE = PROCESSED_DIR / "am_or_cleaned.csv"
ANNOTATION_FILE = PROCESSED_DIR / "domain_annotation_template.csv"

SPLIT_FILES = {
    "train": SPLIT_DIR / "train.csv",
    "valid": SPLIT_DIR / "valid.csv",
    "test": SPLIT_DIR / "test.csv",
}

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

CLASSIFIER_ID = "bilingual_keyword_v1"
SAVE_EVERY = 500

# These are heuristic evidence thresholds, not model probabilities.
MIN_EVIDENCE_SCORE = 2
MIN_EVIDENCE_MARGIN = 1


# ============================================================
# 2. BILINGUAL KEYWORD LEXICON
# ============================================================

# The lists are starter vocabularies, not exhaustive dictionaries.
# Add verified words and phrases as the dataset is reviewed.

LEXICON = {
    "Agriculture": {
        "am": [
            "ግብርና", "እርሻ", "አርሶ አደር", "ሰብል", "ዘር",
            "ማዳበሪያ", "ከብት", "እንስሳ", "ወተት", "እህል",
            "የእርሻ", "መሬት", "የእንስሳት",
        ],
        "om": [
            "qonna", "qonnaan bulaa", "midhaan", "sanyii",
            "xaa'oo", "xoofoo", "loon", "horii", "aannan",
            "beeylada", "lafa", "omisha qonnaa",
        ],
    },

    "Health": {
        "am": [
            "ጤና", "ሕክምና", "ህክምና", "ሐኪም", "ዶክተር",
            "ሆስፒታል", "በሽታ", "መድሃኒት", "መድኃኒት",
            "ክትባት", "ደም", "ታካሚ", "ህመም",
        ],
        "om": [
            "fayyaa", "yaala", "ogeessa fayyaa", "hospitaala",
            "dhukkuba", "qoricha", "talaallii", "dhiiga",
            "dhukkubsataa", "wal'aansa",
        ],
    },

    "Education": {
        "am": [
            "ትምህርት", "ተማሪ", "መምህር", "ትምህርት ቤት",
            "ዩኒቨርሲቲ", "ኮሌጅ", "ፈተና", "ውጤት",
            "መጽሐፍ", "ክፍል", "ትምህርታዊ",
        ],
        "om": [
            "barnoota", "barataa", "barsiisaa", "mana barumsaa",
            "yunivarsiitii", "kolleejjii", "qormaata",
            "bu'aa qormaataa", "kitaaba", "kutaa barnootaa",
        ],
    },

    "Religion": {
        "am": [
            "ሃይማኖት", "እምነት", "ቤተ ክርስቲያን",
            "ቤተክርስቲያን", "መስጊድ", "እግዚአብሔር",
            "አላህ", "ጸሎት", "ቅዱስ", "መጽሐፍ ቅዱስ",
            "ቁርአን", "ነቢይ", "ስብከት",
        ],
        "om": [
            "amantii", "amantaa", "waaqa", "kiristaana",
            "masjiida", "kadhannaa", "kitaaba qulqulluu",
            "qur'aana", "nabii", "salaata", "lallaba",
        ],
    },

    "Business & Economy": {
        "am": [
            "ንግድ", "ኢኮኖሚ", "ገበያ", "ዋጋ", "ገንዘብ",
            "ባንክ", "ብድር", "ግብር", "ደመወዝ",
            "ኩባንያ", "ንግድ ሥራ", "ሥራ ፈጠራ",
            "ምርት", "ገቢ", "ወጪ",
        ],
        "om": [
            "daldala", "dinagdee", "gabaa", "gatii",
            "maallaqa", "baankii", "liqii", "gibira",
            "mindaa", "kampaanii", "hojii daldalaa",
            "omisha", " galii", "baasii",
        ],
    },

    "Government & Public Services": {
        "am": [
            "መንግስት", "መንግሥት", "አገልግሎት",
            "ህግ", "ሕግ", "ፍርድ ቤት", "ፖሊስ",
            "ምርጫ", "ዜጋ", "ማዘጋጃ", "ፈቃድ",
            "መታወቂያ", "አስተዳደር", "ሚኒስቴር",
        ],
        "om": [
            "mootummaa", "tajaajila", "seera",
            "mana murtii", "poolisii", "filannoo",
            "lammii", "bulchiinsa", "hayyama",
            "waraqaa eenyummaa", "ministeera",
        ],
    },

    "Culture & Environment": {
        "am": [
            "ባህል", "ቋንቋ", "ታሪክ", "ሙዚቃ", "ዳንስ",
            "በዓል", "አካባቢ", "አየር", "ውሃ", "ደን",
            "ወንዝ", "ተፈጥሮ", "አካባቢ ጥበቃ",
            "የባህል", "ቅርስ",
        ],
        "om": [
            "aadaa", "afaan", "seenaa", "muuziqaa",
            "sirba", "ayyaana", "naannoo", "qilleensa",
            "bishaan", "bosona", "laga", "uumama",
            "eegumsa naannoo", "hambaa",
        ],
    },
}


# ============================================================
# 3. GENERAL UTILITIES
# ============================================================

def normalize_text(value: object) -> str:
    """Normalize Unicode and whitespace without changing sentence meaning."""
    if pd.isna(value):
        return ""

    text = unicodedata.normalize("NFKC", str(value))
    text = text.casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(value: str) -> list[str]:
    """Tokenize Amharic and Afaan Oromo words."""
    return re.findall(
        r"[^\W_]+(?:['’][^\W_]+)*",
        normalize_text(value),
        flags=re.UNICODE,
    )


def phrase_matches(sentence_tokens: list[str], phrase: str) -> bool:
    """Match a whole word or a consecutive multiword phrase."""
    phrase_tokens = tokenize(phrase)

    if not phrase_tokens:
        return False

    size = len(phrase_tokens)

    for index in range(len(sentence_tokens) - size + 1):
        if sentence_tokens[index:index + size] == phrase_tokens:
            return True

    return False


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a CSV safely without creating a backup file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(path.name + ".tmp")

    try:
        df.to_csv(temporary_path, index=False, encoding="utf-8-sig")
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def validate_pair_columns(df: pd.DataFrame, file_path: Path) -> None:
    required = {"amharic", "oromo"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{file_path} is missing required columns: {sorted(missing)}"
        )


def pair_key(amharic: object, oromo: object) -> tuple[str, str]:
    return normalize_text(amharic), normalize_text(oromo)


# ============================================================
# 4. VALIDATE AND LOAD PROJECT DATA
# ============================================================

def load_project_data():
    required_files = [
        CLEANED_FILE,
        ANNOTATION_FILE,
        *SPLIT_FILES.values(),
    ]

    missing_files = [str(path) for path in required_files if not path.exists()]

    if missing_files:
        raise FileNotFoundError(
            "Required project files are missing:\n"
            + "\n".join(missing_files)
        )

    cleaned = pd.read_csv(CLEANED_FILE, keep_default_na=False)
    annotation = pd.read_csv(ANNOTATION_FILE, keep_default_na=False)

    validate_pair_columns(cleaned, CLEANED_FILE)
    validate_pair_columns(annotation, ANNOTATION_FILE)

    if len(cleaned) != len(annotation):
        raise ValueError(
            "Cleaned dataset and annotation template have different row counts. "
            f"Cleaned={len(cleaned)}, annotation={len(annotation)}. "
            "No files have been updated."
        )

    if "row_id" not in annotation.columns:
        raise ValueError("Annotation template must contain a row_id column.")

    expected_ids = list(range(len(annotation)))
    actual_ids = pd.to_numeric(annotation["row_id"], errors="coerce").tolist()

    if actual_ids != expected_ids:
        raise ValueError(
            "Annotation row_id values must be sequential from 0 to N-1."
        )

    # Confirm that the annotation template has not become misaligned.
    for column in ("amharic", "oromo"):
        cleaned_values = cleaned[column].map(normalize_text).tolist()
        annotation_values = annotation[column].map(normalize_text).tolist()

        if cleaned_values != annotation_values:
            raise ValueError(
                f"Row alignment mismatch in column '{column}'. "
                "No files have been updated."
            )

    if "domain" not in annotation.columns:
        annotation["domain"] = ""

    metadata_defaults = {
        "review_status": "",
        "reviewer_notes": "",
        "domain_confidence": 0.0,
        "domain_margin": 0.0,
        "domain_source": "",
        "matched_evidence": "",
    }

    for column, default in metadata_defaults.items():
        if column not in annotation.columns:
            annotation[column] = default

    splits = {}

    for split_name, split_path in SPLIT_FILES.items():
        split_df = pd.read_csv(split_path, keep_default_na=False)
        validate_pair_columns(split_df, split_path)
        splits[split_name] = split_df

    print(f"Cleaned dataset: {len(cleaned):,} rows")
    print(f"Annotation rows: {len(annotation):,}")
    print("Existing train/valid/test files found.")

    return cleaned, annotation, splits


# ============================================================
# 5. BILINGUAL DOMAIN SCORING
# ============================================================

def score_language(text: str, language: str) -> dict[str, int]:
    tokens = tokenize(text)
    scores = {}

    for domain, language_terms in LEXICON.items():
        score = 0

        for term in language_terms[language]:
            term_tokens = tokenize(term)

            if phrase_matches(tokens, term):
                # Phrases provide more evidence than a single word.
                score += 2 if len(term_tokens) > 1 else 1

        scores[domain] = score

    return scores


def classify_pair(amharic: str, oromo: str) -> dict:
    am_scores = score_language(amharic, "am")
    om_scores = score_language(oromo, "om")

    combined = {
        domain: am_scores[domain] + om_scores[domain]
        for domain in LEXICON
    }

    ranked = sorted(
        combined.items(),
        key=lambda item: (-item[1], item[0]),
    )

    best_domain, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0
    margin = best_score - second_score

    am_support = am_scores[best_domain] > 0
    om_support = om_scores[best_domain] > 0

    evidence = {
        "amharic": am_scores[best_domain],
        "oromo": om_scores[best_domain],
        "combined": best_score,
    }

    if best_score == 0:
        assigned_domain = "General"
        status = "needs_review"
        confidence = 0.0
        margin = 0
        evidence["note"] = "No domain-specific keyword evidence."

    else:
        assigned_domain = best_domain

        # A high score is still heuristic evidence, not semantic proof.
        confidence = round(
            best_score / (best_score + 2.0),
            4,
        )

        strong_evidence = (
            best_score >= MIN_EVIDENCE_SCORE
            and margin >= MIN_EVIDENCE_MARGIN
            and am_support
            and om_support
        )

        status = "auto_candidate" if strong_evidence else "needs_review"

        if not am_support or not om_support:
            evidence["note"] = (
                "Domain evidence found in only one language."
            )
        elif margin < MIN_EVIDENCE_MARGIN:
            evidence["note"] = "Competing domain scores are too close."
        elif best_score < MIN_EVIDENCE_SCORE:
            evidence["note"] = "Insufficient keyword evidence."

    return {
        "domain": assigned_domain,
        "review_status": status,
        "domain_confidence": confidence,
        "domain_margin": margin,
        "domain_source": CLASSIFIER_ID,
        "matched_evidence": json.dumps(
            evidence,
            ensure_ascii=False,
        ),
    }


# ============================================================
# 6. CLASSIFY ALL ANNOTATION ROWS
# ============================================================

def classify_all(
    annotation: pd.DataFrame,
    save_every: int = SAVE_EVERY,
    force_reclassify: bool = False,
) -> pd.DataFrame:

    total = len(annotation)
    last_saved = 0

    print("\nStarting bilingual domain classification...")
    print("This is a keyword-based first pass, not a validated AI model.")

    for index, row in annotation.iterrows():

        existing_domain = str(row.get("domain", "")).strip()
        existing_status = str(row.get("review_status", "")).strip()
        existing_source = str(row.get("domain_source", "")).strip()

        # Preserve explicitly reviewed labels unless force-reclassify is used.
        if (
            not force_reclassify
            and existing_domain in DOMAINS
            and existing_status == "reviewed"
        ):
            continue

        # Preserve labels from this same classifier when resuming.
        if (
            not force_reclassify
            and existing_domain in DOMAINS
            and existing_source == CLASSIFIER_ID
        ):
            continue

        result = classify_pair(
            str(row["amharic"]),
            str(row["oromo"]),
        )

        for column, value in result.items():
            annotation.at[index, column] = value

        completed = index + 1

        if completed - last_saved >= save_every:
            atomic_write_csv(annotation, ANNOTATION_FILE)
            last_saved = completed

            print(
                f"Progress: {completed:,}/{total:,} "
                f"({completed / total * 100:.1f}%)"
            )

    atomic_write_csv(annotation, ANNOTATION_FILE)

    print(f"\nAnnotation saved: {ANNOTATION_FILE}")
    return annotation


# ============================================================
# 7. VALIDATE DOMAIN ASSIGNMENTS AND BUILD PAIR MAPPING
# ============================================================

def build_pair_domain_map(annotation: pd.DataFrame) -> dict:
    mapping = {}
    conflicts = []

    for _, row in annotation.iterrows():
        domain = str(row["domain"]).strip()

        if domain not in DOMAINS:
            raise ValueError(
                f"Invalid or missing domain at row_id={row['row_id']}: "
                f"{domain!r}"
            )

        key = pair_key(row["amharic"], row["oromo"])

        if key in mapping and mapping[key] != domain:
            conflicts.append((key, mapping[key], domain))
        else:
            mapping[key] = domain

    if conflicts:
        examples = conflicts[:5]
        raise ValueError(
            "Identical sentence pairs have conflicting domain labels. "
            "Resolve these conflicts before applying domains. "
            f"Examples: {examples}"
        )

    return mapping


# ============================================================
# 8. PREPARE ALL OUTPUTS BEFORE WRITING ANY DATASET
# ============================================================

def prepare_domain_updates(
    cleaned: pd.DataFrame,
    annotation: pd.DataFrame,
    splits: dict,
) -> dict:

    mapping = build_pair_domain_map(annotation)

    updates = {}

    # The cleaned data and annotation have already been checked
    # for exact row alignment. Apply labels in their existing order.
    cleaned_updated = cleaned.copy()
    cleaned_updated["domain"] = annotation["domain"].tolist()
    updates["cleaned"] = cleaned_updated

    # Validate every split before writing any output.
    for split_name, split_df in splits.items():
        split_updated = split_df.copy()
        assigned_domains = []
        missing_pairs = []

        for row_index, row in split_df.iterrows():
            key = pair_key(row["amharic"], row["oromo"])
            domain = mapping.get(key)

            if domain is None:
                missing_pairs.append(row_index)
            else:
                assigned_domains.append(domain)

        if missing_pairs:
            raise ValueError(
                f"{split_name}.csv contains {len(missing_pairs)} "
                "sentence pairs not found in the annotation template. "
                "No dataset files have been updated."
            )

        split_updated["domain"] = assigned_domains
        updates[split_name] = split_updated

    return updates


def apply_domain_updates(updates: dict) -> None:
    """Apply all validated outputs without changing sentence columns."""

    output_paths = {
        "cleaned": CLEANED_FILE,
        "train": SPLIT_FILES["train"],
        "valid": SPLIT_FILES["valid"],
        "test": SPLIT_FILES["test"],
    }

    # All mapping checks happen before this function is called.
    for name, path in output_paths.items():
        atomic_write_csv(updates[name], path)
        print(f"Updated: {path}")


# ============================================================
# 9. REPORTS
# ============================================================

def create_reports(annotation: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    valid = annotation[annotation["domain"].isin(DOMAINS)].copy()

    counts = (
        valid["domain"]
        .value_counts()
        .reindex(DOMAINS, fill_value=0)
    )

    statistics = pd.DataFrame({
        "domain": DOMAINS,
        "count": [int(counts[domain]) for domain in DOMAINS],
    })

    statistics["percentage"] = (
        statistics["count"] / max(len(valid), 1) * 100
    ).round(2)

    statistics.to_csv(
        REPORT_DIR / "domain_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    review_counts = (
        valid["review_status"]
        .value_counts()
        .to_dict()
    )

    no_evidence = 0

    for value in valid["matched_evidence"]:
        try:
            evidence = json.loads(str(value))
            if evidence.get("combined", 0) == 0:
                no_evidence += 1
        except (ValueError, TypeError):
            pass

    report_lines = [
        "AMHARIC-AFAAN OROMO DOMAIN ANALYSIS",
        "=" * 55,
        "",
        f"Total annotation rows: {len(annotation):,}",
        f"Rows with valid domain labels: {len(valid):,}",
        "",
        "DOMAIN DISTRIBUTION",
        "-" * 55,
    ]

    for _, row in statistics.iterrows():
        report_lines.append(
            f"{row['domain']}: {int(row['count']):,} "
            f"({row['percentage']:.2f}%)"
        )

    report_lines.extend([
        "",
        "CLASSIFICATION REVIEW STATUS",
        "-" * 55,
        f"Auto candidates: {review_counts.get('auto_candidate', 0):,}",
        f"Needs review: {review_counts.get('needs_review', 0):,}",
        f"Reviewed: {review_counts.get('reviewed', 0):,}",
        f"Rows with no keyword evidence: {no_evidence:,}",
        "",
        "IMPORTANT LIMITATION",
        "-" * 55,
        "This report uses a bilingual keyword-based heuristic classifier.",
        "The evidence score is not a calibrated probability.",
        "Auto candidates are not guaranteed to be semantically correct.",
        "Rows marked needs_review require human verification.",
        "Rows without domain-specific evidence are provisionally assigned",
        "to General and marked needs_review.",
    ])

    report_path = REPORT_DIR / "domain_analysis_report.txt"
    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    # Charts are optional. Dataset classification does not depend on them.
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 6))
        plt.bar(statistics["domain"], statistics["count"])
        plt.title("Amharic–Afaan Oromo Dataset Domain Distribution")
        plt.xlabel("Domain")
        plt.ylabel("Number of sentence pairs")
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(
            REPORT_DIR / "domain_distribution.png",
            dpi=200,
        )
        plt.close()

        status_data = valid["review_status"].value_counts()

        plt.figure(figsize=(8, 5))
        plt.bar(status_data.index, status_data.values)
        plt.title("Domain Classification Review Status")
        plt.xlabel("Review status")
        plt.ylabel("Number of sentence pairs")
        plt.tight_layout()
        plt.savefig(
            REPORT_DIR / "domain_characteristics.png",
            dpi=200,
        )
        plt.close()

    except ImportError:
        print("Matplotlib not installed; CSV and TXT reports were created.")

    print("\nReports saved in:")
    print(REPORT_DIR)


# ============================================================
# 10. MAIN
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bilingual Amharic–Afaan Oromo domain analysis."
    )

    parser.add_argument(
        "--save-every",
        type=int,
        default=SAVE_EVERY,
        help="Save annotation progress after this many rows.",
    )

    parser.add_argument(
        "--force-reclassify",
        action="store_true",
        help="Reclassify all rows, including previously reviewed rows.",
    )

    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Create reports from existing annotations without applying labels.",
    )

    args = parser.parse_args()

    if args.save_every < 1:
        raise ValueError("--save-every must be at least 1.")

    try:
        cleaned, annotation, splits = load_project_data()

        if args.analyze_only:
            create_reports(annotation)
            print("\nAnalysis-only operation completed.")
            return

        annotation = classify_all(
            annotation,
            save_every=args.save_every,
            force_reclassify=args.force_reclassify,
        )

        print("\nValidating all domain assignments and split mappings...")

        updates = prepare_domain_updates(
            cleaned,
            annotation,
            splits,
        )

        print("\nAll mappings validated. Applying domain labels...")
        apply_domain_updates(updates)

        create_reports(annotation)

        print("\n" + "=" * 60)
        print("DOMAIN CLASSIFICATION AND APPLICATION COMPLETED")
        print("=" * 60)
        print(f"Total rows: {len(annotation):,}")
        print("Updated: am_or_cleaned.csv")
        print("Updated: train.csv")
        print("Updated: valid.csv")
        print("Updated: test.csv")
        print("Existing split membership preserved.")
        print("Original Amharic and Afaan Oromo text preserved.")
        print("Review status is available in domain_annotation_template.csv.")

    except Exception as error:
        print("\nERROR:", error)
        print("Check the message above. Do not start model training yet.")
        sys.exit(1)


if __name__ == "__main__":
    main()