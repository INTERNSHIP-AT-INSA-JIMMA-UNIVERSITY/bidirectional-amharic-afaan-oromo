
from __future__ import annotations

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORT_DIR = DATA_DIR / "reports" / "eda"

INPUT_FILE = PROCESSED_DIR / "am_or_cleaned.csv"
ANNOTATION_FILE = PROCESSED_DIR / "domain_annotation_template.csv"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_ROWS = 236425
RANDOM_STATE = 42
MAX_SCATTER_POINTS = 20000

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

plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["axes.grid"] = True


# ============================================================
# 2. LOAD AND VALIDATE DATASET
# ============================================================

def load_data() -> pd.DataFrame:

    print("\n" + "=" * 75)
    print("LOADING AMHARIC-AFAAN OROMO DATASET")
    print("=" * 75)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE, encoding="utf-8")

    required_columns = [
        "amharic",
        "oromo",
        "domain",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} rows, "
            f"but found {len(df):,}. "
            "Check the dataset before continuing."
        )

    print(f"Dataset: {INPUT_FILE}")
    print(f"Total parallel pairs: {len(df):,}")
    print(f"Columns: {df.columns.tolist()}")

    return df


# ============================================================
# 3. DATA QUALITY VALIDATION
# ============================================================

def validate_data(df: pd.DataFrame) -> dict:

    print("\n" + "=" * 75)
    print("DATA QUALITY VALIDATION")
    print("=" * 75)

    missing_amharic = int(df["amharic"].isna().sum())
    missing_oromo = int(df["oromo"].isna().sum())
    missing_domain = int(df["domain"].isna().sum())

    empty_amharic = int(
        df["amharic"]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )

    empty_oromo = int(
        df["oromo"]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )

    domain_values = (
        df["domain"]
        .astype("string")
        .str.strip()
    )

    invalid_domain = (
        domain_values.isna()
        | ~domain_values.isin(DOMAINS)
    )

    quality = {
        "total_rows": len(df),
        "missing_amharic": missing_amharic,
        "missing_oromo": missing_oromo,
        "missing_domain": missing_domain,
        "empty_amharic": empty_amharic,
        "empty_oromo": empty_oromo,
        "invalid_domain": int(invalid_domain.sum()),
        "unique_domains": int(domain_values.nunique()),
    }

    for name, value in quality.items():
        print(f"{name.replace('_', ' ').title():30}: {value:,}")

    if (
        missing_amharic
        or missing_oromo
        or missing_domain
        or empty_amharic
        or empty_oromo
        or invalid_domain.any()
    ):
        raise ValueError(
            "Dataset quality validation failed. "
            "No dataset files were modified."
        )

    print("\nAll required dataset checks passed.")

    return quality


# ============================================================
# 4. CALCULATE BILINGUAL METRICS
# ============================================================

def calculate_metrics(df: pd.DataFrame) -> pd.DataFrame:

    print("\nCalculating bilingual sentence metrics...")

    result = df.copy()

    result["amharic"] = result["amharic"].astype(str)
    result["oromo"] = result["oromo"].astype(str)
    result["domain"] = result["domain"].astype(str).str.strip()

    # Character counts, including spaces and punctuation.
    result["am_chars"] = result["amharic"].str.len()
    result["or_chars"] = result["oromo"].str.len()

    # Word counts.
    result["am_words"] = result["amharic"].str.split().str.len()
    result["or_words"] = result["oromo"].str.split().str.len()

    # Parallel length ratios.
    result["char_ratio"] = (
        result["or_chars"]
        / result["am_chars"].replace(0, np.nan)
    )

    result["word_ratio"] = (
        result["or_words"]
        / result["am_words"].replace(0, np.nan)
    )

    return result


# ============================================================
# 5. MAXIMUM SENTENCE LENGTH ANALYSIS
# ============================================================

def get_maximum_examples(df: pd.DataFrame) -> dict:

    am_index = df["am_chars"].idxmax()
    or_index = df["or_chars"].idxmax()

    return {
        "amharic": {
            "index": int(am_index),
            "characters": int(df.loc[am_index, "am_chars"]),
            "words": int(df.loc[am_index, "am_words"]),
            "sentence": df.loc[am_index, "amharic"],
            "translation": df.loc[am_index, "oromo"],
        },
        "oromo": {
            "index": int(or_index),
            "characters": int(df.loc[or_index, "or_chars"]),
            "words": int(df.loc[or_index, "or_words"]),
            "sentence": df.loc[or_index, "oromo"],
            "translation": df.loc[or_index, "amharic"],
        },
    }


def print_maximum_examples(maximums: dict) -> None:

    am = maximums["amharic"]
    om = maximums["oromo"]

    print("\n" + "=" * 75)
    print("MAXIMUM SENTENCE CHARACTER LENGTHS")
    print("=" * 75)

    print("\nLONGEST AMHARIC SENTENCE")
    print("-" * 75)
    print(f"Dataset row index: {am['index']}")
    print(f"Characters: {am['characters']:,}")
    print(f"Words: {am['words']:,}")
    print(f"Amharic: {am['sentence']}")
    print(f"Afaan Oromo translation: {am['translation']}")

    print("\nLONGEST AFAAN OROMO SENTENCE")
    print("-" * 75)
    print(f"Dataset row index: {om['index']}")
    print(f"Characters: {om['characters']:,}")
    print(f"Words: {om['words']:,}")
    print(f"Afaan Oromo: {om['sentence']}")
    print(f"Amharic translation: {om['translation']}")

    print("\n" + "=" * 75)


# ============================================================
# 6. BASIC EDA SUMMARY
# ============================================================

def print_summary(df: pd.DataFrame) -> None:

    print("\n" + "=" * 75)
    print("BILINGUAL DATASET EDA SUMMARY")
    print("=" * 75)

    print(f"Total parallel pairs: {len(df):,}")

    print("\nAMHARIC STATISTICS")
    print(f"Average characters: {df['am_chars'].mean():.2f}")
    print(f"Median characters: {df['am_chars'].median():.2f}")
    print(f"Average words: {df['am_words'].mean():.2f}")
    print(f"Median words: {df['am_words'].median():.2f}")
    print(f"Maximum characters: {df['am_chars'].max():,}")
    print(f"Maximum words: {df['am_words'].max():,}")

    print("\nAFAAN OROMO STATISTICS")
    print(f"Average characters: {df['or_chars'].mean():.2f}")
    print(f"Median characters: {df['or_chars'].median():.2f}")
    print(f"Average words: {df['or_words'].mean():.2f}")
    print(f"Median words: {df['or_words'].median():.2f}")
    print(f"Maximum characters: {df['or_chars'].max():,}")
    print(f"Maximum words: {df['or_words'].max():,}")

    print("\nPARALLEL LENGTH RATIOS")
    print(
        "Average character ratio (Oromo / Amharic): "
        f"{df['char_ratio'].mean():.3f}"
    )
    print(
        "Average word ratio (Oromo / Amharic): "
        f"{df['word_ratio'].mean():.3f}"
    )

    print("\nDOMAIN SUMMARY")

    domain_counts = (
        df["domain"]
        .value_counts()
        .reindex(DOMAINS, fill_value=0)
    )

    for domain, count in domain_counts.items():
        percentage = count / len(df) * 100

        print(
            f"{domain:40} "
            f"{count:>9,} ({percentage:5.2f}%)"
        )


# ============================================================
# 7. CHART 1: SENTENCE LENGTH DISTRIBUTIONS
# ============================================================

def plot_length_distributions(df: pd.DataFrame) -> None:

    print("\nGenerating sentence length distributions...")

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    fig.suptitle(
        "Amharic and Afaan Oromo Sentence Length Distributions",
        fontsize=15,
        fontweight="bold",
    )

    axes[0, 0].hist(
        df["am_chars"],
        bins=50,
        alpha=0.65,
        label="Amharic",
    )

    axes[0, 0].hist(
        df["or_chars"],
        bins=50,
        alpha=0.65,
        label="Afaan Oromo",
    )

    axes[0, 0].set_title("Character Count Distribution")
    axes[0, 0].set_xlabel("Number of Characters")
    axes[0, 0].set_ylabel("Frequency")
    axes[0, 0].legend()

    axes[0, 1].hist(
        df["am_words"],
        bins=40,
        alpha=0.65,
        label="Amharic",
    )

    axes[0, 1].hist(
        df["or_words"],
        bins=40,
        alpha=0.65,
        label="Afaan Oromo",
    )

    axes[0, 1].set_title("Word Count Distribution")
    axes[0, 1].set_xlabel("Number of Words")
    axes[0, 1].set_ylabel("Frequency")
    axes[0, 1].legend()

    # Matplotlib compatibility: use tick_labels.
    axes[1, 0].boxplot(
        [df["am_chars"], df["or_chars"]],
        tick_labels=["Amharic", "Afaan Oromo"],
    )

    axes[1, 0].set_title("Character Length Comparison")
    axes[1, 0].set_ylabel("Number of Characters")

    axes[1, 1].boxplot(
        [df["am_words"], df["or_words"]],
        tick_labels=["Amharic", "Afaan Oromo"],
    )

    axes[1, 1].set_title("Word Length Comparison")
    axes[1, 1].set_ylabel("Number of Words")

    plt.tight_layout()

    output = REPORT_DIR / "1_bilingual_length_distributions.png"

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output}")


# ============================================================
# 8. CHART 2: PARALLEL SENTENCE RELATIONSHIP
# ============================================================

def plot_parallel_relationship(df: pd.DataFrame) -> None:

    print("\nGenerating parallel sentence relationship chart...")

    sample = df.sample(
        n=min(len(df), MAX_SCATTER_POINTS),
        random_state=RANDOM_STATE,
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    fig.suptitle(
        "Parallel Sentence Length Relationship",
        fontsize=15,
        fontweight="bold",
    )

    axes[0].scatter(
        sample["am_words"],
        sample["or_words"],
        alpha=0.25,
    )

    axes[0].set_title("Word Count: Amharic vs Afaan Oromo")
    axes[0].set_xlabel("Amharic Word Count")
    axes[0].set_ylabel("Afaan Oromo Word Count")

    axes[1].scatter(
        sample["am_chars"],
        sample["or_chars"],
        alpha=0.25,
    )

    axes[1].set_title("Character Count: Amharic vs Afaan Oromo")
    axes[1].set_xlabel("Amharic Character Count")
    axes[1].set_ylabel("Afaan Oromo Character Count")

    plt.tight_layout()

    output = REPORT_DIR / "2_parallel_sentence_relationship.png"

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output}")


# ============================================================
# 9. CHART 3: LENGTH RATIO DISTRIBUTIONS
# ============================================================

def plot_length_ratios(df: pd.DataFrame) -> None:

    print("\nGenerating bilingual length ratio charts...")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    fig.suptitle(
        "Amharic-Afaan Oromo Sentence Length Ratios",
        fontsize=15,
        fontweight="bold",
    )

    char_ratios = (
        df["char_ratio"]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    word_ratios = (
        df["word_ratio"]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    char_limit = char_ratios.quantile(0.99)
    word_limit = word_ratios.quantile(0.99)

    axes[0].hist(
        char_ratios[char_ratios <= char_limit],
        bins=40,
    )

    axes[0].axvline(
        char_ratios.mean(),
        linestyle="--",
        label=f"Mean: {char_ratios.mean():.2f}",
    )

    axes[0].set_title("Character Ratio Distribution")
    axes[0].set_xlabel("Oromo Characters / Amharic Characters")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    axes[1].hist(
        word_ratios[word_ratios <= word_limit],
        bins=40,
    )

    axes[1].axvline(
        word_ratios.mean(),
        linestyle="--",
        label=f"Mean: {word_ratios.mean():.2f}",
    )

    axes[1].set_title("Word Ratio Distribution")
    axes[1].set_xlabel("Oromo Words / Amharic Words")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()

    plt.tight_layout()

    output = REPORT_DIR / "3_bilingual_length_ratios.png"

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output}")


# ============================================================
# 10. DOMAIN-BASED SENTENCE STATISTICS
# ============================================================

def calculate_domain_statistics(
    df: pd.DataFrame,
) -> pd.DataFrame:

    print("\nCalculating sentence statistics by domain...")

    domain_stats = (
        df.groupby("domain")
        .agg(
            sentence_pairs=("domain", "size"),
            amharic_avg_chars=("am_chars", "mean"),
            oromo_avg_chars=("or_chars", "mean"),
            amharic_median_chars=("am_chars", "median"),
            oromo_median_chars=("or_chars", "median"),
            amharic_avg_words=("am_words", "mean"),
            oromo_avg_words=("or_words", "mean"),
            amharic_max_chars=("am_chars", "max"),
            oromo_max_chars=("or_chars", "max"),
            amharic_max_words=("am_words", "max"),
            oromo_max_words=("or_words", "max"),
        )
        .round(2)
        .reindex(DOMAINS)
        .reset_index()
    )

    output = REPORT_DIR / "eda_domain_statistics.csv"

    domain_stats.to_csv(
        output,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Saved: {output}")

    return domain_stats


# ============================================================
# 11. DOMAIN ANNOTATION REVIEW SUMMARY
# ============================================================

def annotation_review_summary() -> dict | None:

    if not ANNOTATION_FILE.exists():
        return None

    annotation = pd.read_csv(
        ANNOTATION_FILE,
        encoding="utf-8",
    )

    summary = {
        "annotation_rows": len(annotation),
    }

    if "review_status" in annotation.columns:
        summary["review_status"] = (
            annotation["review_status"]
            .fillna("missing")
            .value_counts()
            .to_dict()
        )

    if "domain_source" in annotation.columns:
        summary["domain_source"] = (
            annotation["domain_source"]
            .fillna("missing")
            .value_counts()
            .to_dict()
        )

    if "matched_evidence" in annotation.columns:
        summary["empty_matched_evidence"] = int(
            annotation["matched_evidence"]
            .fillna("")
            .astype(str)
            .str.strip()
            .eq("")
            .sum()
        )

    return summary


# ============================================================
# 12. SAVE TEXT REPORT
# ============================================================

def save_eda_report(
    df: pd.DataFrame,
    domain_stats: pd.DataFrame,
    quality: dict,
    review: dict | None,
    maximums: dict,
) -> None:

    output = REPORT_DIR / "eda_analysis_report.txt"

    with open(output, "w", encoding="utf-8") as report:

        report.write("=" * 75 + "\n")
        report.write(
            "BIDIRECTIONAL AMHARIC-AFAAN OROMO EDA REPORT\n"
        )
        report.write("=" * 75 + "\n\n")

        report.write(
            f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}\n"
        )
        report.write(f"Total parallel pairs: {len(df):,}\n")
        report.write(
            f"Number of domains: {df['domain'].nunique()}\n\n"
        )

        report.write("DATA QUALITY\n")
        report.write("-" * 50 + "\n")

        for key, value in quality.items():
            report.write(
                f"{key.replace('_', ' ').title()}: {value:,}\n"
            )

        report.write("\nAMHARIC STATISTICS\n")
        report.write("-" * 50 + "\n")

        report.write(
            f"Average characters: {df['am_chars'].mean():.2f}\n"
        )
        report.write(
            f"Median characters: {df['am_chars'].median():.2f}\n"
        )
        report.write(
            f"Average words: {df['am_words'].mean():.2f}\n"
        )
        report.write(
            f"Median words: {df['am_words'].median():.2f}\n"
        )
        report.write(
            f"Maximum characters: {df['am_chars'].max():,}\n"
        )
        report.write(
            f"Maximum words: {df['am_words'].max():,}\n\n"
        )

        report.write("AFAAN OROMO STATISTICS\n")
        report.write("-" * 50 + "\n")

        report.write(
            f"Average characters: {df['or_chars'].mean():.2f}\n"
        )
        report.write(
            f"Median characters: {df['or_chars'].median():.2f}\n"
        )
        report.write(
            f"Average words: {df['or_words'].mean():.2f}\n"
        )
        report.write(
            f"Median words: {df['or_words'].median():.2f}\n"
        )
        report.write(
            f"Maximum characters: {df['or_chars'].max():,}\n"
        )
        report.write(
            f"Maximum words: {df['or_words'].max():,}\n\n"
        )

        report.write("MAXIMUM SENTENCE EXAMPLES\n")
        report.write("-" * 75 + "\n")

        am = maximums["amharic"]
        om = maximums["oromo"]

        report.write("\nLONGEST AMHARIC SENTENCE\n")
        report.write(f"Dataset row index: {am['index']}\n")
        report.write(f"Characters: {am['characters']:,}\n")
        report.write(f"Words: {am['words']:,}\n")
        report.write(f"Amharic: {am['sentence']}\n")
        report.write(
            f"Afaan Oromo translation: {am['translation']}\n"
        )

        report.write("\nLONGEST AFAAN OROMO SENTENCE\n")
        report.write(f"Dataset row index: {om['index']}\n")
        report.write(f"Characters: {om['characters']:,}\n")
        report.write(f"Words: {om['words']:,}\n")
        report.write(f"Afaan Oromo: {om['sentence']}\n")
        report.write(
            f"Amharic translation: {om['translation']}\n\n"
        )

        report.write("LENGTH RATIOS\n")
        report.write("-" * 50 + "\n")

        report.write(
            f"Average character ratio: "
            f"{df['char_ratio'].mean():.3f}\n"
        )
        report.write(
            f"Average word ratio: "
            f"{df['word_ratio'].mean():.3f}\n\n"
        )

        report.write("DOMAIN STATISTICS\n")
        report.write("-" * 75 + "\n")
        report.write(domain_stats.to_string(index=False))
        report.write("\n\n")

        report.write("ANNOTATION REVIEW STATUS\n")
        report.write("-" * 50 + "\n")

        if review is None:
            report.write(
                "Annotation review information unavailable.\n"
            )
        else:
            report.write(
                f"Annotation rows: "
                f"{review['annotation_rows']:,}\n"
            )

            for key in ["review_status", "domain_source"]:
                if key in review:
                    report.write(f"\n{key}:\n")

                    for label, count in review[key].items():
                        report.write(
                            f"  {label}: {count:,}\n"
                        )

            if "empty_matched_evidence" in review:
                report.write(
                    "\nRows without keyword evidence: "
                    f"{review['empty_matched_evidence']:,}\n"
                )

        report.write("\n\nCLASSIFICATION LIMITATION\n")
        report.write("-" * 50 + "\n")
        report.write(
            "Domain labels were generated using a bilingual "
            "keyword-based heuristic classifier.\n"
        )
        report.write(
            "Domain statistics describe the assigned labels; "
            "they do not establish semantic classification accuracy.\n"
        )

        report.write("\n\nCHARACTER COUNT NOTE\n")
        report.write("-" * 50 + "\n")
        report.write(
            "Character counts use Python string length. "
            "They include spaces and punctuation and count Unicode "
            "code points, which may differ from displayed grapheme "
            "counts for some characters.\n"
        )

        report.write("\n" + "=" * 75 + "\n")
        report.write("END OF EDA REPORT\n")
        report.write("=" * 75)

    print(f"Saved: {output}")


# ============================================================
# 13. MAIN EXECUTION
# ============================================================

def main() -> None:

    print("\n" + "=" * 75)
    print("BIDIRECTIONAL AMHARIC <-> AFAAN OROMO")
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 75)

    df = load_data()

    quality = validate_data(df)

    df = calculate_metrics(df)

    print_summary(df)

    # Analyze the longest sentence in each language.
    maximums = get_maximum_examples(df)
    print_maximum_examples(maximums)

    # Generate visualizations.
    plot_length_distributions(df)
    plot_parallel_relationship(df)
    plot_length_ratios(df)

    # Domain statistics.
    domain_stats = calculate_domain_statistics(df)

    # Annotation review information.
    review = annotation_review_summary()

    # Save complete report.
    save_eda_report(
        df,
        domain_stats,
        quality,
        review,
        maximums,
    )

    print("\n" + "=" * 75)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print(f"\nOutput directory: {REPORT_DIR}")

    print("\nGenerated files:")
    print("1. 1_bilingual_length_distributions.png")
    print("2. 2_parallel_sentence_relationship.png")
    print("3. 3_bilingual_length_ratios.png")
    print("4. eda_domain_statistics.csv")
    print("5. eda_analysis_report.txt")

    print("\nOriginal dataset was not modified.")


if __name__ == "__main__":
    main()
