"""
===============================================================================
EXPLORATORY DATA ANALYSIS (EDA)
BIDIRECTIONAL AMHARIC <-> AFAAN OROMO NEURAL MACHINE TRANSLATION
===============================================================================

PROJECT: Bidirectional Amharic-Afaan Oromo NMT
DATASET: 177,771 parallel sentence pairs
INPUT:
    data/processed/am_or_final_20domains_recovered.csv

OUTPUT:
    data/reports/eda/

PURPOSE:
    1. Analyze sentence length in both languages.
    2. Analyze word-count distributions.
    3. Examine parallel sentence-length relationships.
    4. Analyze character and word length ratios.
    5. Calculate statistics for each domain.

IMPORTANT:
    - Does not modify the original dataset.
    - Does not reclassify domain labels.
    - Supports both translation directions.
===============================================================================
"""

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# 1. PROJECT PATHS AND CONFIGURATION
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORT_DIR = DATA_DIR / "reports" / "eda"

INPUT_FILE = PROCESSED_DIR / "am_or_final_20domains_recovered.csv"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
MAX_SCATTER_POINTS = 20000

plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["axes.grid"] = True


# =============================================================================
# 2. LOAD DATASET
# =============================================================================

def load_data():

    print("\n" + "=" * 75)
    print("LOADING BIDIRECTIONAL AMHARIC-AFAAN OROMO DATASET")
    print("=" * 75)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE, encoding="utf-8")

    required_columns = ["amharic", "oromo", "domain"]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print(f"Dataset loaded successfully: {INPUT_FILE}")
    print(f"Total parallel pairs: {len(df):,}")
    print(f"Columns: {df.columns.tolist()}")

    return df


# =============================================================================
# 3. CALCULATE BILINGUAL METRICS
# =============================================================================

def calculate_metrics(df):

    print("\nCalculating bilingual sentence metrics...")

    df = df.copy()

    # Normalize values for analysis only.
    df["amharic"] = df["amharic"].fillna("").astype(str)
    df["oromo"] = df["oromo"].fillna("").astype(str)

    # Character counts.
    df["am_chars"] = df["amharic"].str.len()
    df["or_chars"] = df["oromo"].str.len()

    # Word counts.
    df["am_words"] = df["amharic"].str.split().str.len()
    df["or_words"] = df["oromo"].str.split().str.len()

    # Character length ratio.
    df["char_ratio"] = (
        df["or_chars"] /
        df["am_chars"].replace(0, np.nan)
    )

    # Word length ratio.
    df["word_ratio"] = (
        df["or_words"] /
        df["am_words"].replace(0, np.nan)
    )

    return df


# =============================================================================
# 4. BASIC EDA SUMMARY
# =============================================================================

def print_summary(df):

    print("\n" + "=" * 75)
    print("BILINGUAL DATASET EDA SUMMARY")
    print("=" * 75)

    print(f"Total parallel pairs: {len(df):,}")

    print("\nAMHARIC STATISTICS")

    print(f"Average characters: {df['am_chars'].mean():.2f}")
    print(f"Average words: {df['am_words'].mean():.2f}")
    print(f"Maximum characters: {df['am_chars'].max()}")
    print(f"Maximum words: {df['am_words'].max()}")

    print("\nAFAAN OROMO STATISTICS")

    print(f"Average characters: {df['or_chars'].mean():.2f}")
    print(f"Average words: {df['or_words'].mean():.2f}")
    print(f"Maximum characters: {df['or_chars'].max()}")
    print(f"Maximum words: {df['or_words'].max()}")

    print("\nPARALLEL LENGTH RATIOS")

    print(
        "Average character ratio (Oromo / Amharic): "
        f"{df['char_ratio'].mean():.2f}"
    )

    print(
        "Average word ratio (Oromo / Amharic): "
        f"{df['word_ratio'].mean():.2f}"
    )

    print("\nDOMAIN SUMMARY")

    domain_counts = df["domain"].value_counts()

    print(f"Number of domains: {df['domain'].nunique()}")

    for domain, count in domain_counts.items():

        percentage = count / len(df) * 100

        print(
            f"{domain:40} "
            f"{count:>9,} ({percentage:5.2f}%)"
        )


# =============================================================================
# 5. CHART 1: SENTENCE LENGTH DISTRIBUTIONS
# =============================================================================

def plot_length_distributions(df):

    print("\nGenerating sentence length distributions...")

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    fig.suptitle(
        "Amharic and Afaan Oromo Sentence Length Distributions",
        fontsize=15,
        fontweight="bold"
    )

    # Character distribution.
    axes[0, 0].hist(
        df["am_chars"],
        bins=50,
        alpha=0.65,
        label="Amharic"
    )

    axes[0, 0].hist(
        df["or_chars"],
        bins=50,
        alpha=0.65,
        label="Afaan Oromo"
    )

    axes[0, 0].set_title("Character Count Distribution")
    axes[0, 0].set_xlabel("Number of Characters")
    axes[0, 0].set_ylabel("Frequency")
    axes[0, 0].legend()

    # Word distribution.
    axes[0, 1].hist(
        df["am_words"],
        bins=40,
        alpha=0.65,
        label="Amharic"
    )

    axes[0, 1].hist(
        df["or_words"],
        bins=40,
        alpha=0.65,
        label="Afaan Oromo"
    )

    axes[0, 1].set_title("Word Count Distribution")
    axes[0, 1].set_xlabel("Number of Words")
    axes[0, 1].set_ylabel("Frequency")
    axes[0, 1].legend()

    # Character boxplot.
    axes[1, 0].boxplot(
        [df["am_chars"], df["or_chars"]],
        tick_labels=["Amharic", "Afaan Oromo"]
    )

    axes[1, 0].set_title("Character Length Comparison")
    axes[1, 0].set_ylabel("Number of Characters")

    # Word boxplot.
    axes[1, 1].boxplot(
        [df["am_words"], df["or_words"]],
        tick_labels=["Amharic", "Afaan Oromo"]
    )

    axes[1, 1].set_title("Word Length Comparison")
    axes[1, 1].set_ylabel("Number of Words")

    plt.tight_layout()

    output = REPORT_DIR / "1_bilingual_length_distributions.png"

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output}")


# =============================================================================
# 6. CHART 2: PARALLEL SENTENCE LENGTH RELATIONSHIP
# =============================================================================

def plot_parallel_relationship(df):

    print("\nGenerating parallel sentence relationship chart...")

    # Sample points to keep the chart readable.
    sample = df.sample(
        n=min(len(df), MAX_SCATTER_POINTS),
        random_state=RANDOM_STATE
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    fig.suptitle(
        "Parallel Sentence Length Relationship",
        fontsize=15,
        fontweight="bold"
    )

    # Word count relationship.
    axes[0].scatter(
        sample["am_words"],
        sample["or_words"],
        alpha=0.25
    )

    axes[0].set_title("Word Count: Amharic vs Afaan Oromo")
    axes[0].set_xlabel("Amharic Word Count")
    axes[0].set_ylabel("Afaan Oromo Word Count")

    # Character count relationship.
    axes[1].scatter(
        sample["am_chars"],
        sample["or_chars"],
        alpha=0.25
    )

    axes[1].set_title("Character Count: Amharic vs Afaan Oromo")
    axes[1].set_xlabel("Amharic Character Count")
    axes[1].set_ylabel("Afaan Oromo Character Count")

    plt.tight_layout()

    output = REPORT_DIR / "2_parallel_sentence_relationship.png"

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output}")


# =============================================================================
# 7. CHART 3: LENGTH RATIO DISTRIBUTIONS
# =============================================================================

def plot_length_ratios(df):

    print("\nGenerating bilingual length ratio charts...")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    fig.suptitle(
        "Amharic-Afaan Oromo Sentence Length Ratios",
        fontsize=15,
        fontweight="bold"
    )

    char_ratios = df["char_ratio"].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    word_ratios = df["word_ratio"].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    # Use the 99th percentile for display limits.
    # This does not remove any rows from the dataset.
    char_limit = char_ratios.quantile(0.99)
    word_limit = word_ratios.quantile(0.99)

    axes[0].hist(
        char_ratios[char_ratios <= char_limit],
        bins=40
    )

    axes[0].axvline(
        char_ratios.mean(),
        linestyle="--",
        label=f"Mean: {char_ratios.mean():.2f}"
    )

    axes[0].set_title("Character Ratio Distribution")
    axes[0].set_xlabel("Oromo Characters / Amharic Characters")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    axes[1].hist(
        word_ratios[word_ratios <= word_limit],
        bins=40
    )

    axes[1].axvline(
        word_ratios.mean(),
        linestyle="--",
        label=f"Mean: {word_ratios.mean():.2f}"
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


# =============================================================================
# 8. DOMAIN-BASED SENTENCE STATISTICS
# =============================================================================

def calculate_domain_statistics(df):

    print("\nCalculating sentence statistics by domain...")

    domain_stats = (
        df.groupby("domain")
        .agg(
            sentence_pairs=("domain", "size"),

            amharic_avg_chars=("am_chars", "mean"),
            oromo_avg_chars=("or_chars", "mean"),

            amharic_avg_words=("am_words", "mean"),
            oromo_avg_words=("or_words", "mean"),

            amharic_max_chars=("am_chars", "max"),
            oromo_max_chars=("or_chars", "max"),

            amharic_max_words=("am_words", "max"),
            oromo_max_words=("or_words", "max")
        )
        .round(2)
        .reset_index()
        .sort_values("sentence_pairs", ascending=False)
    )

    output = REPORT_DIR / "eda_domain_statistics.csv"

    domain_stats.to_csv(
        output,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Saved: {output}")

    return domain_stats


# =============================================================================
# 9. SAVE TEXT REPORT
# =============================================================================

def save_eda_report(df, domain_stats):

    output = REPORT_DIR / "eda_analysis_report.txt"

    with open(output, "w", encoding="utf-8") as report:

        report.write("=" * 75 + "\n")
        report.write("BIDIRECTIONAL AMHARIC-AFAAN OROMO EDA REPORT\n")
        report.write("=" * 75 + "\n\n")

        report.write(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        )

        report.write(
            f"Total parallel pairs: {len(df):,}\n"
        )

        report.write(
            f"Number of domains: {df['domain'].nunique()}\n\n"
        )

        report.write("AMHARIC STATISTICS\n")
        report.write("-" * 50 + "\n")

        report.write(
            f"Average characters: {df['am_chars'].mean():.2f}\n"
        )

        report.write(
            f"Average words: {df['am_words'].mean():.2f}\n"
        )

        report.write(
            f"Maximum characters: {df['am_chars'].max()}\n"
        )

        report.write(
            f"Maximum words: {df['am_words'].max()}\n\n"
        )

        report.write("AFAAN OROMO STATISTICS\n")
        report.write("-" * 50 + "\n")

        report.write(
            f"Average characters: {df['or_chars'].mean():.2f}\n"
        )

        report.write(
            f"Average words: {df['or_words'].mean():.2f}\n"
        )

        report.write(
            f"Maximum characters: {df['or_chars'].max()}\n"
        )

        report.write(
            f"Maximum words: {df['or_words'].max()}\n\n"
        )

        report.write("LENGTH RATIOS\n")
        report.write("-" * 50 + "\n")

        report.write(
            f"Average character ratio: {df['char_ratio'].mean():.3f}\n"
        )

        report.write(
            f"Average word ratio: {df['word_ratio'].mean():.3f}\n\n"
        )

        report.write("DOMAIN STATISTICS\n")
        report.write("-" * 75 + "\n")

        report.write(domain_stats.to_string(index=False))

        report.write("\n\n")
        report.write("=" * 75 + "\n")
        report.write("END OF EDA REPORT\n")
        report.write("=" * 75)

    print(f"Saved: {output}")


# =============================================================================
# 10. MAIN EXECUTION
# =============================================================================

def main():

    print("\n" + "=" * 75)
    print("BIDIRECTIONAL AMHARIC <-> AFAAN OROMO")
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 75)

    # Load original parallel dataset.
    df = load_data()

    # Calculate bilingual metrics.
    df = calculate_metrics(df)

    # Print summary.
    print_summary(df)

    # Generate charts.
    plot_length_distributions(df)

    plot_parallel_relationship(df)

    plot_length_ratios(df)

    # Calculate domain statistics.
    domain_stats = calculate_domain_statistics(df)

    # Save report.
    save_eda_report(df, domain_stats)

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