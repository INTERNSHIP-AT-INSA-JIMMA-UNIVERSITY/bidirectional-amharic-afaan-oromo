"""
DOMAIN ANALYSIS
Bidirectional Amharic <-> Afaan Oromo Translation Project

Purpose:
    Analyze the existing classified parallel corpus.
    Preserve existing domain labels.
    Analyze both Amharic and Afaan Oromo.
    Generate charts, statistics, and a text report.

Input:
    data/processed/am_or_final_20domains_recovered.csv

Required columns:
    amharic, oromo, domain

Outputs:
    data/reports/domain_distribution.png
    data/reports/domain_characteristics.png
    data/reports/domain_statistics.csv
    data/reports/domain_analysis_report.txt
"""

from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORT_DIR = DATA_DIR / "reports"

INPUT_FILE = PROCESSED_DIR / "am_or_final_20domains_recovered.csv"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Required dataset columns
AMHARIC_COL = "amharic"
OROMO_COL = "oromo"
DOMAIN_COL = "domain"

# Chart configuration
plt.rcParams["figure.figsize"] = (14, 8)
plt.rcParams["font.size"] = 10


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():
    """Load the existing classified parallel corpus."""

    print("\n" + "=" * 75)
    print("LOADING BIDIRECTIONAL AMHARIC-AFAAN OROMO DATASET")
    print("=" * 75)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"\nDataset not found:\n{INPUT_FILE}\n"
            "Check that the CSV file is inside data/processed/."
        )

    df = pd.read_csv(INPUT_FILE, encoding="utf-8")

    print(f"\nDataset loaded successfully.")
    print(f"File: {INPUT_FILE}")
    print(f"Total parallel pairs: {len(df):,}")
    print(f"Columns: {df.columns.tolist()}")

    required_columns = [
        AMHARIC_COL,
        OROMO_COL,
        DOMAIN_COL
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {missing_columns}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    return df


# ============================================================
# 3. BASIC DATASET INFORMATION
# ============================================================

def analyze_basic_information(df):
    """Analyze the basic structure of the parallel corpus."""

    print("\n" + "=" * 75)
    print("BASIC DATASET INFORMATION")
    print("=" * 75)

    print(f"Total parallel pairs: {len(df):,}")

    print(f"\nAmharic unique sentences: "
          f"{df[AMHARIC_COL].nunique():,}")

    print(f"Afaan Oromo unique sentences: "
          f"{df[OROMO_COL].nunique():,}")

    print(f"Number of domain labels: "
          f"{df[DOMAIN_COL].nunique(dropna=True):,}")

    print("\nColumn information:")
    print(df[required_columns()].dtypes)

    print("\nFirst five records:")
    print(df[required_columns()].head().to_string(index=False))


def required_columns():
    return [AMHARIC_COL, OROMO_COL, DOMAIN_COL]


# ============================================================
# 4. DATA QUALITY ANALYSIS
# ============================================================

def analyze_data_quality(df):
    """Check missing values, empty text, and duplicate records."""

    print("\n" + "=" * 75)
    print("DATA QUALITY ANALYSIS")
    print("=" * 75)

    total_rows = len(df)

    missing_amharic = int(df[AMHARIC_COL].isna().sum())
    missing_oromo = int(df[OROMO_COL].isna().sum())
    missing_domain = int(df[DOMAIN_COL].isna().sum())

    empty_amharic = int(
        df[AMHARIC_COL]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )

    empty_oromo = int(
        df[OROMO_COL]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )

    duplicate_pairs = int(
        df.duplicated(
            subset=[AMHARIC_COL, OROMO_COL]
        ).sum()
    )

    duplicate_amharic = int(
        df.duplicated(subset=[AMHARIC_COL]).sum()
    )

    duplicate_oromo = int(
        df.duplicated(subset=[OROMO_COL]).sum()
    )

    quality = {
        "Total rows": total_rows,
        "Missing Amharic": missing_amharic,
        "Missing Afaan Oromo": missing_oromo,
        "Missing domain": missing_domain,
        "Empty Amharic": empty_amharic,
        "Empty Afaan Oromo": empty_oromo,
        "Duplicate parallel pairs": duplicate_pairs,
        "Duplicate Amharic sentences": duplicate_amharic,
        "Duplicate Afaan Oromo sentences": duplicate_oromo,
    }

    for name, value in quality.items():
        print(f"{name:35}: {value:,}")

    print("\nNote:")
    print(
        "Duplicate sentences are not automatically errors. "
        "They are reported for further inspection."
    )

    return quality


# ============================================================
# 5. DOMAIN DISTRIBUTION ANALYSIS
# ============================================================

def analyze_domains(df):
    """Analyze the existing domain labels without reclassification."""

    print("\n" + "=" * 75)
    print("DOMAIN DISTRIBUTION ANALYSIS")
    print("=" * 75)

    valid_domains = df[DOMAIN_COL].dropna()

    domain_counts = valid_domains.value_counts()

    domain_distribution = pd.DataFrame({
        "domain": domain_counts.index,
        "sentence_pairs": domain_counts.values
    })

    domain_distribution["percentage"] = (
        domain_distribution["sentence_pairs"]
        / domain_distribution["sentence_pairs"].sum()
    ) * 100

    print(f"\nActual number of domain labels: {len(domain_counts)}")

    print("\nDomain distribution:")

    for _, row in domain_distribution.iterrows():
        print(
            f"{row['domain']:40} "
            f"{int(row['sentence_pairs']):>10,} "
            f"({row['percentage']:>6.2f}%)"
        )

    print(
        "\nImportant: The script reports the actual number "
        "of labels found in the CSV."
    )

    return domain_counts, domain_distribution


# ============================================================
# 6. SENTENCE LENGTH ANALYSIS
# ============================================================

def calculate_sentence_statistics(df):
    """Calculate character and word counts for both languages."""

    print("\n" + "=" * 75)
    print("BILINGUAL SENTENCE LENGTH ANALYSIS")
    print("=" * 75)

    stats_df = df.copy()

    # Convert text columns to safe strings for analysis.
    amharic_text = stats_df[AMHARIC_COL].fillna("").astype(str)
    oromo_text = stats_df[OROMO_COL].fillna("").astype(str)

    stats_df["amharic_characters"] = amharic_text.str.len()
    stats_df["oromo_characters"] = oromo_text.str.len()

    stats_df["amharic_words"] = amharic_text.str.split().str.len()
    stats_df["oromo_words"] = oromo_text.str.split().str.len()

    statistics = {
        "Amharic average characters":
            stats_df["amharic_characters"].mean(),

        "Afaan Oromo average characters":
            stats_df["oromo_characters"].mean(),

        "Amharic average words":
            stats_df["amharic_words"].mean(),

        "Afaan Oromo average words":
            stats_df["oromo_words"].mean(),

        "Amharic maximum characters":
            stats_df["amharic_characters"].max(),

        "Afaan Oromo maximum characters":
            stats_df["oromo_characters"].max(),

        "Amharic maximum words":
            stats_df["amharic_words"].max(),

        "Afaan Oromo maximum words":
            stats_df["oromo_words"].max(),
    }

    for name, value in statistics.items():
        print(f"{name:40}: {value:,.2f}")

    return stats_df, statistics


# ============================================================
# 7. DOMAIN CHARACTERISTICS
# ============================================================

def analyze_domain_characteristics(stats_df):
    """Compare both languages across the existing domains."""

    domain_stats = (
        stats_df.groupby(DOMAIN_COL)
        .agg(
            sentence_pairs=(AMHARIC_COL, "size"),

            amharic_avg_characters=(
                "amharic_characters", "mean"
            ),

            oromo_avg_characters=(
                "oromo_characters", "mean"
            ),

            amharic_avg_words=(
                "amharic_words", "mean"
            ),

            oromo_avg_words=(
                "oromo_words", "mean"
            )
        )
        .sort_values("sentence_pairs", ascending=False)
        .reset_index()
    )

    domain_stats = domain_stats.rename(
        columns={DOMAIN_COL: "domain"}
    )

    output_path = REPORT_DIR / "domain_statistics.csv"

    domain_stats.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDomain characteristics:")
    print(domain_stats.to_string(index=False, float_format="%.2f"))

    print(f"\nSaved domain statistics: {output_path}")

    return domain_stats


# ============================================================
# 8. DOMAIN DISTRIBUTION VISUALIZATION
# ============================================================

def plot_domain_distribution(domain_distribution):
    """Create domain distribution charts."""

    print("\nGenerating domain distribution chart...")

    plot_df = domain_distribution.sort_values(
        "sentence_pairs",
        ascending=True
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(19, max(8, len(plot_df) * 0.45))
    )

    # Horizontal bar chart
    axes[0].barh(
        plot_df["domain"],
        plot_df["sentence_pairs"]
    )

    axes[0].set_title(
        "Parallel Sentence Pairs by Domain"
    )

    axes[0].set_xlabel("Number of Parallel Pairs")
    axes[0].set_ylabel("Domain")
    axes[0].grid(axis="x", alpha=0.3)

    # Pie chart
    axes[1].pie(
        domain_distribution["sentence_pairs"],
        labels=None,
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.8
    )

    axes[1].set_title("Domain Percentage Distribution")

    axes[1].legend(
        domain_distribution["domain"],
        loc="center left",
        bbox_to_anchor=(1, 0.5),
        fontsize=8
    )

    plt.tight_layout()

    output_path = REPORT_DIR / "domain_distribution.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {output_path}")


# ============================================================
# 9. DOMAIN CHARACTERISTICS VISUALIZATION
# ============================================================

def plot_domain_characteristics(domain_stats):
    """Compare Amharic and Afaan Oromo sentence characteristics."""

    print("\nGenerating domain characteristics chart...")

    plot_df = domain_stats.sort_values(
        "sentence_pairs",
        ascending=True
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(18, max(11, len(plot_df) * 0.65))
    )

    # Average characters
    axes[0, 0].barh(
        plot_df["domain"],
        plot_df["amharic_avg_characters"],
        label="Amharic"
    )

    axes[0, 0].set_title(
        "Average Amharic Characters by Domain"
    )
    axes[0, 0].set_xlabel("Average Characters")

    axes[0, 1].barh(
        plot_df["domain"],
        plot_df["oromo_avg_characters"],
        label="Afaan Oromo"
    )

    axes[0, 1].set_title(
        "Average Afaan Oromo Characters by Domain"
    )
    axes[0, 1].set_xlabel("Average Characters")

    # Average words
    axes[1, 0].barh(
        plot_df["domain"],
        plot_df["amharic_avg_words"],
        label="Amharic"
    )

    axes[1, 0].set_title(
        "Average Amharic Words by Domain"
    )
    axes[1, 0].set_xlabel("Average Words")

    axes[1, 1].barh(
        plot_df["domain"],
        plot_df["oromo_avg_words"],
        label="Afaan Oromo"
    )

    axes[1, 1].set_title(
        "Average Afaan Oromo Words by Domain"
    )
    axes[1, 1].set_xlabel("Average Words")

    for ax in axes.flat:
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()

    output_path = REPORT_DIR / "domain_characteristics.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {output_path}")


# ============================================================
# 10. GENERATE FINAL ANALYSIS REPORT
# ============================================================

def generate_report(
    df,
    quality,
    domain_distribution,
    language_statistics,
    domain_stats
):
    """Generate a complete text report."""

    report_path = REPORT_DIR / "domain_analysis_report.txt"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as report:

        report.write("=" * 80 + "\n")
        report.write(
            "BIDIRECTIONAL AMHARIC-AFAAN OROMO DATASET ANALYSIS\n"
        )
        report.write("=" * 80 + "\n\n")

        report.write(
            f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}\n"
        )

        report.write(
            f"Total parallel pairs: {len(df):,}\n"
        )

        report.write(
            f"Actual domain labels: "
            f"{domain_distribution['domain'].nunique()}\n\n"
        )

        # Data quality
        report.write("=" * 80 + "\n")
        report.write("DATA QUALITY SUMMARY\n")
        report.write("=" * 80 + "\n")

        for name, value in quality.items():
            report.write(f"{name:40}: {value:,}\n")

        # Domain distribution
        report.write("\n" + "=" * 80 + "\n")
        report.write("DOMAIN DISTRIBUTION\n")
        report.write("=" * 80 + "\n")

        for _, row in domain_distribution.iterrows():
            report.write(
                f"{row['domain']:40} "
                f"{int(row['sentence_pairs']):>10,} "
                f"({row['percentage']:.2f}%)\n"
            )

        # Language statistics
        report.write("\n" + "=" * 80 + "\n")
        report.write("LANGUAGE STATISTICS\n")
        report.write("=" * 80 + "\n")

        for name, value in language_statistics.items():
            report.write(f"{name:40}: {value:,.2f}\n")

        # Domain characteristics
        report.write("\n" + "=" * 80 + "\n")
        report.write("DOMAIN CHARACTERISTICS\n")
        report.write("=" * 80 + "\n\n")

        report.write(
            domain_stats.to_string(
                index=False,
                float_format="%.2f"
            )
        )

        report.write("\n\n" + "=" * 80 + "\n")
        report.write("END OF REPORT\n")
        report.write("=" * 80 + "\n")

    print(f"\nSaved final report: {report_path}")


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 75)
    print("BIDIRECTIONAL AMHARIC <-> AFAAN OROMO")
    print("DATASET DOMAIN ANALYSIS")
    print("=" * 75)

    # Step 1: Load existing classified dataset
    df = load_dataset()

    # Step 2: Basic information
    analyze_basic_information(df)

    # Step 3: Data quality
    quality = analyze_data_quality(df)

    # Step 4: Existing domain distribution
    domain_counts, domain_distribution = analyze_domains(df)

    # Step 5: Sentence length statistics
    stats_df, language_statistics = (
        calculate_sentence_statistics(df)
    )

    # Step 6: Domain characteristics
    domain_stats = analyze_domain_characteristics(stats_df)

    # Step 7: Distribution chart
    plot_domain_distribution(domain_distribution)

    # Step 8: Language characteristics chart
    plot_domain_characteristics(domain_stats)

    # Step 9: Final report
    generate_report(
        df,
        quality,
        domain_distribution,
        language_statistics,
        domain_stats
    )

    print("\n" + "=" * 75)
    print("DOMAIN ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print("\nGenerated files:")
    print(f"Reports folder: {REPORT_DIR}")
    print("1. domain_distribution.png")
    print("2. domain_characteristics.png")
    print("3. domain_statistics.csv")
    print("4. domain_analysis_report.txt")

    print("\nOriginal dataset was not modified.")


if __name__ == "__main__":
    main()