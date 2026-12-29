
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from scipy.spatial.distance import jensenshannon


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
REPORT_DIR = PROJECT_ROOT / "data" / "reports" / "split_analysis"

TRAIN_FILE = SPLIT_DIR / "train.csv"
VALID_FILE = SPLIT_DIR / "valid.csv"
TEST_FILE = SPLIT_DIR / "test.csv"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "Train": TRAIN_FILE,
    "Validation": VALID_FILE,
    "Test": TEST_FILE,
}

DOMAIN_COLUMN = "domain"


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_split(name: str, file_path: Path) -> pd.DataFrame:

    if not file_path.exists():
        raise FileNotFoundError(
            f"{name} file not found: {file_path}"
        )

    df = pd.read_csv(file_path, encoding="utf-8")

    required_columns = {
        "amharic",
        "oromo",
        DOMAIN_COLUMN,
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{name} is missing columns: {sorted(missing_columns)}"
        )

    df = df.copy()

    df[DOMAIN_COLUMN] = (
        df[DOMAIN_COLUMN]
        .astype("string")
        .str.strip()
    )

    df = df.dropna(subset=[DOMAIN_COLUMN])

    df = df[
        df[DOMAIN_COLUMN].ne("")
    ]

    print(
        f"{name}: {len(df):,} valid parallel pairs loaded"
    )

    return df


def load_all_splits() -> dict[str, pd.DataFrame]:

    return {
        name: load_split(name, path)
        for name, path in SPLITS.items()
    }


# ============================================================
# DOMAIN DISTRIBUTION
# ============================================================

def calculate_domain_distribution(
    datasets: dict[str, pd.DataFrame]
) -> pd.DataFrame:

    all_domains = sorted(
        set().union(
            *[
                set(df[DOMAIN_COLUMN].unique())
                for df in datasets.values()
            ]
        )
    )

    results = {}

    for name, df in datasets.items():

        counts = (
            df[DOMAIN_COLUMN]
            .value_counts()
            .reindex(all_domains, fill_value=0)
        )

        percentages = (
            counts / counts.sum() * 100
        )

        results[f"{name}_count"] = counts
        results[f"{name}_percentage"] = percentages

    distribution = pd.DataFrame(results)

    distribution.index.name = "Domain"

    return distribution


# ============================================================
# SPLIT SIZE ANALYSIS
# ============================================================

def calculate_split_sizes(
    datasets: dict[str, pd.DataFrame]
) -> pd.DataFrame:

    total = sum(len(df) for df in datasets.values())

    rows = []

    for name, df in datasets.items():

        count = len(df)

        rows.append({
            "Split": name,
            "Sentence_Pairs": count,
            "Percentage": (
                count / total * 100 if total else 0
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# CHI-SQUARE TEST AND CRAMER'S V
# ============================================================

def calculate_chi_square(
    datasets: dict[str, pd.DataFrame]
) -> dict:

    contingency_table = pd.crosstab(
        pd.concat(
            [
                pd.DataFrame({
                    "Split": name,
                    DOMAIN_COLUMN: df[DOMAIN_COLUMN],
                })
                for name, df in datasets.items()
            ],
            ignore_index=True,
        )["Split"],
        pd.concat(
            [
                df[DOMAIN_COLUMN]
                for df in datasets.values()
            ],
            ignore_index=True,
        ),
    )

    chi2, p_value, dof, expected = chi2_contingency(
        contingency_table
    )

    n = contingency_table.to_numpy().sum()

    rows, columns = contingency_table.shape

    denominator = min(rows - 1, columns - 1)

    cramers_v = (
        np.sqrt(chi2 / (n * denominator))
        if denominator > 0 and n > 0
        else 0.0
    )

    expected_minimum = float(expected.min())

    return {
        "chi_square": float(chi2),
        "p_value": float(p_value),
        "degrees_of_freedom": int(dof),
        "cramers_v": float(cramers_v),
        "minimum_expected_frequency": expected_minimum,
        "contingency_table": contingency_table,
    }


# ============================================================
# JENSEN-SHANNON DISTANCE
# ============================================================

def calculate_js_distances(
    distribution: pd.DataFrame
) -> pd.DataFrame:

    split_names = ["Train", "Validation", "Test"]

    result = pd.DataFrame(
        index=split_names,
        columns=split_names,
        dtype=float,
    )

    for first in split_names:

        for second in split_names:

            first_values = distribution[
                f"{first}_count"
            ].to_numpy(dtype=float)

            second_values = distribution[
                f"{second}_count"
            ].to_numpy(dtype=float)

            first_values /= first_values.sum()
            second_values /= second_values.sum()

            distance = jensenshannon(
                first_values,
                second_values,
                base=2,
            )

            result.loc[first, second] = distance

    return result


# ============================================================
# VISUALIZATION
# ============================================================

def plot_domain_distribution(
    distribution: pd.DataFrame
) -> None:

    percentages = distribution[
        [
            "Train_percentage",
            "Validation_percentage",
            "Test_percentage",
        ]
    ]

    percentages.columns = [
        "Train",
        "Validation",
        "Test",
    ]

    ax = percentages.plot(
        kind="bar",
        figsize=(15, 7),
        width=0.8,
    )

    ax.set_title(
        "Domain Distribution Across Dataset Splits"
    )

    ax.set_xlabel("Domain")
    ax.set_ylabel("Percentage (%)")

    ax.legend(title="Dataset Split")

    plt.xticks(rotation=65, ha="right")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "domain_distribution_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_split_sizes(
    split_sizes: pd.DataFrame
) -> None:

    plt.figure(figsize=(8, 6))

    plt.bar(
        split_sizes["Split"],
        split_sizes["Percentage"],
    )

    plt.title("Dataset Split Size Distribution")
    plt.xlabel("Dataset Split")
    plt.ylabel("Percentage (%)")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "split_size_distribution.png",
        dpi=300,
    )

    plt.close()


def plot_js_heatmap(
    js_matrix: pd.DataFrame
) -> None:

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(
        js_matrix.to_numpy(dtype=float),
        vmin=0,
        vmax=1,
    )

    ax.set_xticks(range(len(js_matrix.columns)))
    ax.set_yticks(range(len(js_matrix.index)))

    ax.set_xticklabels(js_matrix.columns)
    ax.set_yticklabels(js_matrix.index)

    for i in range(len(js_matrix.index)):
        for j in range(len(js_matrix.columns)):

            ax.text(
                j,
                i,
                f"{js_matrix.iloc[i, j]:.4f}",
                ha="center",
                va="center",
            )

    ax.set_title("Jensen-Shannon Distance Between Splits")

    fig.colorbar(image, ax=ax, label="JS Distance")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "js_distance_heatmap.png",
        dpi=300,
    )

    plt.close()


# ============================================================
# REPORT GENERATION
# ============================================================

def generate_report(
    datasets: dict[str, pd.DataFrame],
    distribution: pd.DataFrame,
    split_sizes: pd.DataFrame,
    chi_results: dict,
    js_matrix: pd.DataFrame,
) -> None:

    report = {
        "project": "Amharic-Afaan Oromo Bidirectional Translation",
        "analysis": "Domain distribution across original parallel-pair splits",
        "total_pairs": int(
            sum(len(df) for df in datasets.values())
        ),
        "split_sizes": split_sizes.to_dict(
            orient="records"
        ),
        "chi_square": {
            key: value
            for key, value in chi_results.items()
            if key != "contingency_table"
        },
        "jensen_shannon_distances": (
            js_matrix.to_dict()
        ),
        "domain_distribution": distribution.to_dict(),
    }

    report_path = REPORT_DIR / "tvt_domain_analysis.json"

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nREPORT SUMMARY")
    print("=" * 60)

    print(f"Total pairs: {report['total_pairs']:,}")

    print("\nSplit sizes:")
    print(split_sizes.to_string(index=False))

    print("\nChi-square test:")
    print(
        f"Chi-square: {chi_results['chi_square']:.4f}"
    )
    print(
        f"P-value: {chi_results['p_value']:.6f}"
    )
    print(
        f"Cramer's V: {chi_results['cramers_v']:.4f}"
    )
    print(
        "Minimum expected frequency: "
        f"{chi_results['minimum_expected_frequency']:.4f}"
    )

    print("\nJensen-Shannon distances:")
    print(js_matrix.round(4).to_string())

    print("\nDomain distribution:")
    print(distribution.round(3).to_string())

    print("\nSaved reports to:")
    print(REPORT_DIR)


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 60)
    print("BIDIRECTIONAL DATASET SPLIT DOMAIN ANALYSIS")
    print("=" * 60)

    datasets = load_all_splits()

    distribution = calculate_domain_distribution(
        datasets
    )

    split_sizes = calculate_split_sizes(
        datasets
    )

    chi_results = calculate_chi_square(
        datasets
    )

    js_matrix = calculate_js_distances(
        distribution
    )

    distribution.to_csv(
        REPORT_DIR / "domain_distribution_comparison.csv",
        encoding="utf-8-sig",
    )

    split_sizes.to_csv(
        REPORT_DIR / "split_size_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    js_matrix.to_csv(
        REPORT_DIR / "js_distance_matrix.csv",
        encoding="utf-8-sig",
    )

    plot_domain_distribution(distribution)
    plot_split_sizes(split_sizes)
    plot_js_heatmap(js_matrix)

    generate_report(
        datasets,
        distribution,
        split_sizes,
        chi_results,
        js_matrix,
    )

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
