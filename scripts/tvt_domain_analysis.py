
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from scipy.spatial.distance import jensenshannon


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
REPORT_DIR = PROJECT_ROOT / "data" / "reports" / "split_analysis"

TRAIN_FILE = SPLIT_DIR / "train.csv"
VALID_FILE = SPLIT_DIR / "valid.csv"
TEST_FILE = SPLIT_DIR / "test.csv"

ANNOTATION_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "domain_annotation_template.csv"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "Train": TRAIN_FILE,
    "Validation": VALID_FILE,
    "Test": TEST_FILE,
}

DOMAIN_COLUMN = "domain"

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


# ============================================================
# 2. LOAD AND VALIDATE SPLITS
# ============================================================

def load_split(name: str, file_path: Path) -> pd.DataFrame:

    if not file_path.exists():
        raise FileNotFoundError(
            f"{name} file not found: {file_path}"
        )

    df = pd.read_csv(file_path, encoding="utf-8")

    required = {
        "amharic",
        "oromo",
        DOMAIN_COLUMN,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} is missing columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError(f"{name} split is empty.")

    if df[["amharic", "oromo"]].isna().any().any():
        raise ValueError(
            f"{name} contains missing Amharic or Oromo text."
        )

    df = df.copy()

    df[DOMAIN_COLUMN] = (
        df[DOMAIN_COLUMN]
        .astype("string")
        .str.strip()
    )

    invalid = (
        df[DOMAIN_COLUMN].isna()
        | df[DOMAIN_COLUMN].eq("")
        | ~df[DOMAIN_COLUMN].isin(DOMAINS)
    )

    if invalid.any():
        examples = (
            df.loc[invalid, DOMAIN_COLUMN]
            .value_counts(dropna=False)
            .head(10)
            .to_dict()
        )

        raise ValueError(
            f"{name} has {int(invalid.sum()):,} invalid domain "
            f"labels. Examples: {examples}"
        )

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
# 3. DOMAIN DISTRIBUTION
# ============================================================

def calculate_domain_distribution(
    datasets: dict[str, pd.DataFrame],
) -> pd.DataFrame:

    results = {}

    for name, df in datasets.items():

        counts = (
            df[DOMAIN_COLUMN]
            .value_counts()
            .reindex(DOMAINS, fill_value=0)
        )

        percentages = (
            counts / len(df) * 100
        )

        results[f"{name}_count"] = counts
        results[f"{name}_percentage"] = percentages

    distribution = pd.DataFrame(results)
    distribution.index.name = "Domain"

    return distribution


# ============================================================
# 4. SPLIT SIZE ANALYSIS
# ============================================================

def calculate_split_sizes(
    datasets: dict[str, pd.DataFrame],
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
# 5. CHI-SQUARE TEST AND CRAMER'S V
# ============================================================

def calculate_chi_square(
    datasets: dict[str, pd.DataFrame],
) -> dict:

    combined = pd.concat(
        [
            pd.DataFrame({
                "Split": name,
                DOMAIN_COLUMN: df[DOMAIN_COLUMN].to_numpy(),
            })
            for name, df in datasets.items()
        ],
        ignore_index=True,
    )

    contingency_table = pd.crosstab(
        combined["Split"],
        combined[DOMAIN_COLUMN],
    )

    # Remove domains absent from every split for statistical testing.
    contingency_table = contingency_table.loc[
        :, contingency_table.sum(axis=0) > 0
    ]

    if contingency_table.shape[0] < 2:
        raise ValueError(
            "At least two non-empty splits are required."
        )

    if contingency_table.shape[1] < 2:
        raise ValueError(
            "At least two represented domains are required "
            "for the chi-square test."
        )

    chi2, p_value, dof, expected = chi2_contingency(
        contingency_table
    )

    n = int(contingency_table.to_numpy().sum())

    rows, columns = contingency_table.shape
    denominator = min(rows - 1, columns - 1)

    cramers_v = (
        np.sqrt(chi2 / (n * denominator))
        if denominator > 0 and n > 0
        else 0.0
    )

    return {
        "chi_square": float(chi2),
        "p_value": float(p_value),
        "degrees_of_freedom": int(dof),
        "cramers_v": float(cramers_v),
        "minimum_expected_frequency": float(expected.min()),
        "contingency_table": contingency_table,
    }


# ============================================================
# 6. JENSEN-SHANNON DISTANCE
# ============================================================

def calculate_js_distances(
    distribution: pd.DataFrame,
) -> pd.DataFrame:

    split_names = [
        "Train",
        "Validation",
        "Test",
    ]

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

            first_total = first_values.sum()
            second_total = second_values.sum()

            if first_total == 0 or second_total == 0:
                distance = np.nan
            else:
                first_values /= first_total
                second_values /= second_total

                distance = jensenshannon(
                    first_values,
                    second_values,
                    base=2,
                )

            result.loc[first, second] = distance

    return result


# ============================================================
# 7. ANNOTATION REVIEW SUMMARY
# ============================================================

def load_annotation_review_summary() -> dict | None:

    if not ANNOTATION_FILE.exists():
        print(
            "\nAnnotation template not found. "
            "Review statistics will not be included."
        )
        return None

    annotation = pd.read_csv(
        ANNOTATION_FILE,
        encoding="utf-8",
    )

    if DOMAIN_COLUMN not in annotation.columns:
        print(
            "\nAnnotation template has no domain column. "
            "Review statistics will not be included."
        )
        return None

    summary = {
        "total_rows": int(len(annotation)),
        "valid_domain_rows": int(
            annotation[DOMAIN_COLUMN]
            .isin(DOMAINS)
            .sum()
        ),
        "domain_counts": (
            annotation[DOMAIN_COLUMN]
            .value_counts()
            .reindex(DOMAINS, fill_value=0)
            .to_dict()
        ),
    }

    if "review_status" in annotation.columns:

        summary["review_status_counts"] = (
            annotation["review_status"]
            .fillna("missing")
            .value_counts()
            .to_dict()
        )

    if "domain_source" in annotation.columns:

        summary["domain_source_counts"] = (
            annotation["domain_source"]
            .fillna("missing")
            .value_counts()
            .to_dict()
        )

    if "matched_evidence" in annotation.columns:

        summary["rows_without_keyword_evidence"] = int(
            annotation["matched_evidence"]
            .fillna("")
            .astype(str)
            .str.strip()
            .eq("")
            .sum()
        )

    return summary


# ============================================================
# 8. VISUALIZATIONS
# ============================================================

def plot_domain_distribution(
    distribution: pd.DataFrame,
) -> None:

    percentages = distribution[
        [
            "Train_percentage",
            "Validation_percentage",
            "Test_percentage",
        ]
    ].copy()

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

    plt.xticks(rotation=55, ha="right")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "domain_distribution_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_split_sizes(
    split_sizes: pd.DataFrame,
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
        bbox_inches="tight",
    )

    plt.close()


def plot_js_heatmap(
    js_matrix: pd.DataFrame,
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

            value = js_matrix.iloc[i, j]

            label = (
                f"{value:.4f}"
                if pd.notna(value)
                else "N/A"
            )

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
            )

    ax.set_title(
        "Jensen-Shannon Distance Between Splits"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="JS Distance",
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "js_distance_heatmap.png",
        dpi=300,
    )

    plt.close()


# ============================================================
# 9. REPORT GENERATION
# ============================================================

def generate_report(
    datasets: dict[str, pd.DataFrame],
    distribution: pd.DataFrame,
    split_sizes: pd.DataFrame,
    chi_results: dict,
    js_matrix: pd.DataFrame,
    annotation_summary: dict | None,
) -> None:

    total_pairs = sum(
        len(df) for df in datasets.values()
    )

    report = {
        "project": (
            "Amharic-Afaan Oromo Bidirectional Translation"
        ),
        "analysis": (
            "Domain distribution across existing dataset splits"
        ),
        "total_pairs": int(total_pairs),
        "split_sizes": split_sizes.to_dict(
            orient="records"
        ),
        "chi_square": {
            key: value
            for key, value in chi_results.items()
            if key != "contingency_table"
        },
        "chi_square_contingency_table": (
            chi_results["contingency_table"].to_dict()
        ),
        "jensen_shannon_distances": (
            js_matrix.to_dict()
        ),
        "domain_distribution": distribution.to_dict(),
        "annotation_review_summary": annotation_summary,
        "interpretation_notes": [
            (
                "Chi-square tests whether domain distribution "
                "is independent of split membership."
            ),
            (
                "Cramer's V describes the strength of association; "
                "it does not measure classification accuracy."
            ),
            (
                "Jensen-Shannon distance measures differences "
                "between split domain distributions."
            ),
            (
                "Balanced distributions do not prove that "
                "the domain labels are semantically correct."
            ),
            (
                "The domain labels originate from a keyword-based "
                "heuristic and require appropriate review."
            ),
        ],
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
            default=str,
        )

    print("\n" + "=" * 60)
    print("TRAIN / VALIDATION / TEST DOMAIN ANALYSIS")
    print("=" * 60)

    print(f"\nTotal parallel pairs: {total_pairs:,}")

    print("\nSplit sizes:")
    print(split_sizes.to_string(index=False))

    print("\nChi-square test:")
    print(
        f"Chi-square: "
        f"{chi_results['chi_square']:.4f}"
    )
    print(
        f"P-value: "
        f"{chi_results['p_value']:.8g}"
    )
    print(
        f"Degrees of freedom: "
        f"{chi_results['degrees_of_freedom']}"
    )
    print(
        f"Cramer's V: "
        f"{chi_results['cramers_v']:.4f}"
    )
    print(
        "Minimum expected frequency: "
        f"{chi_results['minimum_expected_frequency']:.4f}"
    )

    print("\nJensen-Shannon distances:")
    print(js_matrix.round(4).to_string())

    print("\nDomain distribution:")
    print(distribution.round(3).to_string())

    if annotation_summary is not None:

        print("\nAnnotation review summary:")
        print(
            f"Annotation rows: "
            f"{annotation_summary['total_rows']:,}"
        )
        print(
            f"Valid domain rows: "
            f"{annotation_summary['valid_domain_rows']:,}"
        )

        if "review_status_counts" in annotation_summary:
            print(
                "Review status counts:"
            )
            for status, count in (
                annotation_summary["review_status_counts"].items()
            ):
                print(f"  {status}: {count:,}")

        if "rows_without_keyword_evidence" in annotation_summary:
            print(
                "Rows without keyword evidence: "
                f"{annotation_summary['rows_without_keyword_evidence']:,}"
            )

    print("\nSaved reports to:")
    print(REPORT_DIR)


# ============================================================
# 10. MAIN
# ============================================================

def main() -> None:

    print("=" * 60)
    print("BIDIRECTIONAL DATASET SPLIT DOMAIN ANALYSIS")
    print("=" * 60)

    datasets = load_all_splits()

    total_pairs = sum(
        len(df) for df in datasets.values()
    )

    print(f"\nTotal split pairs: {total_pairs:,}")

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

    annotation_summary = (
        load_annotation_review_summary()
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

    chi_results["contingency_table"].to_csv(
        REPORT_DIR / "domain_split_contingency_table.csv",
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
        annotation_summary,
    )

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
