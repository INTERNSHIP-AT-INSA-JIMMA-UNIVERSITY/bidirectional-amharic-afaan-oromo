
"""
===============================================================================
TRAINING LOSS VISUALIZATION
BIDIRECTIONAL AMHARIC <-> AFAAN OROMO TRANSFORMER
===============================================================================

Reads:
    checkpoints/bidirectional/training_history.csv

Saves:
    data/reports/training/

Required CSV columns:
    epoch
    train_loss
    valid_loss

Optional directional columns:
    train_loss_am_to_om
    valid_loss_am_to_om
    train_loss_om_to_am
    valid_loss_om_to_am

The held-out test set is NOT used for epoch monitoring or checkpoint selection.
===============================================================================
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# 1. PATHS
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

CHECKPOINTS_DIR = PROJECT_ROOT / "evaluation" / "second_80" / "metrics"
HISTORY_CSV = CHECKPOINTS_DIR / "training_history.csv"

REPORT_DIR = PROJECT_ROOT / "data" / "reports" / "training_second_80"


# =============================================================================
# 2. LOAD AND VALIDATE TRAINING HISTORY
# =============================================================================

def load_training_history() -> pd.DataFrame:

    print("\n" + "=" * 75)
    print("BIDIRECTIONAL TRANSFORMER TRAINING HISTORY")
    print("=" * 75)

    if not HISTORY_CSV.exists():
        raise FileNotFoundError(
            f"\nTraining history not found:\n{HISTORY_CSV}\n\n"
            "The training script must first generate training_history.csv."
        )

    df = pd.read_csv(HISTORY_CSV)

    if df.empty:
        raise ValueError("The training history CSV is empty.")

    required_columns = [
        "epoch",
        "train_loss",
        "valid_loss",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Convert required columns to numeric.
    for column in required_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # Remove rows with missing required values.
    original_count = len(df)

    df = df.dropna(
        subset=required_columns
    ).copy()

    skipped_count = original_count - len(df)

    if skipped_count:
        print(
            f"Warning: skipped {skipped_count} rows "
            "with missing or invalid required values."
        )

    if df.empty:
        raise ValueError(
            "No valid training history records were found."
        )

    # Reject infinite values.
    required_values = df[required_columns].to_numpy(dtype=float)

    if not np.isfinite(required_values).all():
        raise ValueError(
            "Infinite values were found in the required training columns."
        )

    # Epochs must be positive integers.
    if (df["epoch"] <= 0).any():
        raise ValueError("Epoch numbers must be positive.")

    if not np.equal(
        df["epoch"],
        np.floor(df["epoch"]),
    ).all():
        raise ValueError(
            "Epoch numbers must be integers."
        )

    df["epoch"] = df["epoch"].astype(int)

    # Loss values must be non-negative.
    if (df[["train_loss", "valid_loss"]] < 0).any().any():
        raise ValueError(
            "Negative training or validation loss values were found."
        )

    # Sort epochs before plotting and reporting.
    df = df.sort_values("epoch").reset_index(drop=True)

    if df["epoch"].duplicated().any():
        raise ValueError(
            "Duplicate epoch numbers found in training_history.csv."
        )

    # Validate optional directional loss columns.
    directional_columns = [
        "train_loss_am_to_om",
        "valid_loss_am_to_om",
        "train_loss_om_to_am",
        "valid_loss_om_to_am",
    ]

    for column in directional_columns:

        if column not in df.columns:
            continue

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        values = df[column].dropna().to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Infinite values found in optional column: {column}"
            )

        if (values < 0).any():
            raise ValueError(
                f"Negative loss values found in column: {column}"
            )

    print(f"\nTraining records loaded: {len(df)}")
    print(f"Skipped invalid records: {skipped_count}")
    print(f"First recorded epoch: {df['epoch'].min()}")
    print(f"Last recorded epoch: {df['epoch'].max()}")

    print("\nAvailable columns:")
    for column in df.columns:
        print(f"  - {column}")

    return df


# =============================================================================
# 3. FIND BEST VALIDATION EPOCH
# =============================================================================

def find_best_validation_epoch(
    df: pd.DataFrame,
) -> tuple[int, float]:

    best_idx = df["valid_loss"].idxmin()

    best_epoch = int(df.loc[best_idx, "epoch"])
    best_loss = float(df.loc[best_idx, "valid_loss"])

    print("\nBEST VALIDATION RESULT")
    print("-" * 50)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_loss:.6f}")

    return best_epoch, best_loss


# =============================================================================
# 4. PLOT OVERALL TRAINING AND VALIDATION LOSS
# =============================================================================

def plot_overall_loss(
    df: pd.DataFrame,
    best_epoch: int,
    best_loss: float,
) -> None:

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        df["epoch"],
        df["train_loss"],
        label="Training loss",
        linewidth=2,
        marker="o",
        markersize=4,
    )

    ax.plot(
        df["epoch"],
        df["valid_loss"],
        label="Validation loss",
        linewidth=2,
        linestyle="--",
        marker="s",
        markersize=4,
    )

    ax.scatter(
        best_epoch,
        best_loss,
        s=100,
        zorder=5,
        label=f"Best validation epoch: {best_epoch}",
    )

    ax.annotate(
        f"Epoch {best_epoch}\nLoss: {best_loss:.4f}",
        xy=(best_epoch, best_loss),
        xytext=(12, 12),
        textcoords="offset points",
    )

    ax.set_title(
        "Bidirectional Transformer Training and Validation Loss"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")

    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()

    output = REPORT_DIR / "bidirectional_training_validation_loss.png"

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"\nSaved overall loss chart: {output}")


# =============================================================================
# 5. PLOT DIRECTION-SPECIFIC LOSSES
# =============================================================================

def plot_directional_loss(
    df: pd.DataFrame,
) -> None:

    directions = [
        (
            "train_loss_am_to_om",
            "valid_loss_am_to_om",
            "Amharic to Afaan Oromo",
        ),
        (
            "train_loss_om_to_am",
            "valid_loss_om_to_am",
            "Afaan Oromo to Amharic",
        ),
    ]

    available = []

    for train_col, valid_col, title in directions:

        if train_col in df.columns and valid_col in df.columns:
            available.append(
                (train_col, valid_col, title)
            )

        elif train_col in df.columns or valid_col in df.columns:
            print(
                f"\nIncomplete directional data for {title}. "
                "Both training and validation columns are required."
            )

    if not available:
        print(
            "\nDirectional loss columns are not available."
            "\nOnly the overall loss chart will be generated."
        )
        return

    fig, axes = plt.subplots(
        len(available),
        1,
        figsize=(10, 5 * len(available)),
        squeeze=False,
    )

    for index, (train_col, valid_col, title) in enumerate(available):

        ax = axes[index, 0]

        train_values = df[train_col]
        valid_values = df[valid_col]

        ax.plot(
            df["epoch"],
            train_values,
            label="Training loss",
            linewidth=2,
            marker="o",
        )

        ax.plot(
            df["epoch"],
            valid_values,
            label="Validation loss",
            linewidth=2,
            linestyle="--",
            marker="s",
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")

        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(
        "Direction-Specific Training and Validation Loss",
        fontsize=14,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    output = REPORT_DIR / "directional_training_validation_loss.png"

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved directional loss chart: {output}")


# =============================================================================
# 6. SAVE TRAINING SUMMARY
# =============================================================================

def save_training_summary(
    df: pd.DataFrame,
    best_epoch: int,
    best_loss: float,
) -> None:

    output = REPORT_DIR / "training_loss_summary.txt"

    final_record = df.iloc[-1]

    with open(output, "w", encoding="utf-8") as report:

        report.write("=" * 70 + "\n")
        report.write("BIDIRECTIONAL TRANSFORMER TRAINING SUMMARY\n")
        report.write("=" * 70 + "\n\n")

        report.write(
            f"Training epochs recorded: {len(df)}\n"
        )

        report.write(
            f"First recorded epoch: {df['epoch'].min()}\n"
        )

        report.write(
            f"Last recorded epoch: {df['epoch'].max()}\n\n"
        )

        report.write(
            f"Best validation epoch: {best_epoch}\n"
        )

        report.write(
            f"Best validation loss: {best_loss:.6f}\n\n"
        )

        report.write(
            f"Final recorded training loss: "
            f"{final_record['train_loss']:.6f}\n"
        )

        report.write(
            f"Final recorded validation loss: "
            f"{final_record['valid_loss']:.6f}\n\n"
        )

        report.write(
            "The held-out test set is not included in this "
            "training report.\n"
        )

        report.write(
            "The best epoch is selected using validation loss only.\n"
        )

        report.write(
            "This report describes recorded history; it does not "
            "independently verify that the final epoch completed.\n"
        )

    print(f"Saved training summary: {output}")


# =============================================================================
# 7. MAIN
# =============================================================================

def main() -> None:

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_training_history()

    best_epoch, best_loss = find_best_validation_epoch(df)

    plot_overall_loss(
        df,
        best_epoch,
        best_loss,
    )

    plot_directional_loss(df)

    save_training_summary(
        df,
        best_epoch,
        best_loss,
    )

    print("\n" + "=" * 75)
    print("TRAINING LOSS ANALYSIS COMPLETED")
    print("=" * 75)

    print(f"\nReports directory: {REPORT_DIR}")


if __name__ == "__main__":
    main()
