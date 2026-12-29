
"""
===============================================================================
TRAINING LOSS VISUALIZATION
BIDIRECTIONAL AMHARIC <-> AFAAN OROMO TRANSFORMER
===============================================================================

Reads training history from:
    checkpoints/bidirectional/training_history.csv

Saves plots and report to:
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

The test set is NOT used for epoch monitoring or checkpoint selection.
===============================================================================
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# 1. PATHS
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints" / "bidirectional"
HISTORY_CSV = CHECKPOINTS_DIR / "training_history.csv"

REPORT_DIR = PROJECT_ROOT / "data" / "reports" / "training"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 2. LOAD TRAINING HISTORY
# =============================================================================

def load_training_history():

    print("\n" + "=" * 75)
    print("BIDIRECTIONAL TRANSFORMER TRAINING HISTORY")
    print("=" * 75)

    if not HISTORY_CSV.exists():
        raise FileNotFoundError(
            f"\nTraining history not found:\n{HISTORY_CSV}\n\n"
            "The training script must first generate training_history.csv."
        )

    df = pd.read_csv(HISTORY_CSV)

    required_columns = [
        "epoch",
        "train_loss",
        "valid_loss"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns in training history: {missing}"
        )

    # Convert required columns to numeric.
    for column in required_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Remove rows without valid epoch/loss information.
    df = df.dropna(
        subset=["epoch", "train_loss", "valid_loss"]
    )

    if df.empty:
        raise ValueError("No valid training history records found.")

    df = df.sort_values("epoch").reset_index(drop=True)

    if df["epoch"].duplicated().any():
        raise ValueError(
            "Duplicate epoch numbers found in training_history.csv."
        )

    if (df[["train_loss", "valid_loss"]] < 0).any().any():
        raise ValueError("Negative loss values were found.")

    print(f"Training records loaded: {len(df)}")
    print(f"Epoch range: {df['epoch'].min()} - {df['epoch'].max()}")

    print("\nAvailable columns:")
    print(df.columns.tolist())

    return df


# =============================================================================
# 3. FIND BEST VALIDATION EPOCH
# =============================================================================

def find_best_validation_epoch(df):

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

def plot_overall_loss(df, best_epoch, best_loss):

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        df["epoch"],
        df["train_loss"],
        label="Training loss",
        linewidth=2,
        marker="o",
        markersize=4
    )

    ax.plot(
        df["epoch"],
        df["valid_loss"],
        label="Validation loss",
        linewidth=2,
        linestyle="--",
        marker="s",
        markersize=4
    )

    # Mark best validation epoch.
    ax.scatter(
        best_epoch,
        best_loss,
        s=100,
        zorder=5,
        label=f"Best validation epoch: {best_epoch}"
    )

    ax.annotate(
        f"Epoch {best_epoch}\nLoss: {best_loss:.4f}",
        xy=(best_epoch, best_loss),
        xytext=(12, 12),
        textcoords="offset points"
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

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved overall loss chart: {output}")


# =============================================================================
# 5. PLOT DIRECTION-SPECIFIC LOSSES
# =============================================================================

def plot_directional_loss(df):

    directions = [
        (
            "train_loss_am_to_om",
            "valid_loss_am_to_om",
            "Amharic to Afaan Oromo"
        ),
        (
            "train_loss_om_to_am",
            "valid_loss_om_to_am",
            "Afaan Oromo to Amharic"
        )
    ]

    available = [
        item for item in directions
        if item[0] in df.columns and item[1] in df.columns
    ]

    if not available:
        print(
            "\nDirectional loss columns are not available yet."
            "\nOnly the overall loss chart will be generated."
        )
        return

    fig, axes = plt.subplots(
        len(available),
        1,
        figsize=(10, 5 * len(available)),
        squeeze=False
    )

    for index, (train_col, valid_col, title) in enumerate(available):

        ax = axes[index, 0]

        train_values = pd.to_numeric(
            df[train_col],
            errors="coerce"
        )

        valid_values = pd.to_numeric(
            df[valid_col],
            errors="coerce"
        )

        ax.plot(
            df["epoch"],
            train_values,
            label="Training loss",
            linewidth=2,
            marker="o"
        )

        ax.plot(
            df["epoch"],
            valid_values,
            label="Validation loss",
            linewidth=2,
            linestyle="--",
            marker="s"
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(
        "Direction-Specific Training and Validation Loss",
        fontsize=14
    )

    fig.tight_layout()

    output = REPORT_DIR / "directional_training_validation_loss.png"

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved directional loss chart: {output}")


# =============================================================================
# 6. SAVE TRAINING SUMMARY
# =============================================================================

def save_training_summary(df, best_epoch, best_loss):

    output = REPORT_DIR / "training_loss_summary.txt"

    with open(output, "w", encoding="utf-8") as report:

        report.write("=" * 70 + "\n")
        report.write("BIDIRECTIONAL TRANSFORMER TRAINING SUMMARY\n")
        report.write("=" * 70 + "\n\n")

        report.write(f"Training epochs recorded: {len(df)}\n")
        report.write(f"First epoch: {df['epoch'].min()}\n")
        report.write(f"Last epoch: {df['epoch'].max()}\n\n")

        report.write(f"Best validation epoch: {best_epoch}\n")
        report.write(f"Best validation loss: {best_loss:.6f}\n\n")

        report.write(
            f"Final training loss: {df['train_loss'].iloc[-1]:.6f}\n"
        )

        report.write(
            f"Final validation loss: {df['valid_loss'].iloc[-1]:.6f}\n"
        )

        report.write("\n")
        report.write(
            "The held-out test set is not included in this training report.\n"
        )

    print(f"Saved training summary: {output}")


# =============================================================================
# 7. MAIN
# =============================================================================

def main():

    df = load_training_history()

    best_epoch, best_loss = find_best_validation_epoch(df)

    plot_overall_loss(
        df,
        best_epoch,
        best_loss
    )

    plot_directional_loss(df)

    save_training_summary(
        df,
        best_epoch,
        best_loss
    )

    print("\n" + "=" * 75)
    print("TRAINING LOSS ANALYSIS COMPLETED")
    print("=" * 75)

    print(f"\nReports directory: {REPORT_DIR}")


if __name__ == "__main__":
    main()
