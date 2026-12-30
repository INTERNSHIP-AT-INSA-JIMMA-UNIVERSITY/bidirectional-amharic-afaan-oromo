
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from src import config
from src.dataset_bidirectional import Batch, create_dataloaders
from src.transformer_enhanced import create_model


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. TOKENIZER AND DEVICE
# ============================================================

def get_pad_id() -> int:
    tokenizer = spm.SentencePieceProcessor(
        model_file=str(config.TOKENIZER_MODEL)
    )

    pad_id = tokenizer.pad_id()

    if pad_id < 0:
        raise ValueError("Tokenizer PAD token was not found.")

    return pad_id


def select_device() -> torch.device:
    device = config.DEVICE

    print(f"\nUsing device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"GPU memory: "
            f"{torch.cuda.get_device_properties(0).total_memory / (1024 ** 3):.2f} GB"
        )
    else:
        print("CUDA is unavailable. Training will use the CPU.")

    return device


# ============================================================
# 3. LOSS AND PERPLEXITY
# ============================================================

def calculate_perplexity(loss: float) -> float:
    if loss > 709:
        return float("inf")

    return math.exp(loss)


def calculate_batch_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pad_id: int,
) -> tuple[torch.Tensor, int]:

    vocab_size = logits.size(-1)

    loss_sum = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        labels.reshape(-1),
        ignore_index=pad_id,
        label_smoothing=config.LABEL_SMOOTHING,
        reduction="sum",
    )

    token_count = int(labels.ne(pad_id).sum().item())

    return loss_sum, token_count


# ============================================================
# 4. TRAINING AND VALIDATION
# ============================================================

def run_epoch(
    model: torch.nn.Module,
    dataloader,
    optimizer,
    device: torch.device,
    pad_id: int,
    training: bool,
    scaler,
    use_amp: bool,
    max_batches: int | None = None,
) -> dict:

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_tokens = 0
    total_batches = 0

    start_time = time.time()

    for batch_index, batch in enumerate(dataloader):

        if max_batches is not None and batch_index >= max_batches:
            break

        batch: Batch = batch.to(device)

        # Teacher forcing:
        # Decoder input excludes the final target token.
        # Labels exclude the initial BOS token.

        decoder_input = batch.target[:, :-1]
        target_labels = batch.target[:, 1:]

        decoder_padding_mask = (
            batch.target_padding_mask[:, :-1]
        )

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):

                logits = model(
                    source=batch.source,
                    target_input=decoder_input,
                    source_padding_mask=batch.source_padding_mask,
                    target_padding_mask=decoder_padding_mask,
                )

                loss_sum, token_count = calculate_batch_loss(
                    logits,
                    target_labels,
                    pad_id,
                )

                if token_count == 0:
                    continue

                # Normalize by valid target-token count.
                loss = loss_sum / token_count

            if training:

                if use_amp:
                    scaler.scale(loss).backward()

                    scaler.unscale_(optimizer)

                    clip_grad_norm_(
                        model.parameters(),
                        config.GRADIENT_CLIP,
                    )

                    scaler.step(optimizer)
                    scaler.update()

                else:
                    loss.backward()

                    clip_grad_norm_(
                        model.parameters(),
                        config.GRADIENT_CLIP,
                    )

                    optimizer.step()

        total_loss += loss_sum.detach().item()
        total_tokens += token_count
        total_batches += 1

        if (
            training
            and total_batches % config.PRINT_EVERY == 0
        ):
            current_loss = total_loss / total_tokens

            print(
                f"  Batch {total_batches} | "
                f"Loss: {current_loss:.4f} | "
                f"Tokens: {total_tokens:,}"
            )

    if total_tokens == 0:
        raise RuntimeError(
            "No valid target tokens were processed."
        )

    average_loss = total_loss / total_tokens

    return {
        "loss": average_loss,
        "perplexity": calculate_perplexity(average_loss),
        "tokens": total_tokens,
        "batches": total_batches,
        "duration": time.time() - start_time,
    }


# ============================================================
# 5. CHECKPOINT MANAGEMENT
# ============================================================

def save_checkpoint(
    path: Path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch: int,
    best_val_loss: float,
    patience_counter: int,
    history: list[dict],
) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_loss": best_val_loss,
        "patience_counter": patience_counter,
        "history": history,
        "model_config": {
            "vocab_size": config.VOCAB_SIZE,
            "d_model": config.D_MODEL,
            "num_encoder_layers": config.NUM_ENCODER_LAYERS,
            "num_decoder_layers": config.NUM_DECODER_LAYERS,
            "num_heads": config.NUM_HEADS,
            "feedforward_dim": config.DIM_FEEDFORWARD,
            "max_sequence_length": config.MAX_SEQUENCE_LENGTH,
        },
    }

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def load_checkpoint(
    path: Path,
    model,
    optimizer,
    scheduler,
    scaler,
    device: torch.device,
) -> tuple:

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    if "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

    start_epoch = checkpoint["epoch"] + 1

    best_val_loss = checkpoint["best_val_loss"]

    patience_counter = checkpoint.get(
        "patience_counter", 0
    )

    history = checkpoint.get("history", [])

    print(f"\nResuming training from epoch {start_epoch}.")
    print(
        f"Previous best validation loss: "
        f"{best_val_loss:.4f}"
    )

    return (
        start_epoch,
        best_val_loss,
        patience_counter,
        history,
    )


# ============================================================
# 6. TRAINING HISTORY
# ============================================================

def save_history(history: list[dict]) -> None:

    csv_path = config.TRAINING_HISTORY
    json_path = csv_path.with_suffix(".json")

    csv_path.parent.mkdir(parents=True, exist_ok=True)

    if not history:
        return

    fieldnames = list(history[0].keys())

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(history)

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            history,
            file,
            indent=4,
            ensure_ascii=False,
        )


# ============================================================
# 7. ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Train the bidirectional "
            "Amharic-Afaan Oromo Transformer."
        )
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=config.NUM_EPOCHS,
        help="Maximum number of training epochs.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.BATCH_SIZE,
        help="Training batch size.",
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=7,
        help="Early stopping patience.",
    )

    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.001,
        help="Minimum validation-loss improvement.",
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Optional training batch limit for testing.",
    )

    parser.add_argument(
        "--max-valid-batches",
        type=int,
        default=None,
        help="Optional validation batch limit for testing.",
    )

    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start a new run without resuming a checkpoint.",
    )

    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable automatic mixed precision.",
    )

    args = parser.parse_args()

    # Basic argument validation.

    if args.epochs <= 0:
        parser.error("--epochs must be positive.")

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")

    if args.patience <= 0:
        parser.error("--patience must be positive.")

    if args.min_delta < 0:
        parser.error("--min-delta cannot be negative.")

    # Validate optional batch limits.

    if (
        args.max_train_batches is not None
        and args.max_train_batches <= 0
    ):
        parser.error(
            "--max-train-batches must be positive."
        )

    if (
        args.max_valid_batches is not None
        and args.max_valid_batches <= 0
    ):
        parser.error(
            "--max-valid-batches must be positive."
        )

    return args


# ============================================================
# 8. MAIN TRAINING FUNCTION
# ============================================================

def main():

    args = parse_args()

    set_seed(config.RANDOM_SEED)

    device = select_device()
    pad_id = get_pad_id()

    use_amp = (
        device.type == "cuda"
        and not args.no_amp
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )

    print("\n" + "=" * 65)
    print("BIDIRECTIONAL AMHARIC - AFAAN OROMO TRAINING")
    print("=" * 65)

    print(f"Maximum epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Early stopping patience: {args.patience}")
    print(f"Minimum improvement: {args.min_delta}")
    print(f"Automatic mixed precision: {use_amp}")
    print(f"PAD ID: {pad_id}")

    if args.max_train_batches is not None:
        print(
            f"Training batch limit: "
            f"{args.max_train_batches}"
        )

    if args.max_valid_batches is not None:
        print(
            f"Validation batch limit: "
            f"{args.max_valid_batches}"
        )

    # --------------------------------------------------------
    # DATA
    # --------------------------------------------------------

    train_loader, valid_loader, test_loader = (
        create_dataloaders(
            batch_size=args.batch_size,
            max_sequence_length=config.MAX_SEQUENCE_LENGTH,
            num_workers=config.NUM_WORKERS,
        )
    )

    print(f"\nTraining batches: {len(train_loader):,}")
    print(f"Validation batches: {len(valid_loader):,}")
    print(f"Test batches: {len(test_loader):,}")

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = create_model().to(device)

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(
        f"\nTrainable parameters: "
        f"{trainable_parameters:,}"
    )

    # --------------------------------------------------------
    # OPTIMIZER AND SCHEDULER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    # --------------------------------------------------------
    # CHECKPOINT AND EARLY STOPPING
    # --------------------------------------------------------

    start_epoch = 1
    best_val_loss = float("inf")
    patience_counter = 0
    history = []

    last_checkpoint = config.LAST_CHECKPOINT
    best_checkpoint = config.BEST_CHECKPOINT

    if not args.fresh and last_checkpoint.is_file():

        (
            start_epoch,
            best_val_loss,
            patience_counter,
            history,
        ) = load_checkpoint(
            last_checkpoint,
            model,
            optimizer,
            scheduler,
            scaler,
            device,
        )

    else:
        print("\nStarting a new training run.")

    if start_epoch > args.epochs:
        print(
            "\nThe saved checkpoint has already reached "
            "the requested epoch limit."
        )
        return

    # --------------------------------------------------------
    # EPOCH LOOP
    # --------------------------------------------------------

    for epoch in range(start_epoch, args.epochs + 1):

        print("\n" + "=" * 65)
        print(f"EPOCH {epoch}/{args.epochs}")
        print("=" * 65)

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Learning rate: {current_lr:.8f}")

        # TRAINING

        print("\nTraining...")

        train_metrics = run_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            pad_id=pad_id,
            training=True,
            scaler=scaler,
            use_amp=use_amp,
            max_batches=args.max_train_batches,
        )

        # VALIDATION

        print("\nValidating...")

        valid_metrics = run_epoch(
            model=model,
            dataloader=valid_loader,
            optimizer=None,
            device=device,
            pad_id=pad_id,
            training=False,
            scaler=scaler,
            use_amp=use_amp,
            max_batches=args.max_valid_batches,
        )

        scheduler.step(valid_metrics["loss"])

        # EARLY STOPPING

        improved = (
            valid_metrics["loss"]
            < best_val_loss - args.min_delta
        )

        if improved:

            best_val_loss = valid_metrics["loss"]
            patience_counter = 0

            print("\nNew best validation result.")

        else:
            patience_counter += 1

            print(
                f"\nNo sufficient validation improvement. "
                f"Patience: {patience_counter}/{args.patience}"
            )

        # RECORD RESULTS BEFORE SAVING CHECKPOINTS

        epoch_record = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss": train_metrics["loss"],
            "train_perplexity": train_metrics["perplexity"],
            "valid_loss": valid_metrics["loss"],
            "valid_perplexity": valid_metrics["perplexity"],
            "train_tokens": train_metrics["tokens"],
            "valid_tokens": valid_metrics["tokens"],
            "train_batches": train_metrics["batches"],
            "valid_batches": valid_metrics["batches"],
            "train_duration_seconds": round(
                train_metrics["duration"], 2
            ),
            "valid_duration_seconds": round(
                valid_metrics["duration"], 2
            ),
        }

        history.append(epoch_record)

        save_history(history)

        # SAVE BEST CHECKPOINT WITH COMPLETE HISTORY

        if improved:

            save_checkpoint(
                best_checkpoint,
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_val_loss,
                patience_counter,
                history,
            )

            print("Best checkpoint saved.")

        # EPOCH SUMMARY

        print("\nEPOCH SUMMARY")
        print("-" * 65)

        print(
            f"Training loss:          "
            f"{train_metrics['loss']:.4f}"
        )

        print(
            f"Training perplexity:    "
            f"{train_metrics['perplexity']:.4f}"
        )

        print(
            f"Validation loss:        "
            f"{valid_metrics['loss']:.4f}"
        )

        print(
            f"Validation perplexity:  "
            f"{valid_metrics['perplexity']:.4f}"
        )

        print(
            f"Training time: "
            f"{train_metrics['duration']:.2f} seconds"
        )

        print(
            f"Validation time: "
            f"{valid_metrics['duration']:.2f} seconds"
        )

        # SAVE LATEST CHECKPOINT

        save_checkpoint(
            last_checkpoint,
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_val_loss,
            patience_counter,
            history,
        )

        print("\nLatest checkpoint saved.")
        print(f"Best validation loss: {best_val_loss:.4f}")

        # EARLY STOPPING CONDITION

        if patience_counter >= args.patience:

            print("\nEarly stopping triggered.")
            print(
                "Validation loss did not improve sufficiently."
            )

            break

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("TRAINING FINISHED")
    print("=" * 65)

    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best checkpoint: {best_checkpoint}")
    print(f"Latest checkpoint: {last_checkpoint}")
    print(f"Training history: {config.TRAINING_HISTORY}")

    print(
        "\nThe test dataset was not used for model selection. "
        "Evaluate it separately after training."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
