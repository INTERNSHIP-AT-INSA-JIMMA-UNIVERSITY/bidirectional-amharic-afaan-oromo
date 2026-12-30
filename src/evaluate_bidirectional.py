
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import sacrebleu
import sentencepiece as spm
import torch
import torch.nn.functional as F

from src import config
from src.dataset_bidirectional import create_dataloaders
from src.transformer_enhanced import create_model


# ============================================================
# 1. DEVICE
# ============================================================

def select_device(requested: str) -> torch.device:

    if requested == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(requested)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but CUDA is not available."
        )

    print(f"Selected device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    return device


# ============================================================
# 2. CHECKPOINT LOADING
# ============================================================

def load_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> dict[str, Any]:

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found or is not a file: "
            f"{checkpoint_path}"
        )

    # Only load trusted checkpoints produced by this project.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Invalid checkpoint format: expected a dictionary."
        )

    required_keys = {
        "model_state_dict",
        "model_config",
        "epoch",
    }

    missing = required_keys - checkpoint.keys()

    if missing:
        raise KeyError(
            f"Checkpoint is missing required keys: "
            f"{sorted(missing)}"
        )

    if not isinstance(checkpoint["model_state_dict"], dict):
        raise ValueError(
            "Checkpoint model_state_dict must be a dictionary."
        )

    if not checkpoint["model_state_dict"]:
        raise ValueError(
            "Checkpoint model_state_dict is empty."
        )

    if not isinstance(checkpoint["model_config"], dict):
        raise ValueError(
            "Checkpoint model_config must be a dictionary."
        )

    epoch = checkpoint["epoch"]

    if (
        isinstance(epoch, bool)
        or not isinstance(epoch, int)
        or epoch < 1
    ):
        raise ValueError(
            "Checkpoint epoch must be a positive integer."
        )

    return checkpoint


def validate_model_config(
    saved_config: dict[str, Any],
    model: torch.nn.Module,
) -> None:

    expected = {
        "vocab_size": model.vocab_size,
        "d_model": config.D_MODEL,
        "num_encoder_layers": config.NUM_ENCODER_LAYERS,
        "num_decoder_layers": config.NUM_DECODER_LAYERS,
        "num_heads": config.NUM_HEADS,
        "feedforward_dim": config.DIM_FEEDFORWARD,
        "max_sequence_length": config.MAX_SEQUENCE_LENGTH,
    }

    for key, expected_value in expected.items():

        if key not in saved_config:
            raise KeyError(
                f"Checkpoint model_config is missing '{key}'."
            )

        saved_value = saved_config[key]

        if saved_value != expected_value:
            raise ValueError(
                f"Model configuration mismatch for '{key}': "
                f"checkpoint={saved_value}, "
                f"current={expected_value}"
            )


def load_evaluation_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:

    checkpoint = load_checkpoint(
        checkpoint_path,
        device,
    )

    model = create_model()

    validate_model_config(
        checkpoint["model_config"],
        model,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    return model, checkpoint


# ============================================================
# 3. TOKENIZER
# ============================================================

def load_sentencepiece() -> spm.SentencePieceProcessor:

    if not config.TOKENIZER_MODEL.is_file():
        raise FileNotFoundError(
            f"Tokenizer not found: {config.TOKENIZER_MODEL}"
        )

    tokenizer = spm.SentencePieceProcessor(
        model_file=str(config.TOKENIZER_MODEL)
    )

    expected_ids = {
        "pad": 0,
        "unk": 1,
        "bos": 2,
        "eos": 3,
        "am_to_om": 4,
        "om_to_am": 5,
    }

    actual_ids = {
        "pad": tokenizer.pad_id(),
        "unk": tokenizer.unk_id(),
        "bos": tokenizer.bos_id(),
        "eos": tokenizer.eos_id(),
        "am_to_om": tokenizer.piece_to_id(
            config.DIRECTION_TOKEN_AM_TO_OM
        ),
        "om_to_am": tokenizer.piece_to_id(
            config.DIRECTION_TOKEN_OM_TO_AM
        ),
    }

    if actual_ids != expected_ids:
        raise ValueError(
            f"Incorrect tokenizer special-token IDs.\n"
            f"Expected: {expected_ids}\n"
            f"Actual:   {actual_ids}"
        )

    if (
        tokenizer.get_piece_size()
        != config.VOCAB_SIZE
    ):
        raise ValueError(
            f"Tokenizer vocabulary mismatch: "
            f"tokenizer={tokenizer.get_piece_size()}, "
            f"config={config.VOCAB_SIZE}"
        )

    print("Tokenizer special-token verification passed.")

    return tokenizer


# ============================================================
# 4. TEST DATALOADER
# ============================================================

def create_test_loader(batch_size: int):

    _, _, test_loader = create_dataloaders(
        batch_size=batch_size,
        max_sequence_length=config.MAX_SEQUENCE_LENGTH,
        num_workers=config.NUM_WORKERS,
    )

    if len(test_loader) == 0:
        raise RuntimeError(
            "The test DataLoader contains no batches."
        )

    return test_loader


# ============================================================
# 5. BATCH INFORMATION
# ============================================================

def get_batch_directions(batch: Any) -> list[str]:

    directions = list(batch.directions)

    if len(directions) != batch.source.size(0):
        raise ValueError(
            "Direction count does not match batch size."
        )

    valid_directions = {
        config.AM_TO_OM,
        config.OM_TO_AM,
    }

    for direction in directions:

        if direction not in valid_directions:
            raise ValueError(
                f"Unknown translation direction: {direction}"
            )

    return directions


def get_batch_domains(batch: Any) -> list[str]:

    domains = list(batch.domains)

    if len(domains) != batch.source.size(0):
        raise ValueError(
            "Domain count does not match batch size."
        )

    return domains


# ============================================================
# 6. TOKEN DECODING
# ============================================================

def clean_token_ids(
    token_ids: list[int],
    tokenizer: spm.SentencePieceProcessor,
) -> list[int]:

    cleaned = []

    special_ids = {
        tokenizer.pad_id(),
        tokenizer.bos_id(),
        tokenizer.unk_id(),
        tokenizer.piece_to_id(
            config.DIRECTION_TOKEN_AM_TO_OM
        ),
        tokenizer.piece_to_id(
            config.DIRECTION_TOKEN_OM_TO_AM
        ),
    }

    for token_id in token_ids:

        if token_id == tokenizer.eos_id():
            break

        if token_id in special_ids:
            continue

        cleaned.append(token_id)

    return cleaned


def decode_tokens(
    token_ids: list[int],
    tokenizer: spm.SentencePieceProcessor,
) -> str:

    cleaned = clean_token_ids(
        token_ids,
        tokenizer,
    )

    return tokenizer.decode(cleaned).strip()


def decode_source(
    source_ids: list[int],
    tokenizer: spm.SentencePieceProcessor,
) -> str:

    # Source format:
    # [BOS, direction token, source tokens, EOS]

    if len(source_ids) < 2:
        return ""

    return decode_tokens(
        source_ids[2:],
        tokenizer,
    )


def decode_target(
    target_ids: list[int],
    tokenizer: spm.SentencePieceProcessor,
) -> str:

    # Target format:
    # [BOS, target tokens, EOS]

    if len(target_ids) < 1:
        return ""

    return decode_tokens(
        target_ids[1:],
        tokenizer,
    )


# ============================================================
# 7. EVALUATION LOSS
# ============================================================

def evaluate_loss_batch(
    model: torch.nn.Module,
    batch: Any,
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    # The batch is already moved to the selected device
    # by run_evaluation(). Do not move it again here.

    source = batch.source
    target = batch.target

    source_padding_mask = batch.source_padding_mask

    target_input = target[:, :-1]
    expected_output = target[:, 1:]

    decoder_padding_mask = (
        batch.target_padding_mask[:, :-1]
    )

    logits = model(
        source,
        target_input,
        source_padding_mask,
        decoder_padding_mask,
    )

    token_losses = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        expected_output.reshape(-1),
        ignore_index=pad_id,
        reduction="none",
    )

    token_losses = token_losses.reshape_as(
        expected_output
    )

    valid_tokens = expected_output.ne(pad_id)

    total_loss = token_losses.sum()
    total_tokens = valid_tokens.sum()

    return total_loss, total_tokens, token_losses


def calculate_perplexity(loss: float) -> float:

    if not math.isfinite(loss):
        return float("nan")

    if loss > 709:
        return float("inf")

    return math.exp(loss)


# ============================================================
# 8. GENERATE TRANSLATIONS
# ============================================================

@torch.inference_mode()
def generate_batch(
    model: torch.nn.Module,
    batch: Any,
    tokenizer: spm.SentencePieceProcessor,
) -> list[dict[str, str]]:

    # Batch is already on the selected device.

    generated_ids = model.greedy_decode(
        source=batch.source,
        source_padding_mask=batch.source_padding_mask,
        max_length=config.MAX_SEQUENCE_LENGTH,
    )

    predictions = []

    directions = get_batch_directions(batch)
    domains = get_batch_domains(batch)

    for index in range(batch.source.size(0)):

        source_ids = batch.source[index].tolist()
        target_ids = batch.target[index].tolist()
        prediction_ids = generated_ids[index].tolist()

        predictions.append({
            "direction": directions[index],
            "domain": domains[index],
            "source": decode_source(
                source_ids,
                tokenizer,
            ),
            "reference": decode_target(
                target_ids,
                tokenizer,
            ),
            "prediction": decode_tokens(
                prediction_ids,
                tokenizer,
            ),
        })

    return predictions


# ============================================================
# 9. BLEU AND CHRF
# ============================================================

def calculate_direction_metrics(
    examples: list[dict[str, str]],
) -> dict[str, Any]:

    if not examples:
        return {
            "examples": 0,
            "bleu": None,
            "chrf": None,
            "bleu_signature": None,
            "chrf_signature": None,
        }

    references = [
        example["reference"]
        for example in examples
    ]

    hypotheses = [
        example["prediction"]
        for example in examples
    ]

    bleu = sacrebleu.corpus_bleu(
        hypotheses,
        [references],
        tokenize="13a",
    )

    chrf = sacrebleu.corpus_chrf(
        hypotheses,
        [references],
        beta=config.CHRF_BETA,
    )

    return {
        "examples": len(examples),
        "bleu": bleu.score,
        "chrf": chrf.score,
        "bleu_signature": str(bleu.signature),
        "chrf_signature": str(chrf.get_signature()),
    }


# ============================================================
# 10. MAIN EVALUATION
# ============================================================

def run_evaluation(
    model: torch.nn.Module,
    tokenizer: spm.SentencePieceProcessor,
    test_loader,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, Any]:

    pad_id = tokenizer.pad_id()

    total_loss = 0.0
    total_tokens = 0

    direction_loss = defaultdict(float)
    direction_tokens = defaultdict(int)

    all_predictions = []
    evaluated_batches = 0

    model.eval()

    for batch_index, batch in enumerate(test_loader):

        if (
            max_batches is not None
            and batch_index >= max_batches
        ):
            break

        # Move each batch to the device exactly once.
        batch = batch.to(device)

        directions = get_batch_directions(batch)

        loss_sum, token_count, token_losses = (
            evaluate_loss_batch(
                model,
                batch,
                pad_id,
            )
        )

        total_loss += loss_sum.item()
        total_tokens += token_count.item()

        expected_output = batch.target[:, 1:]
        valid_tokens = expected_output.ne(pad_id)

        for index, direction in enumerate(directions):

            direction_loss[direction] += (
                token_losses[index].sum().item()
            )

            direction_tokens[direction] += (
                valid_tokens[index].sum().item()
            )

        batch_predictions = generate_batch(
            model,
            batch,
            tokenizer,
        )

        all_predictions.extend(batch_predictions)
        evaluated_batches += 1

    if total_tokens == 0:
        raise RuntimeError(
            "No target tokens were evaluated. "
            "Check the test dataset."
        )

    # Overall loss is averaged over all target tokens.
    overall_loss = total_loss / total_tokens

    overall_metrics = {
        "examples": len(all_predictions),
        "loss": overall_loss,
        "perplexity": calculate_perplexity(
            overall_loss
        ),
        "evaluated_tokens": total_tokens,
    }

    # BLEU and chrF are calculated separately for each
    # translation direction because target languages differ.

    per_direction = {}

    for direction in (
        config.AM_TO_OM,
        config.OM_TO_AM,
    ):

        examples = [
            item
            for item in all_predictions
            if item["direction"] == direction
        ]

        direction_token_count = direction_tokens[direction]

        if direction_token_count > 0:

            direction_average_loss = (
                direction_loss[direction]
                / direction_token_count
            )

        else:
            direction_average_loss = None

        metrics = calculate_direction_metrics(
            examples
        )

        metrics.update({
            "loss": direction_average_loss,
            "perplexity": (
                calculate_perplexity(
                    direction_average_loss
                )
                if direction_average_loss is not None
                else None
            ),
            "evaluated_tokens": direction_token_count,
        })

        per_direction[direction] = metrics

    evaluation_complete = (
        evaluated_batches == len(test_loader)
    )

    return {
        "evaluation_date": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "evaluation_complete": evaluation_complete,
        "evaluated_batches": evaluated_batches,
        "available_test_batches": len(test_loader),
        "overall": overall_metrics,
        "per_direction": per_direction,
        "predictions": all_predictions,
        "evaluated_examples": len(all_predictions),
    }


# ============================================================
# 11. DISPLAY RESULTS
# ============================================================

def print_metrics(results: dict[str, Any]) -> None:

    print("\n" + "=" * 70)
    print("BIDIRECTIONAL AMHARIC ↔ AFAAN OROMO EVALUATION")
    print("=" * 70)

    if not results["evaluation_complete"]:
        print(
            "\nWARNING: PARTIAL EVALUATION. "
            "These results are not full test-set results."
        )

    overall = results["overall"]

    print("\nOVERALL TEST RESULTS")
    print("-" * 70)

    print(f"Examples:          {overall['examples']:,}")
    print(f"Evaluated tokens:  {overall['evaluated_tokens']:,}")
    print(f"Loss:              {overall['loss']:.4f}")
    print(f"Perplexity:        {overall['perplexity']:.4f}")

    print(
        "\nOverall BLEU and chrF are not calculated across "
        "the two target languages."
    )

    for direction, metrics in results["per_direction"].items():

        print("\n" + "-" * 70)
        print(f"DIRECTION: {direction.upper()}")
        print("-" * 70)

        print(f"Examples:          {metrics['examples']:,}")
        print(f"Evaluated tokens:  {metrics['evaluated_tokens']:,}")

        if metrics["loss"] is None:

            print("Loss:              Not available")
            print("Perplexity:        Not available")
            print("BLEU:              Not available")
            print("chrF:              Not available")

        else:

            print(f"Loss:              {metrics['loss']:.4f}")
            print(f"Perplexity:        {metrics['perplexity']:.4f}")
            print(f"BLEU:              {metrics['bleu']:.4f}")
            print(f"chrF:              {metrics['chrf']:.4f}")

    print("\n" + "=" * 70)


def print_examples(
    predictions: list[dict[str, str]],
    number: int,
) -> None:

    print("\nSAMPLE TRANSLATIONS")
    print("=" * 70)

    for index, item in enumerate(
        predictions[:number],
        start=1,
    ):

        print(f"\nExample {index}")
        print(f"Direction:  {item['direction']}")
        print(f"Domain:     {item['domain']}")
        print(f"Source:     {item['source']}")
        print(f"Reference:  {item['reference']}")
        print(f"Prediction: {item['prediction']}")


# ============================================================
# 12. SAVE RESULTS
# ============================================================

def make_json_safe(value: Any) -> Any:

    if isinstance(value, dict):
        return {
            key: make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value


def save_results(
    results: dict[str, Any],
    output_dir: Path,
) -> None:

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_path = (
        output_dir / "bidirectional_test_metrics.json"
    )

    predictions_path = (
        output_dir / "bidirectional_test_predictions.csv"
    )

    metrics_to_save = {
        "evaluation_date": results["evaluation_date"],
        "evaluation_complete": results["evaluation_complete"],
        "evaluated_batches": results["evaluated_batches"],
        "available_test_batches": results["available_test_batches"],
        "evaluated_examples": results["evaluated_examples"],
        "overall": results["overall"],
        "per_direction": results["per_direction"],
    }

    metrics_to_save = make_json_safe(
        metrics_to_save
    )

    with metrics_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics_to_save,
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        )

    fieldnames = [
        "direction",
        "domain",
        "source",
        "reference",
        "prediction",
    ]

    with predictions_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(
            results["predictions"]
        )

    print("\nRESULT FILES")
    print("-" * 70)
    print(f"Metrics:     {metrics_path}")
    print(f"Predictions: {predictions_path}")


# ============================================================
# 13. COMMAND-LINE ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the bidirectional Amharic-Afaan Oromo "
            "Transformer using loss, perplexity, BLEU, and chrF."
        )
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=config.BEST_CHECKPOINT,
        help="Model checkpoint to evaluate.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.EVALUATION_BATCH_SIZE,
        help="Evaluation batch size.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "cuda:0"],
        help="Device used for evaluation.",
    )

    parser.add_argument(
        "--show-examples",
        type=int,
        default=5,
        help="Number of translation examples to display.",
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help=(
            "Optional maximum number of test batches. "
            "Use only for partial evaluation or smoke tests."
        ),
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")

    if args.show_examples < 0:
        parser.error("--show-examples cannot be negative.")

    if (
        args.max_batches is not None
        and args.max_batches <= 0
    ):
        parser.error("--max-batches must be positive.")

    return args


# ============================================================
# 14. MAIN
# ============================================================

def main():

    args = parse_arguments()

    device = select_device(args.device)

    print("\n" + "=" * 70)
    print("BIDIRECTIONAL TRANSFORMER EVALUATION")
    print("=" * 70)

    print(f"Device:      {device}")
    print(f"Checkpoint:  {args.checkpoint}")
    print(f"Batch size:  {args.batch_size}")

    print("\nLoading SentencePiece tokenizer...")

    tokenizer = load_sentencepiece()

    print(
        f"Vocabulary size: {tokenizer.get_piece_size():,}"
    )

    print("\nLoading checkpoint and model...")

    model, checkpoint = load_evaluation_model(
        args.checkpoint,
        device,
    )

    print(f"Checkpoint epoch: {checkpoint['epoch']}")

    print("\nCreating test DataLoader...")

    test_loader = create_test_loader(
        batch_size=args.batch_size
    )

    print(f"Test batches: {len(test_loader):,}")

    if args.max_batches is not None:
        print(f"Maximum batches: {args.max_batches}")

    print("\nStarting evaluation...")

    results = run_evaluation(
        model=model,
        tokenizer=tokenizer,
        test_loader=test_loader,
        device=device,
        max_batches=args.max_batches,
    )

    print_metrics(results)

    print_examples(
        results["predictions"],
        args.show_examples,
    )

    save_results(
        results,
        Path(config.EVALUATION_DIR),
    )

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
