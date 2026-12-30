
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import sentencepiece as spm
import torch

from src import config
from src.transformer_enhanced import create_model


# ============================================================
# 1. SUPPORTED DIRECTIONS
# ============================================================

SUPPORTED_DIRECTIONS = (
    config.AM_TO_OM,
    config.OM_TO_AM,
)


# ============================================================
# 2. DEVICE SELECTION
# ============================================================

def select_device(name: str = "auto") -> torch.device:
    """Select the requested computation device."""

    if name == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    device = torch.device(name)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but CUDA is unavailable."
        )

    if device.type not in {"cpu", "cuda"}:
        raise ValueError(
            f"Unsupported device: {device}"
        )

    return device


# ============================================================
# 3. ARGUMENT PARSING
# ============================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Bidirectional Amharic-Afaan Oromo "
            "Transformer translator."
        )
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=config.BEST_CHECKPOINT,
        help="Trained Transformer checkpoint.",
    )

    parser.add_argument(
        "--sp-model",
        type=Path,
        default=config.TOKENIZER_MODEL,
        help="Shared SentencePiece tokenizer.",
    )

    parser.add_argument(
        "--direction",
        choices=SUPPORTED_DIRECTIONS,
        default=config.AM_TO_OM,
        help="Translation direction.",
    )

    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Text to translate. Omit for interactive mode.",
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "cuda:0"],
        default="auto",
        help="Computation device.",
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=config.MAX_SEQUENCE_LENGTH,
        help="Maximum generated target sequence length.",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Display token-level debugging information.",
    )

    args = parser.parse_args()

    if not 2 <= args.max_length <= config.MAX_SEQUENCE_LENGTH:
        parser.error(
            f"--max-length must be between 2 and "
            f"{config.MAX_SEQUENCE_LENGTH}."
        )

    if args.text is not None and not args.text.strip():
        parser.error("--text cannot be empty.")

    return args


# ============================================================
# 4. LOAD SENTENCEPIECE TOKENIZER
# ============================================================

def load_sentencepiece(
    model_path: Path,
) -> spm.SentencePieceProcessor:
    """Load and validate the shared SentencePiece tokenizer."""

    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"SentencePiece model not found:\n{model_path}"
        )

    processor = spm.SentencePieceProcessor(
        model_file=str(model_path)
    )

    if processor.get_piece_size() != config.VOCAB_SIZE:
        raise RuntimeError(
            "Tokenizer vocabulary mismatch.\n"
            f"Expected: {config.VOCAB_SIZE}\n"
            f"Actual: {processor.get_piece_size()}"
        )

    return processor


# ============================================================
# 5. VERIFY SPECIAL TOKEN IDS
# ============================================================

def get_special_ids(
    processor: spm.SentencePieceProcessor,
) -> dict[str, int]:
    """Verify tokenizer special-token IDs."""

    special_ids = {
        "pad": processor.pad_id(),
        "unk": processor.unk_id(),
        "bos": processor.bos_id(),
        "eos": processor.eos_id(),
        "am_to_om": processor.piece_to_id(
            config.DIRECTION_TOKEN_AM_TO_OM
        ),
        "om_to_am": processor.piece_to_id(
            config.DIRECTION_TOKEN_OM_TO_AM
        ),
    }

    expected_ids = {
        "pad": 0,
        "unk": 1,
        "bos": 2,
        "eos": 3,
    }

    for name, expected in expected_ids.items():

        if special_ids[name] != expected:
            raise RuntimeError(
                f"Unexpected {name.upper()} token ID: "
                f"{special_ids[name]}. Expected {expected}."
            )

    direction_ids = {
        special_ids["am_to_om"],
        special_ids["om_to_am"],
    }

    standard_ids = set(expected_ids.values())

    for name in ("am_to_om", "om_to_am"):

        token_id = special_ids[name]

        if (
            token_id < 0
            or token_id >= processor.get_piece_size()
            or token_id in standard_ids
        ):
            raise RuntimeError(
                f"Invalid {name} direction-token ID: {token_id}"
            )

    if len(direction_ids) != 2:
        raise RuntimeError(
            "Direction-token IDs must be different."
        )

    expected_direction_tokens = {
        "am_to_om": config.DIRECTION_TOKEN_AM_TO_OM,
        "om_to_am": config.DIRECTION_TOKEN_OM_TO_AM,
    }

    for name, token in expected_direction_tokens.items():

        token_id = special_ids[name]

        if processor.id_to_piece(token_id) != token:
            raise RuntimeError(
                f"Incorrect tokenizer piece for {name}."
            )

    print("\nSpecial token IDs:")

    for name, token_id in special_ids.items():
        print(f"{name}: {token_id}")

    return special_ids


# ============================================================
# 6. VERIFY MODEL CONFIGURATION
# ============================================================

def verify_model_config(saved_config: Any) -> None:
    """Check checkpoint architecture against current config."""

    if not isinstance(saved_config, dict):
        raise RuntimeError(
            "Invalid checkpoint model configuration."
        )

    expected_config = {
        "vocab_size": config.VOCAB_SIZE,
        "d_model": config.D_MODEL,
        "num_encoder_layers": config.NUM_ENCODER_LAYERS,
        "num_decoder_layers": config.NUM_DECODER_LAYERS,
        "num_heads": config.NUM_HEADS,
        "feedforward_dim": config.DIM_FEEDFORWARD,
        "max_sequence_length": config.MAX_SEQUENCE_LENGTH,
    }

    for key, expected_value in expected_config.items():

        actual_value = saved_config.get(key)

        if actual_value != expected_value:
            raise RuntimeError(
                f"Checkpoint configuration mismatch: {key}\n"
                f"Expected: {expected_value}\n"
                f"Found: {actual_value}"
            )


# ============================================================
# 7. LOAD TRAINED TRANSFORMER
# ============================================================

def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> torch.nn.Module:
    """Load the trained bidirectional Transformer."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{checkpoint_path}"
        )

    # Load only checkpoints produced by this trusted project.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            "Invalid checkpoint format."
        )

    required_fields = {
        "model_state_dict",
        "model_config",
        "epoch",
    }

    missing_fields = required_fields - checkpoint.keys()

    if missing_fields:
        raise RuntimeError(
            f"Checkpoint is missing fields: "
            f"{sorted(missing_fields)}"
        )

    if not isinstance(checkpoint["model_state_dict"], dict):
        raise RuntimeError(
            "Invalid model_state_dict."
        )

    if not checkpoint["model_state_dict"]:
        raise RuntimeError(
            "Checkpoint model_state_dict is empty."
        )

    epoch = checkpoint["epoch"]

    if (
        isinstance(epoch, bool)
        or not isinstance(epoch, int)
        or epoch < 1
    ):
        raise RuntimeError(
            "Checkpoint epoch must be a positive integer."
        )

    verify_model_config(
        checkpoint["model_config"]
    )

    # Use the same configured tokenizer as training.
    # create_model() uses the project configuration.
    model = create_model()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    print("\nCheckpoint loaded successfully.")
    print(f"Epoch: {epoch}")
    print(f"Device: {device}")

    return model


# ============================================================
# 8. DIRECTION TOKEN SELECTION
# ============================================================

def get_direction_token(
    direction: str,
    special_ids: dict[str, int],
) -> int:

    if direction == config.AM_TO_OM:
        return special_ids["am_to_om"]

    if direction == config.OM_TO_AM:
        return special_ids["om_to_am"]

    raise ValueError(
        f"Unsupported translation direction: {direction}"
    )


def get_direction_names(
    direction: str,
) -> tuple[str, str]:

    if direction == config.AM_TO_OM:
        return "Amharic", "Afaan Oromo"

    if direction == config.OM_TO_AM:
        return "Afaan Oromo", "Amharic"

    raise ValueError(
        f"Unsupported translation direction: {direction}"
    )


# ============================================================
# 9. AUTOREGRESSIVE TRANSLATION
# ============================================================

@torch.inference_mode()
def translate(
    text: str,
    processor: spm.SentencePieceProcessor,
    model: torch.nn.Module,
    device: torch.device,
    direction: str,
    special_ids: dict[str, int],
    max_target_length: int = config.MAX_SEQUENCE_LENGTH,
    verbose: bool = False,
) -> str:
    """
    Translate one sentence using the shared Encoder-Decoder
    Transformer.

    Source:
        [BOS, DIRECTION, SOURCE TOKENS, EOS]

    Target:
        [BOS, TOKEN_1, TOKEN_2, ..., EOS]
    """

    text = text.strip()

    if not text:
        raise ValueError(
            "Input text cannot be empty."
        )

    if not (
        2 <= max_target_length <= config.MAX_SEQUENCE_LENGTH
    ):
        raise ValueError(
            "Maximum target length must be between "
            f"2 and {config.MAX_SEQUENCE_LENGTH}."
        )

    if direction not in SUPPORTED_DIRECTIONS:
        raise ValueError(
            f"Unsupported translation direction: {direction}"
        )

    # --------------------------------------------------------
    # ENCODE SOURCE
    # --------------------------------------------------------

    source_ids = processor.encode(
        text,
        out_type=int,
    )

    if not source_ids:
        raise ValueError(
            "Input text produced no SentencePiece tokens."
        )

    # Reserve BOS + direction token + EOS.
    max_source_tokens = config.MAX_SEQUENCE_LENGTH - 3

    source_ids = source_ids[:max_source_tokens]

    direction_id = get_direction_token(
        direction,
        special_ids,
    )

    # Source:
    # [BOS, DIRECTION, SOURCE TOKENS, EOS]

    source_sequence = [
        special_ids["bos"],
        direction_id,
        *source_ids,
        special_ids["eos"],
    ]

    source = torch.tensor(
        [source_sequence],
        dtype=torch.long,
        device=device,
    )

    source_padding_mask = source.eq(
        special_ids["pad"]
    )

    # --------------------------------------------------------
    # GENERATE TARGET
    # --------------------------------------------------------

    model.eval()

    generated = model.greedy_decode(
        source=source,
        source_padding_mask=source_padding_mask,
        max_length=max_target_length,
    )

    output_ids = generated[0].tolist()

    # --------------------------------------------------------
    # REMOVE SPECIAL TOKENS
    # --------------------------------------------------------

    clean_ids = []

    blocked_ids = {
        special_ids["pad"],
        special_ids["bos"],
        special_ids["am_to_om"],
        special_ids["om_to_am"],
    }

    for token_id in output_ids:

        if token_id == special_ids["eos"]:
            break

        if token_id in blocked_ids:
            continue

        clean_ids.append(token_id)

    # --------------------------------------------------------
    # DECODE
    # --------------------------------------------------------

    translation = processor.decode(
        clean_ids
    ).strip()

    # --------------------------------------------------------
    # DEBUG INFORMATION
    # --------------------------------------------------------

    if verbose:

        print("\n" + "-" * 60)
        print("TRANSLATION DEBUG INFORMATION")
        print("-" * 60)

        print("Source token IDs:", source_sequence)
        print("Generated token IDs:", output_ids)

        generated_pieces = [
            processor.id_to_piece(token_id)
            for token_id in output_ids
        ]

        print("Generated token pieces:", generated_pieces)
        print("Clean token IDs:", clean_ids)
        print("Decoded translation:", repr(translation))

        print("-" * 60)

    return translation


# ============================================================
# 10. DISPLAY TRANSLATION
# ============================================================

def display_translation(
    source_text: str,
    translated_text: str,
    direction: str,
) -> None:

    source_language, target_language = get_direction_names(
        direction
    )

    print("\n" + "=" * 70)

    print(
        f"TRANSLATION: {source_language} -> {target_language}"
    )

    print("=" * 70)

    print(f"\n{source_language}:")
    print(source_text)

    print(f"\n{target_language}:")
    print(translated_text)

    print("=" * 70)


# ============================================================
# 11. MAIN
# ============================================================

def main() -> None:

    args = parse_args()

    device = select_device(args.device)

    print("\n" + "=" * 70)
    print("BIDIRECTIONAL AMHARIC-AFAAN OROMO TRANSLATOR")
    print("=" * 70)

    print(f"Device: {device}")
    print(f"Direction: {args.direction}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Tokenizer: {args.sp_model}")

    # --------------------------------------------------------
    # TOKENIZER COMPATIBILITY
    # --------------------------------------------------------

    requested_tokenizer = args.sp_model.resolve()
    configured_tokenizer = config.TOKENIZER_MODEL.resolve()

    if requested_tokenizer != configured_tokenizer:
        raise RuntimeError(
            "The requested tokenizer path differs from "
            "the tokenizer configured for model creation.\n"
            f"Requested: {requested_tokenizer}\n"
            f"Configured: {configured_tokenizer}\n"
            "Use the exact tokenizer used during model training."
        )

    # --------------------------------------------------------
    # LOAD TOKENIZER
    # --------------------------------------------------------

    print("\nLoading SentencePiece tokenizer...")

    processor = load_sentencepiece(
        args.sp_model
    )

    special_ids = get_special_ids(
        processor
    )

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    print("\nLoading trained Transformer...")

    model = load_model(
        checkpoint_path=args.checkpoint,
        device=device,
    )

    source_language, target_language = get_direction_names(
        args.direction
    )

    print(f"\nSource language: {source_language}")
    print(f"Target language: {target_language}")

    # --------------------------------------------------------
    # SINGLE SENTENCE TRANSLATION
    # --------------------------------------------------------

    if args.text is not None:

        translation = translate(
            text=args.text,
            processor=processor,
            model=model,
            device=device,
            direction=args.direction,
            special_ids=special_ids,
            max_target_length=args.max_length,
            verbose=args.verbose,
        )

        display_translation(
            args.text,
            translation,
            args.direction,
        )

        return

    # --------------------------------------------------------
    # INTERACTIVE TRANSLATION
    # --------------------------------------------------------

    print("\nInteractive translation mode.")
    print("Type 'exit' or 'quit' to stop.")

    while True:

        try:

            text = input(
                f"\n{source_language}: "
            ).strip()

            if text.lower() in {"exit", "quit"}:
                print("\nTranslator stopped.")
                break

            if not text:
                print("Please enter a sentence.")
                continue

            translation = translate(
                text=text,
                processor=processor,
                model=model,
                device=device,
                direction=args.direction,
                special_ids=special_ids,
                max_target_length=args.max_length,
                verbose=args.verbose,
            )

            print(
                f"\n{target_language}: {translation}"
            )

        except KeyboardInterrupt:

            print("\nTranslator stopped.")
            break

        except Exception as error:

            print(f"\nTranslation error: {error}")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
