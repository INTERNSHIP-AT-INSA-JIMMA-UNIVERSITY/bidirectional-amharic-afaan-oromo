
from __future__ import annotations

from pathlib import Path

from src import config
from src.translate_bidirectional import (
    select_device,
    load_sentencepiece,
    get_special_ids,
    load_model,
    translate as translate_sentence,
)


class TranslationError(Exception):
    """Raised when translation input or processing is invalid."""


class TranslationService:
    """Service for the trained bidirectional Transformer."""

    def __init__(
        self,
        checkpoint_path: Path,
        sp_model_path: Path,
        device: str = "auto",
    ) -> None:

        self.device = select_device(device)

        self.checkpoint_path = Path(checkpoint_path)
        self.sp_model_path = Path(sp_model_path)

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}"
            )

        if not self.sp_model_path.is_file():
            raise FileNotFoundError(
                f"Tokenizer not found: {self.sp_model_path}"
            )

        print("Loading SentencePiece tokenizer...")

        self.processor = load_sentencepiece(
            self.sp_model_path
        )

        self.special_ids = get_special_ids(
            self.processor
        )

        print("Loading trained Transformer...")

        self.model = load_model(
            checkpoint_path=self.checkpoint_path,
            device=self.device,
            tokenizer_path=self.sp_model_path,
        )

        print("Translation service ready.")

    def translate(
        self,
        text: str,
        direction: str,
    ) -> str:

        if not isinstance(text, str) or not text.strip():
            raise TranslationError(
                "Input text cannot be empty."
            )

        if direction not in config.SUPPORTED_DIRECTIONS:
            raise TranslationError(
                f"Unsupported direction: {direction}"
            )

        try:
            result = translate_sentence(
                text=text,
                processor=self.processor,
                model=self.model,
                device=self.device,
                direction=direction,
                special_ids=self.special_ids,
            )

            return result

        except ValueError as exc:
            raise TranslationError(str(exc)) from exc
