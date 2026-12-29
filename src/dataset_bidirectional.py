
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd
import sentencepiece as spm
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src import config


# ============================================================
# 1. BATCH STRUCTURE
# ============================================================

@dataclass(frozen=True)
class Batch:
    source: torch.Tensor
    target: torch.Tensor
    source_padding_mask: torch.Tensor
    target_padding_mask: torch.Tensor
    directions: tuple[str, ...]
    domains: tuple[str, ...]

    def to(self, device: torch.device) -> "Batch":
        return Batch(
            source=self.source.to(device, non_blocking=True),
            target=self.target.to(device, non_blocking=True),
            source_padding_mask=self.source_padding_mask.to(
                device, non_blocking=True
            ),
            target_padding_mask=self.target_padding_mask.to(
                device, non_blocking=True
            ),
            directions=self.directions,
            domains=self.domains,
        )

    def pin_memory(self) -> "Batch":
        return Batch(
            source=self.source.pin_memory(),
            target=self.target.pin_memory(),
            source_padding_mask=self.source_padding_mask.pin_memory(),
            target_padding_mask=self.target_padding_mask.pin_memory(),
            directions=self.directions,
            domains=self.domains,
        )


# ============================================================
# 2. BIDIRECTIONAL DATASET
# ============================================================

class BidirectionalDataset(
    Dataset[
        tuple[torch.Tensor, torch.Tensor, str, str]
    ]
):
    """
    Creates two translation examples from each parallel pair:

    Amharic -> Oromo:
        <bos> <2om> Amharic tokens <eos>
        <bos> Oromo tokens <eos>

    Oromo -> Amharic:
        <bos> <2am> Oromo tokens <eos>
        <bos> Amharic tokens <eos>

    One shared SentencePiece tokenizer is used.
    """

    def __init__(
        self,
        csv_path: Path,
        max_sequence_length: int = config.MAX_SEQUENCE_LENGTH,
    ) -> None:

        self.csv_path = Path(csv_path)
        self.max_sequence_length = max_sequence_length

        if max_sequence_length < 4:
            raise ValueError(
                "Maximum sequence length must be at least 4."
            )

        if not self.csv_path.is_file():
            raise FileNotFoundError(
                f"Dataset file not found: {self.csv_path}"
            )

        # ----------------------------------------------------
        # Load shared SentencePiece tokenizer
        # ----------------------------------------------------

        if not config.TOKENIZER_MODEL.is_file():
            raise FileNotFoundError(
                f"Tokenizer model not found: "
                f"{config.TOKENIZER_MODEL}"
            )

        self.tokenizer = spm.SentencePieceProcessor()

        self.tokenizer.load(str(config.TOKENIZER_MODEL))

        # Read actual special-token IDs from tokenizer.

        self.pad_id = self.tokenizer.pad_id()
        self.unk_id = self.tokenizer.unk_id()
        self.bos_id = self.tokenizer.bos_id()
        self.eos_id = self.tokenizer.eos_id()

        self.am_to_om_id = self.tokenizer.piece_to_id(
            config.DIRECTION_TOKEN_AM_TO_OM
        )

        self.om_to_am_id = self.tokenizer.piece_to_id(
            config.DIRECTION_TOKEN_OM_TO_AM
        )

        self._verify_special_tokens()

        # ----------------------------------------------------
        # Load CSV
        # ----------------------------------------------------

        print(f"\nLoading dataset: {self.csv_path.name}")

        df = pd.read_csv(self.csv_path)

        required_columns = [
            config.SOURCE_COLUMN,
            config.TARGET_COLUMN,
            config.DOMAIN_COLUMN,
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing CSV columns: {missing_columns}"
            )

        self.examples = []

        skipped_pairs = 0
        truncated_sources = 0
        truncated_targets = 0

        # ----------------------------------------------------
        # Create examples in both directions
        # ----------------------------------------------------

        for amharic, oromo, domain in df[
            required_columns
        ].itertuples(index=False, name=None):

            amharic = self._clean_text(amharic)
            oromo = self._clean_text(oromo)

            domain = (
                "Unknown"
                if pd.isna(domain)
                else str(domain).strip()
            )

            if not amharic or not oromo:
                skipped_pairs += 1
                continue

            # Tokenize both languages using the same tokenizer.

            am_ids = self.tokenizer.encode(
                amharic,
                out_type=int,
            )

            om_ids = self.tokenizer.encode(
                oromo,
                out_type=int,
            )

            # Direction 1: Amharic -> Oromo

            am_source, source_cut_1 = self._build_source(
                am_ids,
                self.am_to_om_id,
            )

            om_target, target_cut_1 = self._build_target(
                om_ids
            )

            # Direction 2: Oromo -> Amharic

            om_source, source_cut_2 = self._build_source(
                om_ids,
                self.om_to_am_id,
            )

            am_target, target_cut_2 = self._build_target(
                am_ids
            )

            truncated_sources += (
                int(source_cut_1) + int(source_cut_2)
            )

            truncated_targets += (
                int(target_cut_1) + int(target_cut_2)
            )

            self.examples.append(
                (
                    am_source,
                    om_target,
                    config.AM_TO_OM,
                    domain,
                )
            )

            self.examples.append(
                (
                    om_source,
                    am_target,
                    config.OM_TO_AM,
                    domain,
                )
            )

        if not self.examples:
            raise ValueError(
                f"No usable examples found in {self.csv_path}"
            )

        # ----------------------------------------------------
        # Dataset summary
        # ----------------------------------------------------

        print(f"Original parallel pairs: {len(df):,}")
        print(f"Directional examples: {len(self.examples):,}")
        print(f"Skipped empty pairs: {skipped_pairs:,}")
        print(f"Truncated source sequences: {truncated_sources:,}")
        print(f"Truncated target sequences: {truncated_targets:,}")

        print(
            f"Amharic -> Oromo: "
            f"{sum(e[2] == config.AM_TO_OM for e in self.examples):,}"
        )

        print(
            f"Oromo -> Amharic: "
            f"{sum(e[2] == config.OM_TO_AM for e in self.examples):,}"
        )

    # --------------------------------------------------------
    # Verify special tokens
    # --------------------------------------------------------

    def _verify_special_tokens(self) -> None:

        if self.pad_id != 0:
            raise ValueError("Unexpected PAD token ID.")

        if self.unk_id != 1:
            raise ValueError("Unexpected UNK token ID.")

        if self.bos_id != 2:
            raise ValueError("Unexpected BOS token ID.")

        if self.eos_id != 3:
            raise ValueError("Unexpected EOS token ID.")

        if self.am_to_om_id == self.unk_id:
            raise ValueError("Amharic-to-Oromo token not found.")

        if self.om_to_am_id == self.unk_id:
            raise ValueError("Oromo-to-Amharic token not found.")

        if self.am_to_om_id == self.om_to_am_id:
            raise ValueError("Direction token IDs must be different.")

        print("\nTokenizer special IDs verified:")
        print(f"PAD: {self.pad_id}")
        print(f"UNK: {self.unk_id}")
        print(f"BOS: {self.bos_id}")
        print(f"EOS: {self.eos_id}")
        print(f"<2om>: {self.am_to_om_id}")
        print(f"<2am>: {self.om_to_am_id}")

    # --------------------------------------------------------
    # Clean text
    # --------------------------------------------------------

    @staticmethod
    def _clean_text(value) -> str:

        if pd.isna(value):
            return ""

        return " ".join(str(value).strip().split())

    # --------------------------------------------------------
    # Build source sequence
    # --------------------------------------------------------

    def _build_source(
        self,
        token_ids: list[int],
        direction_id: int,
    ) -> tuple[list[int], bool]:

        # Reserve positions for BOS, direction, and EOS.

        available_tokens = self.max_sequence_length - 3

        truncated = len(token_ids) > available_tokens

        token_ids = token_ids[:available_tokens]

        sequence = [
            self.bos_id,
            direction_id,
            *token_ids,
            self.eos_id,
        ]

        return sequence, truncated

    # --------------------------------------------------------
    # Build target sequence
    # --------------------------------------------------------

    def _build_target(
        self,
        token_ids: list[int],
    ) -> tuple[list[int], bool]:

        # Reserve positions for BOS and EOS.

        available_tokens = self.max_sequence_length - 2

        truncated = len(token_ids) > available_tokens

        token_ids = token_ids[:available_tokens]

        sequence = [
            self.bos_id,
            *token_ids,
            self.eos_id,
        ]

        return sequence, truncated

    # --------------------------------------------------------
    # Dataset length
    # --------------------------------------------------------

    def __len__(self) -> int:
        return len(self.examples)

    # --------------------------------------------------------
    # Get one example
    # --------------------------------------------------------

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, str, str]:

        source_ids, target_ids, direction, domain = (
            self.examples[index]
        )

        return (
            torch.tensor(source_ids, dtype=torch.long),
            torch.tensor(target_ids, dtype=torch.long),
            direction,
            domain,
        )


# ============================================================
# 3. COLLATE FUNCTION
# ============================================================

def collate_batch(
    examples: Sequence[
        tuple[torch.Tensor, torch.Tensor, str, str]
    ],
) -> Batch:

    if not examples:
        raise ValueError("Cannot collate an empty batch.")

    sources, targets, directions, domains = zip(*examples)

    source = pad_sequence(
        sources,
        batch_first=True,
        padding_value=0,
    )

    target = pad_sequence(
        targets,
        batch_first=True,
        padding_value=0,
    )

    source_padding_mask = source.eq(0)
    target_padding_mask = target.eq(0)

    return Batch(
        source=source,
        target=target,
        source_padding_mask=source_padding_mask,
        target_padding_mask=target_padding_mask,
        directions=tuple(directions),
        domains=tuple(domains),
    )


# ============================================================
# 4. CREATE DATALOADERS
# ============================================================

def create_dataloaders(
    batch_size: int = config.BATCH_SIZE,
    max_sequence_length: int = config.MAX_SEQUENCE_LENGTH,
    num_workers: int = config.NUM_WORKERS,
) -> tuple[
    DataLoader,
    DataLoader,
    DataLoader,
]:

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    print("\nInitializing bidirectional datasets...")

    train_dataset = BidirectionalDataset(
        config.TRAIN_FILE,
        max_sequence_length,
    )

    valid_dataset = BidirectionalDataset(
        config.VALID_FILE,
        max_sequence_length,
    )

    test_dataset = BidirectionalDataset(
        config.TEST_FILE,
        max_sequence_length,
    )

    loader_kwargs = {
        "batch_size": batch_size,
        "collate_fn": collate_batch,
        "num_workers": num_workers,
        "pin_memory": config.PIN_MEMORY,
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **loader_kwargs,
    )

    valid_loader = DataLoader(
        valid_dataset,
        shuffle=False,
        **loader_kwargs,
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_kwargs,
    )

    print("\nAll bidirectional DataLoaders created.")

    return train_loader, valid_loader, test_loader


# ============================================================
# 5. SANITY TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("BIDIRECTIONAL DATASET SANITY TEST")
    print("=" * 65)

    train_loader, valid_loader, test_loader = (
        create_dataloaders()
    )

    batch = next(iter(train_loader))

    print("\nDataset sizes:")
    print(f"Training examples: {len(train_loader.dataset):,}")
    print(f"Validation examples: {len(valid_loader.dataset):,}")
    print(f"Test examples: {len(test_loader.dataset):,}")

    print("\nBatch information:")
    print(f"Source shape: {tuple(batch.source.shape)}")
    print(f"Target shape: {tuple(batch.target.shape)}")

    print(
        f"Source padding mask: "
        f"{tuple(batch.source_padding_mask.shape)}"
    )

    print(
        f"Target padding mask: "
        f"{tuple(batch.target_padding_mask.shape)}"
    )

    print("\nDirections in first batch:")
    print(f"Amharic -> Oromo: {batch.directions.count(config.AM_TO_OM)}")
    print(f"Oromo -> Amharic: {batch.directions.count(config.OM_TO_AM)}")

    print("\nFirst source token IDs:")
    print(batch.source[0].tolist())

    print("\nFirst target token IDs:")
    print(batch.target[0].tolist())

    print("\n" + "=" * 65)
    print("BIDIRECTIONAL DATASET TEST COMPLETED")
    print("=" * 65)
