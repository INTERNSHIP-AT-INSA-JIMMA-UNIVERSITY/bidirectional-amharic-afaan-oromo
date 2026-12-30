from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import sentencepiece as spm


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config


TOKENIZER_DIR = PROJECT_ROOT / "tokenizer"

TRAIN_FILE = config.TRAIN_FILE

CORPUS_FILE = TOKENIZER_DIR / "bidirectional_train_corpus.txt"

MODEL_PREFIX = TOKENIZER_DIR / "bidirectional_sp"

MODEL_FILE = TOKENIZER_DIR / "bidirectional_sp.model"

VOCAB_FILE = TOKENIZER_DIR / "bidirectional_sp.vocab"

METADATA_FILE = TOKENIZER_DIR / "bidirectional_sp.metadata.json"


# ============================================================
# TOKENIZER SETTINGS
# ============================================================

VOCAB_SIZE = config.VOCAB_SIZE

SPECIAL_TOKENS = [
    config.DIRECTION_TOKEN_AM_TO_OM,
    config.DIRECTION_TOKEN_OM_TO_AM,
]

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3

CHARACTER_COVERAGE = 0.9995

MODEL_TYPE = "unigram"


# ============================================================
# CREATE TRAINING CORPUS
# ============================================================

def create_training_corpus() -> dict:

    if not TRAIN_FILE.is_file():
        raise FileNotFoundError(
            f"Training CSV not found: {TRAIN_FILE}"
        )

    print("Loading training split...")

    df = pd.read_csv(
        TRAIN_FILE,
        encoding="utf-8",
    )

    required_columns = [
        config.SOURCE_COLUMN,
        config.TARGET_COLUMN,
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

    TOKENIZER_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    sentence_count = 0
    amharic_count = 0
    oromo_count = 0

    with CORPUS_FILE.open(
        "w",
        encoding="utf-8",
    ) as output:

        for amharic, oromo in df[
            [config.SOURCE_COLUMN, config.TARGET_COLUMN]
        ].itertuples(index=False, name=None):

            if pd.notna(amharic):

                amharic = str(amharic).strip()

                if amharic:
                    output.write(amharic + "\n")
                    sentence_count += 1
                    amharic_count += 1

            if pd.notna(oromo):

                oromo = str(oromo).strip()

                if oromo:
                    output.write(oromo + "\n")
                    sentence_count += 1
                    oromo_count += 1

    if sentence_count == 0:
        raise ValueError(
            "No usable sentences found in training data."
        )

    print("\nTraining corpus created.")
    print(f"Parallel training pairs: {len(df):,}")
    print(f"Amharic sentences: {amharic_count:,}")
    print(f"Oromo sentences: {oromo_count:,}")
    print(f"Total corpus sentences: {sentence_count:,}")
    print(f"Corpus file: {CORPUS_FILE}")

    return {
        "training_pairs": len(df),
        "amharic_sentences": amharic_count,
        "oromo_sentences": oromo_count,
        "corpus_sentences": sentence_count,
    }


# ============================================================
# TRAIN SHARED SENTENCEPIECE TOKENIZER
# ============================================================

def train_sentencepiece() -> None:

    print("\nTraining shared SentencePiece tokenizer...")

    spm.SentencePieceTrainer.train(
        input=str(CORPUS_FILE),
        model_prefix=str(MODEL_PREFIX),

        model_type=MODEL_TYPE,
        vocab_size=VOCAB_SIZE,

        character_coverage=CHARACTER_COVERAGE,

        pad_id=PAD_ID,
        unk_id=UNK_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,

        pad_piece=config.PAD_TOKEN,
        unk_piece=config.UNK_TOKEN,
        bos_piece=config.BOS_TOKEN,
        eos_piece=config.EOS_TOKEN,

        user_defined_symbols=SPECIAL_TOKENS,

        hard_vocab_limit=True,

        shuffle_input_sentence=True,

        num_threads=4,
    )

    print("SentencePiece training completed.")


# ============================================================
# VERIFY TOKENIZER
# ============================================================

def verify_tokenizer() -> dict:

    print("\nVerifying tokenizer...")

    if not MODEL_FILE.is_file():
        raise FileNotFoundError(
            f"Tokenizer model not created: {MODEL_FILE}"
        )

    processor = spm.SentencePieceProcessor(
        model_file=str(MODEL_FILE)
    )

    actual_ids = {
        "pad_id": processor.pad_id(),
        "unk_id": processor.unk_id(),
        "bos_id": processor.bos_id(),
        "eos_id": processor.eos_id(),
        "am_to_om_id": processor.piece_to_id(
            config.DIRECTION_TOKEN_AM_TO_OM
        ),
        "om_to_am_id": processor.piece_to_id(
            config.DIRECTION_TOKEN_OM_TO_AM
        ),
    }

    expected_ids = {
        "pad_id": PAD_ID,
        "unk_id": UNK_ID,
        "bos_id": BOS_ID,
        "eos_id": EOS_ID,
    }

    for name, expected in expected_ids.items():

        if actual_ids[name] != expected:
            raise ValueError(
                f"{name} mismatch: "
                f"expected {expected}, got {actual_ids[name]}"
            )

    for token_name in [
        "am_to_om_id",
        "om_to_am_id",
    ]:

        if actual_ids[token_name] < 0:
            raise ValueError(
                f"Direction token missing: {token_name}"
            )

    if (
        actual_ids["am_to_om_id"]
        == actual_ids["om_to_am_id"]
    ):
        raise ValueError(
            "Direction tokens have the same ID."
        )

    print(f"Vocabulary size: {processor.get_piece_size():,}")
    print(f"Special token IDs: {actual_ids}")

    examples = [
        "ሰላም ነህ?",
        "Akkam jirta?",
    ]

    for sentence in examples:

        ids = processor.encode(
            sentence,
            out_type=int,
        )

        print(f"\nSentence: {sentence}")
        print(f"Token IDs: {ids}")
        print(
            f"Decoded: {processor.decode(ids)}"
        )

    return {
        "actual_vocabulary_size": processor.get_piece_size(),
        "special_token_ids": actual_ids,
    }


# ============================================================
# SAVE METADATA
# ============================================================

def save_metadata(
    corpus_info: dict,
    tokenizer_info: dict,
) -> None:

    metadata = {
        "project": "Amharic-Afaan Oromo Bidirectional NMT",
        "task": "bidirectional",
        "tokenizer_type": "SentencePiece",
        "model_type": MODEL_TYPE,
        "vocabulary_size_requested": VOCAB_SIZE,
        "vocabulary_size_actual": (
            tokenizer_info["actual_vocabulary_size"]
        ),
        "character_coverage": CHARACTER_COVERAGE,
        "training_data": str(TRAIN_FILE),
        "corpus_file": str(CORPUS_FILE),
        "training_data_policy": (
            "Training split only; validation and test excluded."
        ),
        "direction_tokens": SPECIAL_TOKENS,
        "special_token_ids": (
            tokenizer_info["special_token_ids"]
        ),
        "corpus_statistics": corpus_info,
    }

    with METADATA_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"\nMetadata saved: {METADATA_FILE}")


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 65)
    print("SHARED BIDIRECTIONAL SENTENCEPIECE TOKENIZER")
    print("=" * 65)

    corpus_info = create_training_corpus()

    train_sentencepiece()

    tokenizer_info = verify_tokenizer()

    save_metadata(
        corpus_info,
        tokenizer_info,
    )

    print("\n" + "=" * 65)
    print("TOKENIZER PIPELINE COMPLETED")
    print("=" * 65)

    print(f"Model: {MODEL_FILE}")
    print(f"Vocabulary: {VOCAB_FILE}")
    print(f"Metadata: {METADATA_FILE}")


if __name__ == "__main__":
    main()
