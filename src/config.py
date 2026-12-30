
from pathlib import Path
import torch


# ============================================================
# 1. PROJECT DIRECTORIES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
ORIGINAL_DATA_DIR = RAW_DATA_DIR
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SPLIT_DIR = DATA_DIR / "splits"
REMOVED_DIR = DATA_DIR / "removed"
REPORT_DIR = DATA_DIR / "reports"

TOKENIZER_DIR = PROJECT_ROOT / "tokenizer"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "bidirectional"

API_DIR = PROJECT_ROOT / "api"


# ============================================================
# 2. DATA FILES
# ============================================================

RAW_DATA_FILE = (
    RAW_DATA_DIR /
    "amharic_afaan_oromo_combined_238442.csv"
)

CLEANED_DATA_FILE = (
    PROCESSED_DATA_DIR /
    "am_or_cleaned.csv"
)

TRAIN_FILE = SPLIT_DIR / "train.csv"
VALID_FILE = SPLIT_DIR / "valid.csv"
TEST_FILE = SPLIT_DIR / "test.csv"


# ============================================================
# 3. DATA COLUMN NAMES
# ============================================================

SOURCE_COLUMN = "amharic"
TARGET_COLUMN = "oromo"
DOMAIN_COLUMN = "domain"

# Eight project domains. The current raw CSV has no domain column;
# preprocessing therefore marks rows as "Unclassified" until a
# human-reviewed domain label is supplied. Do not infer labels silently.
DOMAIN_LABELS = [
    "General",
    "Agriculture",
    "Health",
    "Education",
    "Religion",
    "Business & Economy",
    "Government & Public Services",
    "Culture & Environment",
]
UNCLASSIFIED_DOMAIN = "Unclassified"


# ============================================================
# 4. BIDIRECTIONAL TRANSLATION SETTINGS
# ============================================================

AM_TO_OM = "am_to_om"
OM_TO_AM = "om_to_am"

DIRECTION_TOKEN_AM_TO_OM = "<2om>"
DIRECTION_TOKEN_OM_TO_AM = "<2am>"

SUPPORTED_DIRECTIONS = [
    AM_TO_OM,
    OM_TO_AM,
]


# ============================================================
# 5. TOKENIZER CONFIGURATION
# ============================================================

TOKENIZER_TYPE = "sentencepiece"
TOKENIZER_MODEL = TOKENIZER_DIR / "bidirectional_sp.model"
TOKENIZER_VOCAB = TOKENIZER_DIR / "bidirectional_sp.vocab"

VOCAB_SIZE = 10000

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"

SPECIAL_TOKENS = [
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    DIRECTION_TOKEN_AM_TO_OM,
    DIRECTION_TOKEN_OM_TO_AM,
]


# ============================================================
# 6. TRANSFORMER ARCHITECTURE
# ============================================================

D_MODEL = 512
NUM_ENCODER_LAYERS = 6
NUM_DECODER_LAYERS = 6

NUM_HEADS = 8
DIM_FEEDFORWARD = 2048

DROPOUT = 0.1
# Provisional value. Run scripts/analyze_token_lengths.py after
# training the tokenizer and review its percentile/truncation report
# before starting a full training run.
MAX_SEQUENCE_LENGTH = 256

POSITIONAL_ENCODING = "sinusoidal"
TIE_OUTPUT_EMBEDDINGS = True


# ============================================================
# 7. TRAINING CONFIGURATION
# ============================================================

BATCH_SIZE = 32
NUM_EPOCHS = 50

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

LABEL_SMOOTHING = 0.1
GRADIENT_CLIP = 1.0

RANDOM_SEED = 42

NUM_WORKERS = 0

PIN_MEMORY = torch.cuda.is_available()


# ============================================================
# 8. DEVICE CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 9. MODEL CHECKPOINTS
# ============================================================

BEST_CHECKPOINT = CHECKPOINT_DIR / "best_transformer.pt"
LAST_CHECKPOINT = CHECKPOINT_DIR / "last_transformer.pt"

TRAINING_HISTORY = CHECKPOINT_DIR / "training_history.csv"


# ============================================================
# 10. EVALUATION CONFIGURATION
# ============================================================

EVALUATION_DIR = REPORT_DIR / "evaluation"

BLEU_MAX_ORDER = 4
CHRF_BETA = 2

EVALUATION_BATCH_SIZE = 16


# ============================================================
# 11. DISPLAY CONFIGURATION
# ============================================================

PRINT_EVERY = 100

SAVE_EVERY_EPOCH = True


# ============================================================
# 12. CONFIGURATION SUMMARY
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("AMHARIC ↔ AFAAN OROMO BIDIRECTIONAL CONFIGURATION")
    print("=" * 60)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Dataset: {RAW_DATA_FILE}")
    print(f"Training data: {TRAIN_FILE}")
    print(f"Validation data: {VALID_FILE}")
    print(f"Test data: {TEST_FILE}")

    print("\nTranslation directions:")
    print(f"Amharic → Oromo: {DIRECTION_TOKEN_AM_TO_OM}")
    print(f"Oromo → Amharic: {DIRECTION_TOKEN_OM_TO_AM}")

    print("\nTransformer:")
    print(f"Encoder layers: {NUM_ENCODER_LAYERS}")
    print(f"Decoder layers: {NUM_DECODER_LAYERS}")
    print(f"Model dimension: {D_MODEL}")
    print(f"Attention heads: {NUM_HEADS}")
    print(f"Feed-forward dimension: {DIM_FEEDFORWARD}")
    print(f"Vocabulary size: {VOCAB_SIZE}")
    print(f"Maximum sequence length: {MAX_SEQUENCE_LENGTH}")

    print("\nTraining:")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")

    print(f"\nDevice: {DEVICE}")
    print("=" * 60)
