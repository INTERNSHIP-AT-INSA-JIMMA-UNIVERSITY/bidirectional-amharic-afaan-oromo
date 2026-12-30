import pandas as pd
from src import config

datasets = {
    "TRAIN": pd.read_csv(config.TRAIN_FILE),
    "VALID": pd.read_csv(config.VALID_FILE),
    "TEST": pd.read_csv(config.TEST_FILE),
}

sentences = {}

for name, df in datasets.items():
    sentences[name] = {
        "amharic": set(df["amharic"]),
        "oromo": set(df["oromo"]),
    }

comparisons = [
    ("TRAIN", "VALID"),
    ("TRAIN", "TEST"),
    ("VALID", "TEST"),
]

print("\nINDIVIDUAL SENTENCE OVERLAP")
print("=" * 55)

for first, second in comparisons:
    am_overlap = len(
        sentences[first]["amharic"] & sentences[second]["amharic"]
    )
    om_overlap = len(
        sentences[first]["oromo"] & sentences[second]["oromo"]
    )

    print(f"{first}-{second}:")
    print(f"  Amharic overlap: {am_overlap:,}")
    print(f"  Oromo overlap:   {om_overlap:,}")
