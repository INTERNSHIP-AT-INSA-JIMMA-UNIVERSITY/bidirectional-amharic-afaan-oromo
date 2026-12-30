import pandas as pd
from src import config

files = {
    "TRAIN": config.TRAIN_FILE,
    "VALID": config.VALID_FILE,
    "TEST": config.TEST_FILE,
}

for name, path in files.items():
    df = pd.read_csv(path)
    distribution = (
        df["domain"].value_counts(normalize=True)
        .mul(100)
        .sort_values(ascending=False)
    )

    print(f"\n{name} DOMAIN PERCENTAGES")
    print("=" * 50)
    print(distribution.round(2).to_string())
