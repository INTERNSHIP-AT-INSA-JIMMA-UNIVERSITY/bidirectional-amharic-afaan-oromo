import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "Hunde123INSA/bidirectional-amharic-afaan-oromo"

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "checkpoints/best_transformer.pt":
        PROJECT_ROOT / "checkpoints" / "bidirectional" / "best_transformer.pt",

    "tokenizer/bidirectional_sp.model":
        PROJECT_ROOT / "tokenizer" / "bidirectional_sp.model",
}

token = os.getenv("HF_TOKEN") or None

for repo_filename, destination in FILES.items():
    print(f"Downloading: {repo_filename}")

    downloaded = hf_hub_download(
        repo_id=REPO_ID,
        filename=repo_filename,
        token=token,
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(downloaded, destination)

    print(f"Ready: {destination}")

print("SUCCESS: Both model files are ready.")
