import os, shutil
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download

REPO = 'Hunde123INSA/BIDIRECTIONAL_SECOND_80'
TOKEN = os.environ['HF_TOKEN']                      # your READ token
DEST = Path(__file__).resolve().parents[1] / 'checkpoints' / 'second_80'
DEST.mkdir(parents=True, exist_ok=True)

for name in ('checkpoints/best_transformer.pt', 'metrics/training_history.csv'):
    cached = hf_hub_download(REPO, name, token=TOKEN)
    shutil.copy2(cached, DEST / Path(name).name)

ck = torch.load(DEST / 'best_transformer.pt', map_location='cpu', weights_only=False)
print('Downloaded to', DEST, '| best epoch:', ck['epoch'])