import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from huggingface_hub import snapshot_download

REPO = 'Hunde123INSA/BIDIRECTIONAL_SECOND_80'
DEST = Path(__file__).resolve().parents[1] / 'evaluation' / 'second_80'

snapshot_download(REPO, token=os.environ['HF_TOKEN'], local_dir=DEST,
                  allow_patterns=['metrics/*', 'evaluation/*'])

h = pd.read_csv(DEST / 'metrics' / 'training_history.csv')
plots = (('Loss', ['train_loss', 'valid_loss']),
         ('BLEU', ['am_to_om_bleu', 'om_to_am_bleu']),
         ('chrF', ['am_to_om_chrf', 'om_to_am_chrf']))
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for a, (title, cols) in zip(ax, plots):
    for c in cols:
        a.plot(h['epoch'], h[c], label=c)
    a.axvline(30, color='gray', linestyle='--', label='best epoch 30')
    a.set(title=title, xlabel='epoch')
    a.legend()
plt.tight_layout()
plt.savefig(DEST / 'all_epochs.png', dpi=200)

print(h[h['epoch'] == 30].T.to_string())
print('Saved in', DEST)
plt.show()