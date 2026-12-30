"""Build ../am-om-web for Vercel. Run from the AM-OR-BIDIRECTIONAL folder.
Your original files are only read, never changed."""
import os, re, shutil, sys
from pathlib import Path

REPO = 'Hunde123INSA/BIDIRECTIONAL_SECOND_80'
SLIM = 'deploy/best_weights.pt'
ROOT = Path(__file__).resolve().parent
WEB = ROOT.parent / 'am-om-web'
FULL = ROOT / 'checkpoints' / 'second_80' / 'best_transformer.pt'

for p in (FULL, ROOT/'src', ROOT/'tokenizer'/'bidirectional_sp.model', ROOT/'api'/'main.py',
          ROOT/'api'/'model_service.py', ROOT/'api'/'frontend'/'index.html'):
    assert p.exists(), f'Missing: {p}'

# 1) copy the website files ("api" becomes "webapp")
skip = shutil.ignore_patterns('__pycache__', '*.txt', '*.pyc')
shutil.copytree(ROOT/'src', WEB/'src', ignore=skip, dirs_exist_ok=True)
shutil.copytree(ROOT/'tokenizer', WEB/'tokenizer', ignore=skip, dirs_exist_ok=True)
shutil.copytree(ROOT/'api'/'frontend', WEB/'webapp'/'frontend', dirs_exist_ok=True)
(WEB/'webapp'/'__init__.py').write_text('', encoding='utf-8')

# model_service.py: remove the argument that load_model() does not accept
code = (ROOT/'api'/'model_service.py').read_text(encoding='utf-8-sig')
code = re.sub(r'\n[ \t]*tokenizer_path=[^\n]*', '', code)
(WEB/'webapp'/'model_service.py').write_text(code, encoding='utf-8')

# 2) main.py: download the model from Hugging Face when the server starts
s = (ROOT/'api'/'main.py').read_text(encoding='utf-8-sig')
s = s.replace('from api.model_service', 'from webapp.model_service')
s, n = re.subn(r'CHECKPOINT_PATH = \(.*?\n\)\n', 'CHECKPOINT_PATH = Path("/tmp/model") / "' + SLIM + '"\n', s, flags=re.S)
assert n == 1, 'CHECKPOINT_PATH block not found in api/main.py'
s, n = re.subn(r'^([ \t]*)SERVICE = TranslationService\(', lambda m: (
    f'{m[1]}if not CHECKPOINT_PATH.is_file():\n'
    f'{m[1]}    from huggingface_hub import hf_hub_download\n'
    f'{m[1]}    hf_hub_download("{REPO}", "{SLIM}", local_dir="/tmp/model",\n'
    f'{m[1]}                    token=os.environ.get("HF_TOKEN"))\n\n') + m[0], s, flags=re.M)
assert n == 1, 'TranslationService( not found in api/main.py'
s = s.replace('import logging\n', 'import logging\nimport os\n', 1)
(WEB/'webapp'/'main.py').write_text(s, encoding='utf-8')

# 3) Vercel files (CPU-only PyTorch)
(WEB/'app.py').write_text('from webapp.main import app\n', encoding='utf-8')
(WEB/'.python-version').write_text('3.12\n', encoding='utf-8')
(WEB/'pyproject.toml').write_text('''[project]
name = "am-om-web"
version = "2.0.0"
requires-python = ">=3.12,<3.13"
dependencies = [
  "fastapi==0.141.1",
  "pydantic==2.13.5",
  "torch==2.13.0",
  "sentencepiece==0.2.2",
  "numpy==2.3.5",
  "huggingface_hub",
]

[tool.uv.sources]
torch = { index = "pytorch-cpu" }

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
''', encoding='utf-8')
print('1. Website folder ready:', WEB)

# 4) weights-only model
import torch
ck = torch.load(FULL, map_location='cpu', weights_only=False)
ck = {k: v for k, v in ck.items() if not any(w in k.lower() for w in ('optim', 'sched', 'scaler'))}
slim = ROOT/'checkpoints'/'second_80'/'best_weights.pt'
torch.save(ck, slim)
mb = slim.stat().st_size / 1e6
print(f'2. Model for the website: {mb:.0f} MB')
assert mb < 450, 'Too big for Vercel: send me this output'

# 5) test on this PC using the website copy
sys.path.insert(0, str(WEB))
from webapp.model_service import TranslationService
service = TranslationService(slim, WEB/'tokenizer'/'bidirectional_sp.model', 'cpu')
print('3. Test:', service.translate('ዛሬ ጥሩ ቀን ነው።', 'am_to_om'))

# 6) upload the model
if '--upload' in sys.argv:
    from huggingface_hub import HfApi
    HfApi(token=os.environ['HF_WRITE_TOKEN']).upload_file(
        path_or_fileobj=str(slim), path_in_repo=SLIM, repo_id=REPO, repo_type='model')
    print('4. Uploaded to Hugging Face:', SLIM)
else:
    print('Not uploaded yet. Run again with --upload')