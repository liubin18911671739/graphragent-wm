# -*- coding: utf-8 -*-
"""GraphRAGent-WM experiment configuration."""
import os
from pathlib import Path

GPU_HOST = "server@100.75.203.102"
GITHUB_OWNER = "liubin18911671739"
GITHUB_REPO = "graphragent-wm"

if Path("/data/workspace").exists():
    WORKSPACE = Path("/data/workspace/graphragent-wm")
else:
    WORKSPACE = Path(__file__).resolve().parent.parent / "workspace"

CORPUS_DIR = WORKSPACE / "corpus"
RESULTS_DIR = WORKSPACE / "results"
LOGS_DIR = WORKSPACE / "logs"
CODE_DIR = WORKSPACE / "code"

for d in [CORPUS_DIR, RESULTS_DIR, LOGS_DIR, CODE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(WORKSPACE.parent / "huggingface_cache"))

NOVELS = [
    {"id": "luotuo", "title": "骆驼祥子", "lang": "zh", "chapters": 24},
    {"id": "pride", "title": "傲慢与偏见", "lang": "en", "chapters": 61},
    {"id": "notre", "title": "巴黎圣母院", "lang": "fr", "chapters": 59},
    {"id": "crime", "title": "罪与罚", "lang": "ru", "chapters": 42},
]

STATE_DIM = 64
HIDDEN_DIM = 128
HISTORY_K = 3
SEED = 42
BATCH_SIZE = 32
EPOCHS = 50