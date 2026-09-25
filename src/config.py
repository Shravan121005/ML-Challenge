"""Shared paths and hyper-parameters."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "dataset")
WORK = os.path.join(ROOT, "work")          # intermediate artefacts (safe to delete)
MODELS = os.path.join(ROOT, "models")
OUTPUT = os.path.join(ROOT, "output")

N_JOBS = min(8, os.cpu_count() or 1)
CHUNK = 250_000                            # rows per parallel work unit

# Blocking-token hashing
N_BUCKETS = 1 << 25                        # 33.5M hash buckets
# name word, concat name, address word, number_word bigram, sorted name, name word pair, address bigram
CHANNELS = ("n", "c", "a", "b", "s", "p", "d")


def data_path(split: str, src: str) -> str:
    return os.path.join(DATA, split, f"{split}_{src}.tsv")
