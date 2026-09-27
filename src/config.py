"""Shared paths and hyper-parameters."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "dataset")
# intermediate artefacts (safe to delete); ER_WORK lets a version run in its own folder
WORK = os.environ.get("ER_WORK") or os.path.join(ROOT, "work")
MODELS = os.path.join(ROOT, "models")
OUTPUT = os.path.join(ROOT, "output")

N_JOBS = int(os.environ.get("ER_JOBS") or min(8, os.cpu_count() or 1))
CHUNK = 250_000                            # rows per parallel work unit

# Blocking-token hashing
N_BUCKETS = 1 << 25                        # 33.5M hash buckets
# name word, concat name, address word, number_word bigram, sorted name, name word pair, address bigram,
# name char 4-gram, address-word char 4-gram, house number x name word, house number x address word,
# phonetic name-word skeleton
CHANNELS = ("n", "c", "a", "b", "s", "p", "d", "g", "h", "k", "m", "f")


def data_path(split: str, src: str) -> str:
    return os.path.join(DATA, split, f"{split}_{src}.tsv")


def xgb_train(params, dtrain_fn, rounds, **kw):
    """xgboost.train on the GPU, falling back to the CPU when the GPU is busy or
    out of memory (e.g. the cross-encoder is training at the same time).
    dtrain_fn builds the training matrix (it is rebuilt for the CPU retry)."""
    import xgboost as xgb
    try:
        return xgb.train(params, dtrain_fn(), rounds, **kw)
    except xgb.core.XGBoostError as e:
        if params.get("device") != "cuda":
            raise
        print(f"[xgb] GPU training failed ({str(e).splitlines()[0][:120]}); retrying on CPU", flush=True)
        return xgb.train({**params, "device": "cpu"}, dtrain_fn(), rounds, **kw)
