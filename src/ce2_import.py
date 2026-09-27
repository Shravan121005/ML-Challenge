"""Stage 3b (part 3): write the kit's scores (<WORK>/ce2_kit/ce2_scores.npy) back as
<part>_ce2.npy for train and test; stage 2 reads them as the ce2_* features
(NaN = not scored). Usage: python src/ce2_import.py"""
import os

import numpy as np

import pipeline
from config import WORK


def main():
    m = np.load(os.path.join(WORK, "ce2_map.npz"))
    sc = np.load(os.path.join(WORK, "ce2_kit", "ce2_scores.npy"))
    n_tr, n_te = int(m["n_tr"]), int(m["n_te"])
    assert len(sc) == n_tr + n_te, (len(sc), n_tr, n_te)
    for split, part, row, vals in (("train", m["part_tr"], m["row_tr"], sc[:n_tr]),
                                   ("test", m["part_te"], m["row_te"], sc[n_tr:])):
        for i, (p, _) in enumerate(pipeline.query_parts(split)):
            n = len(np.load(p.replace(".parquet", "_prob.npy"), mmap_mode="r"))
            arr = np.full(n, np.nan, np.float32)
            k = part == i
            arr[row[k]] = vals[k]
            np.save(p.replace(".parquet", "_ce2.npy"), arr)
        ok = np.isfinite(vals)
        print(f"{split}: {ok.sum():,} of {len(vals):,} band pairs scored ({ok.mean():.1%})")


if __name__ == "__main__":
    main()
