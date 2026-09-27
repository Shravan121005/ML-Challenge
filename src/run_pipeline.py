"""Runs the whole pipeline end to end (the steps that produced the v8 submission).

  python src/run_pipeline.py [tag]            (default tag v8; run from the code root)

  1  translit.py            learn Indic-script -> Latin word dictionary from train pairs
  2  prepare.py train/test  normalise + hash blocking tokens
  3  gt.py                  align ground truth with prepared rows
  4  train.py               blocking, 5-fold stage 1, CE1 (MiniLM) train + OOF scores, stage 2
  5  predict.py             test: blocking, stage-1 scores, CE1 scores (interim outputs)
  6  ce2_export.py          CE2 (xlm-roberta) kit: training / scoring pairs
  7  ce2_kit.py             CE2 training + scoring on a CUDA GPU (run inside <WORK>/ce2_kit;
                            for v8 the kit was copied to a second machine)
  8  ce2_import.py          CE2 scores -> <part>_ce2.npy
  9  train.py --skip-stage1 --skip-ce          final stage 2 with CE1 + CE2 -> OOF F0.5
  10 predict.py ... --em                        final output/*_<tag>.tsv + official validator
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TAG = sys.argv[1] if len(sys.argv) > 1 else "v8"
WORK = os.environ.get("ER_WORK") or os.path.join(ROOT, "work")


def run(args, cwd=ROOT):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-u", *args], check=True, cwd=cwd)


def main():
    src = lambda f: os.path.join(HERE, f)
    run([src("translit.py")])
    run([src("prepare.py"), "train"])
    run([src("prepare.py"), "test"])
    run([src("gt.py")])
    run([src("train.py")])
    run([src("predict.py"), "--tag", TAG, "--skip-prepare"])
    run([src("ce2_export.py")])
    run(["ce2_kit.py", "all", "--train-minutes", "35", "--score-minutes", "80"], cwd=os.path.join(WORK, "ce2_kit"))
    run([src("ce2_import.py")])
    run([src("train.py"), "--skip-stage1", "--skip-ce"])
    run([src("predict.py"), "--tag", TAG, "--skip-prepare", "--skip-block", "--skip-score", "--skip-ce", "--em"])


if __name__ == "__main__":
    main()
