"""Builds <TEAM>_submission.zip in the structure required by the problem statement:

  output/matching_results.tsv, output/candidate_pairs.tsv      (from output/*_<tag>.tsv)
  code/business_entity_resolution/src/, README.md, requirements.txt
  Documentation_template.md

Usage: python make_submission.py [tag]      (default v8)
"""
import os
import sys
import zipfile

TEAM = "caffeinatedXcoders"
TAG = sys.argv[1] if len(sys.argv) > 1 else "v8"
ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = "code/business_entity_resolution"


def main():
    files = [(f"output/matching_results_{TAG}.tsv", "output/matching_results.tsv"),
             (f"output/candidate_pairs_{TAG}.tsv", "output/candidate_pairs.tsv")]
    files += [(f"src/{f}", f"{CODE}/src/{f}") for f in sorted(os.listdir(os.path.join(ROOT, "src")))
              if f.endswith(".py")]
    files += [("models/indic_dict.json", f"{CODE}/models/indic_dict.json"),
              ("README.md", f"{CODE}/README.md"),
              ("requirements.txt", f"{CODE}/requirements.txt"),
              ("Documentation_template.md", "Documentation_template.md")]
    out = os.path.join(ROOT, f"{TEAM}_submission.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for src, dst in files:
            z.write(os.path.join(ROOT, src), dst)
            print(f"  {dst}")
    print(f"created {out} ({os.path.getsize(out) / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()
