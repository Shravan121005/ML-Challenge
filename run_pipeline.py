"""Runs the full pipeline and builds the submission zip."""
import os
import subprocess
import sys
import zipfile

TEAM = "team"
STEPS = [
    ["src/prepare.py", "train"],
    ["src/gt.py"],
    ["src/train.py"],
    ["src/predict.py"],            # also runs dataset/utils/validate_submission.py
]


def create_zip():
    zip_name = f"{TEAM}_submission.zip"
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as z:
        z.write("output/matching_results_v2.tsv", "output/matching_results.tsv")
        z.write("output/candidate_pairs_v2.tsv", "output/candidate_pairs.tsv")
        for f in sorted(os.listdir("src")):
            if f.endswith(".py"):
                z.write(os.path.join("src", f), f"code/business_entity_resolution/src/{f}")
        z.write("README.md", "code/business_entity_resolution/README.md")
        z.write("requirements.txt", "code/business_entity_resolution/requirements.txt")
        z.write("Documentation_template.md", "Documentation_template.md")
    print(f"Created {zip_name}")


if __name__ == "__main__":
    for step in STEPS:
        print(">>", " ".join(step), flush=True)
        subprocess.run([sys.executable, "-u", *step], check=True)
    create_zip()
