"""Run the coursework notebook in a separate workspace on Colab or Kaggle."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import urllib.request
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
CLEANING = ROOT / "artifacts" / "data_cleaning"
RUNS = ("M1_frozen", "M2_finetune", "M3_weighted")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_data(archive, data_root):
    evidence = json.loads((CLEANING / "release_verification.json").read_text())
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        pending = archive.with_suffix(".part")
        print(f"Downloading PlantSeg v7 ({evidence['archive_bytes']:,} bytes)", flush=True)
        with urllib.request.urlopen(evidence["download_url"], timeout=120) as response:
            with pending.open("wb") as stream:
                shutil.copyfileobj(response, stream)
        if pending.stat().st_size != evidence["archive_bytes"] or sha256(pending) != evidence["archive_sha256"]:
            raise RuntimeError(f"Downloaded archive failed verification: {pending}")
        pending.replace(archive)
    elif archive.stat().st_size != evidence["archive_bytes"] or sha256(archive) != evidence["archive_sha256"]:
        raise RuntimeError(f"Archive failed PlantSeg v7 verification: {archive}")

    print("PlantSeg v7 archive SHA-256 verified.", flush=True)
    with ZipFile(archive) as z:
        for entry in z.infolist():
            path = PurePosixPath(entry.filename)
            if path.parts[:2] != ("plantseg", "images") and path != PurePosixPath("plantseg/Metadata.csv"):
                continue
            if entry.is_dir():
                continue
            if ".." in path.parts or "\\" in entry.filename or ":" in entry.filename:
                raise RuntimeError(f"Unexpected archive path: {entry.filename}")
            dest = data_root.joinpath(*path.parts[1:])
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(entry) as source, dest.open("wb") as target:
                shutil.copyfileobj(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("checkpoint", "train"), default="checkpoint")
    parser.add_argument("--archive", type=Path, default=ROOT / "plantseg.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced")
    args = parser.parse_args()
    output = args.output.resolve()
    archive = args.archive.resolve()
    # A fresh output directory keeps both the reference results and new results intact.
    output.mkdir(parents=True, exist_ok=False)
    prepare_data(archive, output / "plantseg")

    clean = output / "artifacts" / "data_cleaning"
    shutil.copytree(CLEANING, clean)
    checksums = json.loads((clean / "checksums.json").read_text())
    for name in ("clean_manifest.csv", "class_mapping.csv"):
        if sha256(clean / name) != checksums[name]:
            raise RuntimeError(f"Frozen input checksum mismatch: {name}")

    reference_dir = ROOT / "artifacts" / "final_evaluation"
    if args.mode == "checkpoint":
        selection = json.loads((reference_dir / "selection.json").read_text(encoding="utf-8"))
        for run in RUNS:
            source = ROOT / "artifacts" / "baseline" / run
            if sha256(source / "best_model.pt") != selection["runs"][run]["checkpoint_sha256"]:
                raise RuntimeError(f"Checkpoint checksum mismatch: {run}")
            target = output / "artifacts" / "baseline" / run
            target.mkdir(parents=True)
            for filename in ("best_model.pt", "config.json", "history.csv"):
                shutil.copy2(source / filename, target / filename)

    import matplotlib
    matplotlib.use("Agg")
    notebook = json.loads((ROOT / "AIP_CW2.ipynb").read_text(encoding="utf-8-sig"))
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    by_section = {}
    for cell in cells:
        for line in cell["source"][:3]:
            head = line.removeprefix("# ").split(".", 1)[0]
            if head.isdecimal():
                by_section[int(head)] = cell

    os.chdir(output)
    namespace = {"__name__": "__main__"}
    sections = [8, 9, 10, 11, 12]
    if args.mode == "train":
        sections += [13, 16, 17, 18, 19, 20, 21]
    sections += [22, 23, 24]
    for title, cell in [
        *((f"setup {i}", cell) for i, cell in enumerate(cells[:3], 1)),
        *((f"section {i}", by_section[i]) for i in sections),
    ]:
        print(f"Running {title}", flush=True)
        exec(compile("".join(cell["source"]), f"AIP_CW2.ipynb [{title}]", "exec"), namespace)

    if args.mode == "checkpoint":
        pd = namespace["pd"]
        expected = pd.read_csv(reference_dir / "test_comparison.csv")
        actual = namespace["test_comparison_df"]
        columns = ["macro_f1", "accuracy", "balanced_accuracy"]
        if not actual.drop(columns=columns).equals(expected.drop(columns=columns)):
            raise RuntimeError("Reproduced experiment names, selection or sample counts differ.")
        print("Reference and regenerated results (numeric difference):")
        print((actual.set_index("experiment")[columns] - expected.set_index("experiment")[columns]).to_string())
    print(f"Results: {output / 'artifacts' / 'final_evaluation'}")


if __name__ == "__main__":
    main()
