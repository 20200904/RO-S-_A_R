"""Package the human-detection dataset and the training code for Google Colab.

  .venv/bin/python scripts/package_human_dataset.py [--out data/human_dataset_colab.tar]

The tar holds data/human_episodes/, data/human_manifest.json, data/human_splits.json and the
files the training script needs (no MuJoCo needed on Colab). The episode files are already
compressed, so the tar is not. The dataset is verified against the manifest before packing,
and the tar's own SHA-256 is written next to it.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perception.data import HumanData  # noqa: E402
from sim.scene import load_config  # noqa: E402

CODE = ["configs/perception.yaml", "perception/__init__.py", "perception/data.py", "perception/models.py",
        "perception/metrics.py", "scripts/train_perception.py", "notebooks/train_perception_colab.ipynb"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "human_dataset_colab.tar")
    a = ap.parse_args()
    hd = HumanData(load_config("perception.yaml"))
    ds = hd.verify()
    print("dataset_sha256 verified:", ds, flush=True)

    def norm(ti: tarfile.TarInfo) -> tarfile.TarInfo:      # reproducible tar: no owner or time
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = ""
        ti.mtime = 0
        return ti
    with tarfile.open(a.out, "w") as tar:
        for rel in CODE + ["data/human_manifest.json", "data/human_splits.json"]:
            tar.add(ROOT / rel, arcname=rel, filter=norm)
        for e in hd.manifest["episodes"]:
            for name in sorted(e["files"]):
                tar.add(hd.root / name, arcname=f"data/human_episodes/{name}", filter=norm)
    h = hashlib.sha256()
    with open(a.out, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    Path(str(a.out) + ".sha256").write_text(f"{h.hexdigest()}  {a.out.name}\n")
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.0f} MB), sha256 {h.hexdigest()}")


if __name__ == "__main__":
    main()
