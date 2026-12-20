"""Build a lightweight code-only bundle zip (< 1 MB) for uploading to Google Colab."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ZIP = ROOT / "code_vul_colab_bundle.zip"

INCLUDE_PATHS = [
    "configs",
    "joern",
    "scripts/install_joern_colab.sh",
    "src",
    "tests",
    "predict.py",
    "app.py",
    "requirements_colab.txt",
    "requirements_local.txt",
    "colab_pipeline.ipynb",
    "README.md",
]

EXCLUDE_PARTS = {"__pycache__", ".pyc", ".pyo", ".pt", ".bin", ".dot", ".csv", ".zip", ".joblib"}


def should_include(path: Path) -> bool:
    if not path.is_file():
        return False
    if any(p == "__pycache__" for p in path.parts):
        return False
    if path.suffix in {".pyc", ".pyo", ".pt", ".bin", ".dot", ".joblib", ".zip"}:
        return False
    return True


def build_bundle() -> Path:
    if OUT_ZIP.exists():
        OUT_ZIP.unlink()

    added = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in INCLUDE_PATHS:
            target = ROOT / rel
            if not target.exists():
                print(f"  [SKIP missing] {rel}")
                continue
            if target.is_file():
                if should_include(target):
                    zf.write(target, arcname=rel)
                    added += 1
            else:
                for fp in sorted(target.rglob("*")):
                    if should_include(fp):
                        arc = fp.relative_to(ROOT).as_posix()
                        zf.write(fp, arcname=arc)
                        added += 1

    size_kb = OUT_ZIP.stat().st_size / 1024.0
    print(f"[Bundle] Created {OUT_ZIP.name}: {added} files, {size_kb:.1f} KB ({size_kb / 1024.0:.3f} MB)")
    assert size_kb < 1024.0, f"Bundle exceeded 1 MB limit! ({size_kb:.1f} KB)"
    return OUT_ZIP


if __name__ == "__main__":
    build_bundle()
