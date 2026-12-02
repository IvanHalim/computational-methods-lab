"""Create a clean, checksummed source ZIP; never includes caches or environments."""

import argparse
import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "artifacts",
    "build",
    "dist",
    ".ipynb_checkpoints",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT.parent / "Computational_Methods_Lab.zip"
    )
    args = parser.parse_args()
    paths = []
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if not path.is_file() or any(
            part in EXCLUDED or part.endswith(".egg-info") for part in relative.parts
        ):
            continue
        if path.suffix in {".pyc", ".pyo", ".zip"} or path.name == "SHA256SUMS.txt":
            continue
        paths.append(path)
    paths.sort()
    manifest = ROOT / "SHA256SUMS.txt"
    manifest.write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n"
            for p in paths
        ),
        encoding="utf-8",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        args.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for path in [*paths, manifest]:
            archive.write(path, Path("computational-methods-lab") / path.relative_to(ROOT))
    with zipfile.ZipFile(args.output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP integrity failure: {bad}")
    print(f"Created {args.output} ({args.output.stat().st_size:,} bytes; {len(paths) + 1} files)")


if __name__ == "__main__":
    main()
