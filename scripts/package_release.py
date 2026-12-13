"""Write a portable teaching distribution and SHA-256 manifest from project inputs."""

import argparse
import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = (
    "README.md",
    "LICENSE",
    "CONTRIBUTING.md",
    "IMPROVEMENT_REPORT.md",
    "VALIDATION_REPORT.md",
    "THIRD_PARTY_NOTICES.md",
    "pyproject.toml",
    "requirements-tested.txt",
    "MANIFEST.in",
    ".gitattributes",
    ".gitignore",
    ".github/workflows/validate.yml",
)
# Each glob addresses one release directory. Never walk the checkout or a venv.
PATTERNS = (
    "src/cml/*.py",
    "scripts/*.py",
    "tests/test_*.py",
    "docs/*.md",
    "docs/notebook_catalog.json",
    "notebooks/[0-9][0-9]_*.ipynb",
    "book/index.html",
    "book/[0-9][0-9]_*.html",
    "book/assets/*LICENSE",
    "book/assets/mathjax/LICENSE",
    "book/assets/mathjax/tex-svg-full.js",
    "book/assets/mathjax/a11y/assistive-mml.js",
)
EVIDENCE_FILES = (
    "baseline.json",
    "experiment_summary.json",
    "numerical_studies.json",
    "extended_studies.json",
    "notebook_execution.json",
    "reproducibility.json",
    "inventory.json",
    "pytest.txt",
    "pytest.xml",
    "lint.txt",
    "pip_check.txt",
    "html_integrity.json",
    "browser.json",
    "build.txt",
    "wheel_install.txt",
    "wheel_smoke.json",
)


def release_files(root):
    paths = {root / name for name in ROOT_FILES}
    paths.update(root / "evidence" / name for name in EVIDENCE_FILES)
    for pattern in PATTERNS:
        paths.update(root.glob(pattern))
    for path in sorted(paths):
        if not path.is_file():
            raise FileNotFoundError(path)
        relative = path.relative_to(root)
        if any((root / parent).is_symlink() for parent in (relative, *relative.parents)):
            raise ValueError(f"release input is a symbolic link: {relative}")
        if path.stem.lower() in {"credentials", "secrets", "token", "password", "private_key"}:
            raise ValueError(f"unexpected private file in release inputs: {relative}")
        yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts" / "Computational_Methods_Lab.zip"
    )
    args = parser.parse_args()
    paths = list(release_files(ROOT))
    manifest = ROOT / "SHA256SUMS.txt"
    if args.output.resolve() in {*paths, manifest}:
        parser.error("choose a ZIP destination distinct from the release inputs")
    manifest.write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n"
            for p in paths
        ),
        encoding="utf-8",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w") as archive:
        for path in [*paths, manifest]:
            # Fixed timestamps/permissions make an unchanged tree repack byte-for-byte.
            info = zipfile.ZipInfo("computational-methods-lab/" + path.relative_to(ROOT).as_posix())
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(
                info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
            )
    with zipfile.ZipFile(args.output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP integrity failure: {bad}")
    print(f"Created {args.output} ({args.output.stat().st_size:,} bytes, {len(paths) + 1} files)")


if __name__ == "__main__":
    main()
