#!/usr/bin/env python3
"""Build the current Jetson deployment folder and ZIP archive.

The bundle contains the live package, launchers, current model, VS Code entrypoint,
and operator documentation. Analysis and Windows-only harvesting tools remain in
the source repository because the Jetson does not need them for a live experiment.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
from typing import Iterable
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT.parent
DEFAULT_BUNDLE_NAME = "aviv_mating"

ROOT_FILES = (
    "README.md",
    "JETSON_START_HERE.md",
    "PROJECT_MASTER_HANDOFF.md",
    "experiment_launcher.py",
    "simple.py",
    "custom_experiment.py",
    "vibration_30s_after_first_5_then_8min_into_6th.py",
    "vibration_30s_after_each_except_8min_every_6th_overnight.py",
    "vibration_8min_into_odd_matings.py",
    "vibration_8min_into_even_matings.py",
    "vibration_8min_into_every_mating.py",
    "six_mating_vibration_optional_opto.py",
    "run_main.sh",
    "vibration_30s_after_first_5_then_8min_into_6th.sh",
    "vibration_30s_after_each_except_8min_every_6th_overnight.sh",
    "vibration_8min_into_odd_matings.sh",
    "vibration_8min_into_even_matings.sh",
    "vibration_8min_into_every_mating.sh",
    "six_mating_vibration_optional_opto.sh",
)

TREE_PREFIXES = (
    ".vscode/",
    "docs/",
    "mating_detector_v7/",
)

MODEL_FILES = (
    "models/NEWEST.pt",
    "models/NEWEST.pt.sha256",
    "models/README.md",
)


def _git(*arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _tracked_files() -> list[Path]:
    paths = [Path(line) for line in _git("ls-files").splitlines() if line]
    selected: list[Path] = []
    required = {Path(path) for path in (*ROOT_FILES, *MODEL_FILES)}

    for relative_path in paths:
        path_text = relative_path.as_posix()
        if relative_path in required or any(
            path_text.startswith(prefix) for prefix in TREE_PREFIXES
        ):
            selected.append(relative_path)

    missing = sorted(path.as_posix() for path in required - set(selected))
    if missing:
        raise FileNotFoundError(
            "Required bundle file(s) are not tracked: " + ", ".join(missing)
        )
    return sorted(selected)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_metadata(bundle_root: Path, source_files: Iterable[Path]) -> None:
    commit = _git("rev-parse", "HEAD")
    branch = _git("branch", "--show-current") or "(detached)"
    model_path = bundle_root / "models" / "NEWEST.pt"
    model_hash = _sha256(model_path)

    (bundle_root / "SOURCE_COMMIT.txt").write_text(
        "\n".join(
            (
                "Bundle: aviv_mating",
                f"Source commit: {commit}",
                f"Source branch: {branch}",
                f"Model: models/NEWEST.pt",
                f"Model SHA-256: {model_hash}",
                "",
            )
        ),
        encoding="utf-8",
    )

    manifest_paths = list(source_files) + [
        Path("SOURCE_COMMIT.txt"),
    ]
    manifest_lines = [
        f"{_sha256(bundle_root / relative_path)}  {relative_path.as_posix()}"
        for relative_path in sorted(manifest_paths)
    ]
    (bundle_root / "BUNDLE_MANIFEST.sha256").write_text(
        "\n".join(manifest_lines) + "\n",
        encoding="utf-8",
    )


def build_bundle(output_root: Path, bundle_name: str) -> tuple[Path, Path]:
    if not bundle_name or Path(bundle_name).name != bundle_name:
        raise ValueError("Bundle name must be one folder name.")

    dirty = _git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise RuntimeError(
            "Commit tracked changes before building so SOURCE_COMMIT.txt identifies "
            "the exact bundle contents."
        )

    output_root = output_root.expanduser().resolve()
    bundle_root = output_root / bundle_name
    zip_path = output_root / f"{bundle_name}.zip"

    if bundle_root.exists():
        shutil.rmtree(bundle_root)
    if zip_path.exists():
        zip_path.unlink()
    bundle_root.mkdir(parents=True)

    source_files = _tracked_files()
    for relative_path in source_files:
        source = PROJECT_ROOT / relative_path
        destination = bundle_root / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    _write_metadata(bundle_root, source_files)

    with zipfile.ZipFile(
        zip_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True,
    ) as archive:
        for path in sorted(bundle_root.rglob("*")):
            if path.is_file():
                archive.write(
                    path,
                    arcname=(Path(bundle_name) / path.relative_to(bundle_root)).as_posix(),
                )

    return bundle_root, zip_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the current live Jetson deployment folder and ZIP."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Destination directory (default: {DEFAULT_OUTPUT_ROOT})",
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_BUNDLE_NAME,
        help=f"Folder and ZIP base name (default: {DEFAULT_BUNDLE_NAME})",
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    bundle_root, zip_path = build_bundle(arguments.output_root, arguments.name)
    print(f"Built folder: {bundle_root}")
    print(f"Built ZIP:    {zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
