#!/usr/bin/env python3
"""
Clean subdirectories under refpaper:
1) Rename "<name>.pdf-<suffix>" -> "<name>"
2) Inside each subdirectory, remove everything except "full.md"
uv run clean_ref.py

"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def rename_target(name: str) -> str:
    marker = ".pdf-"
    if marker not in name:
        return name
    return name.split(marker, 1)[0]


def maybe_rename_dir(path: Path, dry_run: bool) -> Path:
    new_name = rename_target(path.name)
    if new_name == path.name:
        return path

    target = path.with_name(new_name)
    if target.exists():
        raise FileExistsError(
            f"Cannot rename '{path.name}' to '{new_name}': target already exists."
        )

    print(f"RENAME: {path.name} -> {new_name}")
    if not dry_run:
        path.rename(target)
    return target


def clean_dir(path: Path, dry_run: bool) -> None:
    for item in path.iterdir():
        if item.name == "full.md":
            continue
        if item.is_dir():
            print(f"DELETE DIR : {item}")
            if not dry_run:
                shutil.rmtree(item)
        else:
            print(f"DELETE FILE: {item}")
            if not dry_run:
                item.unlink()


def main() -> None:
    script_path = Path(__file__).resolve()
    default_root = script_path.parents[1] / "paper"

    parser = argparse.ArgumentParser(
        description="Rename and clean directories in refpaper."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help=f"Root directory to process (default: {default_root})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview operations without making changes.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.exists() or not root.is_dir():
        raise NotADirectoryError(f"Root is not a directory: {root}")

    print(f"ROOT: {root}")
    print(f"DRY RUN: {args.dry_run}")

    dirs = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name)

    renamed_dirs: list[Path] = []
    for d in dirs:
        renamed_dirs.append(maybe_rename_dir(d, args.dry_run))

    if args.dry_run:
        print("CLEAN PHASE (dry-run):")
        for renamed in sorted(renamed_dirs, key=lambda p: p.name):
            real_dir = next(
                (
                    original
                    for original in dirs
                    if rename_target(original.name) == renamed.name
                    or original.name == renamed.name
                ),
                renamed,
            )
            print(f"- {renamed.name}")
            clean_dir(real_dir, True)
        return

    print("CLEAN PHASE:")
    for d in sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name):
        print(f"- {d.name}")
        clean_dir(d, False)

    print("DONE")


if __name__ == "__main__":
    main()
