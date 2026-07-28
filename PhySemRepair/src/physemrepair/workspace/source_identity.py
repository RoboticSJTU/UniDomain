"""Deterministic identity for the executable source used by an experiment."""

from __future__ import annotations

import hashlib
from pathlib import Path

from physemrepair.artifacts import artifact_receipt, canonical_json


def build_source_manifest(project_root: Path) -> dict[str, object]:
    """Hash runtime Python/resources without including tests or outputs."""

    root = Path(project_root).expanduser().resolve()
    candidates: set[Path] = set()
    for package_root in (
        root / "src" / "physemrepair",
        root / "src" / "unidomain",
    ):
        if not package_root.is_dir():
            raise FileNotFoundError(package_root)
        candidates.update(package_root.rglob("*.py"))
        candidates.update(package_root.rglob("*.json"))
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        candidates.add(pyproject)

    source_files: list[Path] = []
    for path in candidates:
        if not path.is_file():
            continue
        resolved = path.resolve(strict=True)
        try:
            resolved.relative_to(root)
        except ValueError as error:
            raise ValueError(
                "Executable source resolves outside project_root: "
                f"{path}"
            ) from error
        source_files.append(path)

    files = [
        artifact_receipt(path, relative_to=root)
        for path in sorted(
            source_files,
            key=lambda item: item.relative_to(root).as_posix(),
        )
    ]
    tree_sha256 = hashlib.sha256(
        canonical_json(files).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": "physemrepair-source-manifest-v1",
        "tree_sha256": tree_sha256,
        "file_count": len(files),
        "total_size_bytes": sum(
            int(item["size_bytes"]) for item in files
        ),
        "files": files,
    }


__all__ = ["build_source_manifest"]
