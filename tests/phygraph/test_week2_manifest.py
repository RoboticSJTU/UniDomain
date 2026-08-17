import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from unidomain.phygraph.week2_manifest import (
    Week2Manifest,
    load_week2_manifest,
    verify_week2_assets,
)

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "phygraph" / "week2_manifest.json"


@pytest.mark.dataset
def test_repository_week2_manifest_is_hash_locked():
    manifest = load_week2_manifest(MANIFEST)

    verified = verify_week2_assets(manifest, ROOT)

    assert set(verified) == {"combination_16", "desktop_16", "kitchen_12"}


def test_manifest_rejects_instruction_leakage():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    data["protocol"]["instruction_supplied"] = True

    with pytest.raises(ValidationError):
        Week2Manifest.model_validate(data)


def test_manifest_rejects_ambiguous_path_base():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    data["scenes"][0]["image"] = "../tasks/task.jpg"

    with pytest.raises(ValidationError, match="repository-relative"):
        Week2Manifest.model_validate(data)


def test_asset_verification_detects_tampering(tmp_path):
    image = tmp_path / "image.jpg"
    oracle = tmp_path / "oracle.json"
    image.write_bytes(b"image")
    oracle.write_text("{}", encoding="utf-8")
    manifest = Week2Manifest.model_validate(
        {
            "protocol": {},
            "scenes": [
                {
                    "scene_id": "scene1",
                    "source_task": "Task-1",
                    "image": "image.jpg",
                    "image_sha256": "0" * 64,
                    "oracle": "oracle.json",
                    "oracle_sha256": "0" * 64,
                    "gold_scope": "image_only",
                    "scored_relations": [
                        {
                            "kind": "direct_support",
                            "subject": "object1",
                            "target": "surface1",
                        }
                    ],
                }
            ],
        }
    )

    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_week2_assets(manifest, tmp_path)


def test_manifest_requires_an_explicit_executable_relation_whitelist():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    del data["scenes"][0]["scored_relations"]

    with pytest.raises(ValidationError, match="scored_relations"):
        Week2Manifest.model_validate(data)


@pytest.mark.dataset
def test_asset_verification_rejects_whitelist_entries_absent_from_oracle():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    data["scenes"][0]["scored_relations"][0]["target"] = "ghost_surface"
    manifest = Week2Manifest.model_validate(data)

    with pytest.raises(ValueError, match="absent from Oracle"):
        verify_week2_assets(manifest, ROOT)
