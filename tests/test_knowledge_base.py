
import json

import pytest

from app.knowledge_base import validate


@pytest.fixture
def knowledge_base_files(tmp_path, monkeypatch):
    """Create temporary knowledge-base files for testing."""

    faults = {
        "schema_version": "1.0",
        "faults": [
            {
                "fault_id": "BRK-001",
                "component_ids": ["CMP-BRK-001"]
            }
        ]
    }

    components = {
        "schema_version": "1.0",
        "components": [
            {
                "component_id": "CMP-BRK-001",
                "related_fault_ids": ["BRK-001"]
            }
        ]
    }

    faults_file = tmp_path / "faults.json"
    components_file = tmp_path / "components.json"

    faults_file.write_text(json.dumps(faults), encoding="utf-8")
    components_file.write_text(json.dumps(components), encoding="utf-8")

    monkeypatch.setattr(validate, "FAULTS_FILE", faults_file)
    monkeypatch.setattr(validate, "COMPONENTS_FILE", components_file)

    return faults, components, faults_file, components_file


def test_valid_knowledge_base_passes(knowledge_base_files):
    errors = validate.validate_knowledge_base()

    assert errors == []


def test_duplicate_fault_ids_are_detected(knowledge_base_files):
    faults, _, faults_file, _ = knowledge_base_files

    faults["faults"].append({
        "fault_id": "BRK-001",
        "component_ids": ["CMP-BRK-001"]
    })

    faults_file.write_text(json.dumps(faults), encoding="utf-8")

    errors = validate.validate_knowledge_base()

    assert "Duplicate fault IDs found." in errors


def test_duplicate_component_ids_are_detected(knowledge_base_files):
    _, components, _, components_file = knowledge_base_files

    components["components"].append({
        "component_id": "CMP-BRK-001",
        "related_fault_ids": ["BRK-001"]
    })

    components_file.write_text(
        json.dumps(components),
        encoding="utf-8"
    )

    errors = validate.validate_knowledge_base()

    assert "Duplicate component IDs found." in errors


def test_unknown_component_reference_is_detected(knowledge_base_files):
    faults, _, faults_file, _ = knowledge_base_files

    faults["faults"][0]["component_ids"] = ["CMP-UNKNOWN"]

    faults_file.write_text(json.dumps(faults), encoding="utf-8")

    errors = validate.validate_knowledge_base()

    assert any("references unknown component" in error for error in errors)


def test_unknown_fault_reference_is_detected(knowledge_base_files):
    _, components, _, components_file = knowledge_base_files

    components["components"][0]["related_fault_ids"] = ["BRK-UNKNOWN"]

    components_file.write_text(
        json.dumps(components),
        encoding="utf-8"
    )

    errors = validate.validate_knowledge_base()

    assert any("references unknown fault" in error for error in errors)


def test_inconsistent_relationship_is_detected(knowledge_base_files):
    _, components, _, components_file = knowledge_base_files

    components["components"][0]["related_fault_ids"] = []

    components_file.write_text(
        json.dumps(components),
        encoding="utf-8"
    )

    errors = validate.validate_knowledge_base()

    assert any("Relationship mismatch" in error for error in errors)
