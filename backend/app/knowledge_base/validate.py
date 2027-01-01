
import json
from pathlib import Path


KNOWLEDGE_BASE_DIR = Path(__file__).parent

FAULTS_FILE = KNOWLEDGE_BASE_DIR / "faults.json"
COMPONENTS_FILE = KNOWLEDGE_BASE_DIR / "components.json"


def load_json_file(file_path: Path) -> dict:
    """Load a JSON knowledge-base file."""
    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_knowledge_base() -> list[str]:
    """Validate IDs and relationships across the knowledge-base files."""

    errors = []

    faults_data = load_json_file(FAULTS_FILE)
    components_data = load_json_file(COMPONENTS_FILE)

    faults = faults_data.get("faults", [])
    components = components_data.get("components", [])

    fault_ids = [fault.get("fault_id") for fault in faults]
    component_ids = [
        component.get("component_id") for component in components
    ]

    # Check for missing and duplicate IDs.
    if any(not fault_id for fault_id in fault_ids):
        errors.append("One or more faults are missing a fault_id.")

    if any(not component_id for component_id in component_ids):
        errors.append("One or more components are missing a component_id.")

    if len(fault_ids) != len(set(fault_ids)):
        errors.append("Duplicate fault IDs found.")

    if len(component_ids) != len(set(component_ids)):
        errors.append("Duplicate component IDs found.")

    fault_id_set = set(fault_ids) - {None, ""}
    component_id_set = set(component_ids) - {None, ""}

    # Check that every fault references existing components.
    for fault in faults:
        fault_id = fault.get("fault_id")

        for component_id in fault.get("component_ids", []):
            if component_id not in component_id_set:
                errors.append(
                    f"Fault {fault_id} references unknown component "
                    f"{component_id}."
                )

    # Check that every component references existing faults.
    for component in components:
        component_id = component.get("component_id")

        for fault_id in component.get("related_fault_ids", []):
            if fault_id not in fault_id_set:
                errors.append(
                    f"Component {component_id} references unknown fault "
                    f"{fault_id}."
                )

    # Check that relationships are consistent in both files.
    for fault in faults:
        fault_id = fault.get("fault_id")

        for component_id in fault.get("component_ids", []):
            matching_components = [
                component for component in components
                if component.get("component_id") == component_id
            ]

            for component in matching_components:
                if fault_id not in component.get("related_fault_ids", []):
                    errors.append(
                        f"Relationship mismatch: fault {fault_id} references "
                        f"component {component_id}, but the component does "
                        f"not reference the fault."
                    )

    for component in components:
        component_id = component.get("component_id")

        for fault_id in component.get("related_fault_ids", []):
            matching_faults = [
                fault for fault in faults
                if fault.get("fault_id") == fault_id
            ]

            for fault in matching_faults:
                if component_id not in fault.get("component_ids", []):
                    errors.append(
                        f"Relationship mismatch: component {component_id} "
                        f"references fault {fault_id}, but the fault does "
                        f"not reference the component."
                    )

    return errors


if __name__ == "__main__":
    validation_errors = validate_knowledge_base()

    if validation_errors:
        print("Knowledge-base validation FAILED:\n")

        for error in validation_errors:
            print(f"- {error}")

        raise SystemExit(1)

    print("Knowledge-base validation PASSED.")
    print("All fault and component IDs are unique.")
    print("All references point to existing records.")
    print("All relationships are consistent.")
