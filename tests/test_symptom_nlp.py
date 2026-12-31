import pytest

from app.symptom_nlp import extract_asserted_symptom_clauses
from app.symptom_nlp import match_vehicle_symptoms_semantically

@pytest.mark.parametrize(
    "description, expected",
    [
        (
            "The engine is making a rattling noise",
            ["The engine is making a rattling noise"],
        ),
        (
            "There is no engine knocking",
            [],
        ),
        (
            "The engine does not start properly",
            ["The engine does not start properly"],
        ),
        (
            "The engine is not making unusual noises",
            [],
        ),
        (
            "Everything seems normal today",
            [],
        ),
    ],
)
def test_extract_asserted_symptom_clauses(description, expected):
    assert extract_asserted_symptom_clauses(description) == expected

@pytest.mark.parametrize(
    "description, expected",
    [
        (
            "The brakes are fine but the engine is rattling",
            ["the engine is rattling"],
        ),
        (
            "The steering is fine but the tyres keep losing pressure",
            ["the tyres keep losing pressure"],
        ),
        (
            "The engine is not knocking but the brakes are squeaking",
            ["the brakes are squeaking"],
        ),
        (
            "The brakes do not feel soft",
            [],
        ),
        (
            "The steering is not stiff",
            [],
        ),
    ],
)
def test_extract_asserted_symptom_clauses_from_mixed_descriptions(
    description,
    expected,
):
    assert extract_asserted_symptom_clauses(description) == expected

@pytest.mark.parametrize(
    "description, expected_category",
    [
        (
            "The brake pedal feels soft and the car takes longer to stop",
            "Braking system",
        ),
        (
            "The engine is shaking and making unusual noises",
            "Engine",
        ),
        (
            "The steering wheel vibrates when driving",
            "Steering",
        ),
        (
            "The tyres keep losing air pressure",
            "Tyres and wheels",
        ),
        (
            "The car struggles to change gears",
            "Transmission",
        ),
    ],
)
def test_semantic_matching_returns_expected_category(
    description,
    expected_category,
):
    matches = match_vehicle_symptoms_semantically(
        description=description,
        timing="While driving",
    )

    assert matches
    assert matches[0]["fault_category"] == expected_category

@pytest.mark.parametrize(
    "description, expected_category",
    [
        (
            "The brake pedal feels soft and the car takes longer to stop",
            "Braking system",
        ),
        (
            "The engine is shaking and making unusual noises",
            "Engine",
        ),
        (
            "The steering wheel vibrates when driving",
            "Steering",
        ),
        (
            "The tyres keep losing air pressure",
            "Tyres and wheels",
        ),
        (
            "The car struggles to change gears",
            "Transmission",
        ),
    ],
)
def test_semantic_matching_returns_expected_category(
    description,
    expected_category,
):
    matches = match_vehicle_symptoms_semantically(
        description=description,
        timing="While driving",
    )

    assert matches
    assert matches[0]["fault_category"] == expected_category

    assert matches[0]["similarity_score"] >= 0.35
    assert matches[0]["matching_method"] == "semantic_similarity"
    assert matches[0]["matched_reference"]
    assert matches[0]["matched_symptom"]

@pytest.mark.parametrize(
    "description",
    [
        "There is no engine knocking",
        "The engine is not making unusual noises",
        "The brakes do not feel soft",
        "The steering is not stiff",
        "Everything seems normal today",
    ],
)
def test_semantic_matching_ignores_negated_symptoms(description):
    matches = match_vehicle_symptoms_semantically(
        description=description,
        timing="While driving",
    )

    assert matches == []

def test_semantic_matching_uses_only_asserted_symptoms():
    matches = match_vehicle_symptoms_semantically(
        description=(
            "The brakes are fine but "
            "the engine is making a rattling noise"
        ),
        timing="While driving",
    )

    assert matches
    assert matches[0]["fault_category"] == "Engine"
    assert matches[0]["matched_symptom"] == "the engine is making a rattling noise"

def test_semantic_matching_identifies_multiple_symptoms():
    matches = match_vehicle_symptoms_semantically(
        description=(
            "The engine is making a rattling noise "
            "and the tyres keep losing pressure"
        ),
        timing="While driving",
    )

    engine_match = next(
        match for match in matches
        if match["fault_category"] == "Engine"
    )

    tyre_match = next(
        match for match in matches
        if match["fault_category"] == "Tyres and wheels"
    )

    assert "engine" in engine_match["matched_symptom"].lower()
    assert "tyres" not in engine_match["matched_symptom"].lower()

    assert "tyres" in tyre_match["matched_symptom"].lower()
    assert "engine" not in tyre_match["matched_symptom"].lower()

def test_single_symptom_returns_only_one_primary_category():
    matches = match_vehicle_symptoms_semantically(
        "The brake pedal feels soft",
        "While driving",
    )

    assert len(matches) == 1
    assert matches[0]["fault_category"] == "Braking system"
    assert matches[0]["matched_symptom"] == (
        "The brake pedal feels soft"
    )

def test_multiple_symptoms_in_same_category_return_one_match():
    matches = match_vehicle_symptoms_semantically(
        "The brake pedal feels soft and the car takes longer to stop",
        "While driving",
    )

    braking_matches = [
        match
        for match in matches
        if match["fault_category"] == "Braking system"
    ]

    assert len(braking_matches) == 1
    assert braking_matches[0]["matched_symptom"] in [
        "The brake pedal feels soft",
        "the car takes longer to stop",
    ]