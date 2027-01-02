import numpy as np
from app.services.diagnostic_engine import (
    get_faults_for_categories,
    get_components_for_faults,
    load_knowledge_base,
    rank_faults_by_symptoms,
)


def test_load_knowledge_base_returns_faults_and_components():
    faults, components = load_knowledge_base()

    assert faults
    assert components
    assert "BRK-001" in faults
    assert "CMP-BRK-001" in components


def test_get_faults_for_braking_category():
    faults = get_faults_for_categories([
        {"fault_category": "Braking system"}
    ])

    assert faults
    assert all(
        fault["system"] == "Braking system"
        for fault in faults
    )


def test_get_faults_filters_by_powertrain():
    faults = get_faults_for_categories(
        [{"fault_category": "Braking system"}],
        powertrain_type="petrol",
    )

    assert faults
    assert all(
        "petrol" in [
            powertrain.casefold()
            for powertrain in fault["powertrain_types"]
        ]
        for fault in faults
    )


def test_get_faults_returns_empty_for_unknown_category():
    faults = get_faults_for_categories([
        {"fault_category": "Unknown system"}
    ])

    assert faults == []


def test_get_components_for_faults_returns_unique_components():
    faults, _ = load_knowledge_base()

    matching_faults = [
        faults["BRK-001"],
        faults["BRK-002"],
    ]

    components = get_components_for_faults(matching_faults)
    component_ids = [
        component["component_id"]
        for component in components
    ]

    assert component_ids
    assert len(component_ids) == len(set(component_ids))
    assert "CMP-BRK-001" in component_ids

    import numpy as np
from unittest.mock import patch


class MockSentenceModel:
    def encode(
        self,
        sentences,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        embeddings = {
            "The brakes squeal when slowing down. This occurs: While braking.": [1.0, 0.0],
            "There is a grinding noise during braking. This occurs: While braking.": [0.9, 0.1],
            "Squealing or squeaking when braking": [1.0, 0.0],
            "Grinding or scraping noise during braking": [0.9, 0.1],
            "Brake pedal feels soft": [0.0, 1.0],
        }

        return np.array([
            embeddings.get(
                sentence,
                embeddings.get(
                    sentence[0].upper() + sentence[1:],
                    [0.0, 0.0],
                ),
            )
            for sentence in sentences
        ])


def test_rank_faults_by_symptoms_ranks_matching_fault_first():
    faults, _ = load_knowledge_base()

    candidate_faults = [
        faults["BRK-001"],
        faults["BRK-002"],
    ]

    with patch(
        "app.services.diagnostic_engine.load_sentence_model",
        return_value=MockSentenceModel(),
    ):
        results = rank_faults_by_symptoms(
            description=(
                "The brakes squeal when slowing down, "
                "and there is a grinding noise during braking."
            ),
            timing="While braking",
            candidate_faults=candidate_faults,
        )

    assert results
    assert results[0]["fault_id"] == "BRK-001"
    assert results[0]["ranking_score"] > 0
    assert results[0]["matched_symptoms"]


def test_rank_faults_returns_empty_without_candidates():
    results = rank_faults_by_symptoms(
        description="The brakes squeal when slowing down.",
        timing="While braking",
        candidate_faults=[],
    )

    assert results == []


def test_rank_faults_returns_empty_without_asserted_symptoms():
    faults, _ = load_knowledge_base()

    results = rank_faults_by_symptoms(
        description="The brakes are fine and working normally.",
        timing="While braking",
        candidate_faults=[faults["BRK-001"]],
    )

    assert results == []


def test_rank_faults_returns_structured_evidence():
    faults, _ = load_knowledge_base()

    candidate_faults = [
        faults["BRK-001"],
    ]

    class EvidenceMockModel:
        def encode(
            self,
            sentences,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ):
            embeddings = []

            for sentence in sentences:
                if "brakes squeal" in sentence.casefold():
                    embeddings.append([1.0, 0.0])
                elif "squealing or squeaking" in sentence.casefold():
                    embeddings.append([1.0, 0.0])
                else:
                    embeddings.append([0.0, 1.0])

            return np.array(embeddings)

    with patch(
        "app.services.diagnostic_engine.load_sentence_model",
        return_value=EvidenceMockModel(),
    ):
        results = rank_faults_by_symptoms(
            description="The brakes squeal when slowing down.",
            timing="While braking",
            candidate_faults=candidate_faults,
        )

    assert results

    result = results[0]

    assert result["fault_id"] == "BRK-001"
    assert "matched_evidence" in result
    assert result["matched_evidence"]

    matched = result["matched_evidence"][0]

    assert matched["relationship"] == "associated"
    assert matched["evidence_id"] == "BRK-001-E02"
    assert matched["explanation"]
    assert matched["source_ids"]

def test_direct_evidence_ranks_above_associated_evidence():
    from unittest.mock import patch

    class EqualSimilarityModel:
        def encode(self, sentences, convert_to_numpy=True, **kwargs):
            return np.array([[1.0, 0.0] for _ in sentences])

    test_faults = [
        {
            "fault_id": "TEST-001",
            "name": "Direct evidence fault",
            "symptom_evidence": [
                {
                    "evidence_id": "DIRECT-001",
                    "symptom": "The brake pedal feels unusual",
                    "relationship": "direct",
                    "explanation": "Direct evidence example",
                    "source_ids": ["SRC-001"],
                    "limitations": [],
                }
            ],
            "diagnostic_checks": [],
            "possible_causes": [],
        },
        {
            "fault_id": "TEST-002",
            "name": "Associated evidence fault",
            "symptom_evidence": [
                {
                    "evidence_id": "ASSOCIATED-001",
                    "symptom": "The brake pedal feels unusual",
                    "relationship": "associated",
                    "explanation": "Associated evidence example",
                    "source_ids": ["SRC-001"],
                    "limitations": [],
                }
            ],
            "diagnostic_checks": [],
            "possible_causes": [],
        },
    ]

    with patch(
        "app.services.diagnostic_engine.load_sentence_model",
        return_value=EqualSimilarityModel(),
    ):
        results = rank_faults_by_symptoms(
            "The brake pedal feels unusual",
            "While driving",
            test_faults,
        )

    assert len(results) == 2
    assert results[0]["fault_id"] == "TEST-001"
    assert results[1]["fault_id"] == "TEST-002"
    assert results[0]["ranking_score"] > results[1]["ranking_score"]

def test_associated_evidence_ranks_above_nonspecific_evidence():
    from unittest.mock import patch

    class EqualSimilarityModel:
        def encode(self, sentences, convert_to_numpy=True, **kwargs):
            return np.array([[1.0, 0.0] for _ in sentences])

    test_faults = [
        {
            "fault_id": "TEST-003",
            "name": "Nonspecific evidence fault",
            "symptom_evidence": [
                {
                    "evidence_id": "NONSPECIFIC-001",
                    "symptom": "The brake pedal feels unusual",
                    "relationship": "nonspecific",
                    "explanation": "Nonspecific evidence example",
                    "source_ids": ["SRC-001"],
                    "limitations": [],
                }
            ],
            "diagnostic_checks": [],
            "possible_causes": [],
        },
        {
            "fault_id": "TEST-004",
            "name": "Associated evidence fault",
            "symptom_evidence": [
                {
                    "evidence_id": "ASSOCIATED-002",
                    "symptom": "The brake pedal feels unusual",
                    "relationship": "associated",
                    "explanation": "Associated evidence example",
                    "source_ids": ["SRC-001"],
                    "limitations": [],
                }
            ],
            "diagnostic_checks": [],
            "possible_causes": [],
        },
    ]

    with patch(
        "app.services.diagnostic_engine.load_sentence_model",
        return_value=EqualSimilarityModel(),
    ):
        results = rank_faults_by_symptoms(
            "The brake pedal feels unusual",
            "While driving",
            test_faults,
        )

    assert len(results) == 2
    assert results[0]["fault_id"] == "TEST-004"
    assert results[1]["fault_id"] == "TEST-003"
    assert results[0]["ranking_score"] > results[1]["ranking_score"]


def test_duplicate_evidence_is_not_counted_twice():
    from unittest.mock import patch

    class EqualSimilarityModel:
        def encode(self, sentences, convert_to_numpy=True, **kwargs):
            return np.array([[1.0, 0.0] for _ in sentences])

    duplicate_evidence = {
        "evidence_id": "DUPLICATE-001",
        "symptom": "The brakes make a squealing noise",
        "relationship": "associated",
        "explanation": "Brake noise may be associated with this fault.",
        "source_ids": ["SRC-001"],
        "limitations": [],
    }

    test_faults = [
        {
            "fault_id": "TEST-005",
            "name": "Duplicate evidence fault",
            "symptom_evidence": [
                duplicate_evidence,
                duplicate_evidence.copy(),
            ],
            "diagnostic_checks": [],
            "possible_causes": [],
        }
    ]

    with patch(
        "app.services.diagnostic_engine.load_sentence_model",
        return_value=EqualSimilarityModel(),
    ):
        results = rank_faults_by_symptoms(
            "The brakes make a squealing noise",
            "While driving",
            test_faults,
        )

    assert len(results) == 1
    assert len(results[0]["matched_evidence"]) == 1
    assert results[0]["matched_evidence"][0]["evidence_id"] == "DUPLICATE-001"
    assert results[0]["supporting_symptom_count"] == 1


def test_rank_faults_rejects_evidence_below_similarity_threshold():
    from unittest.mock import patch

    class WeakSimilarityModel:
        def encode(self, sentences, convert_to_numpy=True, **kwargs):
            embeddings = []

            for sentence in sentences:
                if "brake" in sentence.lower():
                    embeddings.append([0.0, 1.0])
                else:
                    embeddings.append([1.0, 0.0])

            return np.array(embeddings)

    test_faults = [
        {
            "fault_id": "TEST-006",
            "name": "Brake pad fault",
            "symptom_evidence": [
                {
                    "evidence_id": "WEAK-001",
                    "symptom": "The brake pads are worn",
                    "relationship": "direct",
                    "explanation": "Brake pad inspection evidence.",
                    "source_ids": ["SRC-001"],
                    "limitations": [],
                }
            ],
            "diagnostic_checks": [],
            "possible_causes": [],
        }
    ]

    with patch(
        "app.services.diagnostic_engine.load_sentence_model",
        return_value=WeakSimilarityModel(),
    ):
        results = rank_faults_by_symptoms(
            "The engine is making an unusual noise",
            "While driving",
            test_faults,
        )

    assert results == []
