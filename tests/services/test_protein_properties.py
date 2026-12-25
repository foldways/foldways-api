import pytest

from services.protein_properties import (
    ProteinProperties,
    SequenceProperties,
    aggregate_sequence_properties,
    calculate_aliphatic_index,
    calculate_boman_index,
    calculate_liabilities,
    score_sequence,
)


def test_calculate_aliphatic_index():
    assert calculate_aliphatic_index("AVIL") == pytest.approx(292.5)


def test_calculate_boman_index():
    assert calculate_boman_index("LI") == pytest.approx(4.92)


def test_calculate_liabilities():
    assert calculate_liabilities("NGSDPMW") == {
        "deamidation_sites": 1,
        "isomerization_sites": 0,
        "nglyc_sequons": 1,
        "protease_sites": 1,
        "methionine_oxidation_sites": 1,
        "tryptophan_oxidation_sites": 1,
    }


def test_score_sequence():
    result = score_sequence("ACDEFGHIKL")
    assert isinstance(result, SequenceProperties)
    assert result.length == 10


def test_aggregate_sequence_properties():
    sequences = ["ACDEFGHIKL", "MNPQRSTVWY"]
    per_sequence = [score_sequence(seq) for seq in sequences]
    result = aggregate_sequence_properties(sequences, per_sequence)
    assert isinstance(result, ProteinProperties)
