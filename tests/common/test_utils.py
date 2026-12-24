import pytest

from common.utils import validate_protein_sequence


def test_validate_protein_sequence():
    assert validate_protein_sequence("ACDEFG") is None
    with pytest.raises(ValueError):
        validate_protein_sequence("")
    with pytest.raises(ValueError):
        validate_protein_sequence("ACDX")
