"""Byte-exact checks against NIST's vectors and against an independent implementation."""
import os

import pytest

from pqc_edu.acvp import check_case, load_groups
from pqc_edu.ml_kem import (
    _ml_kem_keygen_from_seeds,
    ml_kem_decaps,
    ml_kem_encaps,
    ml_kem_keygen,
)
from pqc_edu.params import ALL, ML_KEM_768

_PARAMS = {p.name: p for p in ALL}
_GROUPS = load_groups()


def test_all_240_vectors_are_present():
    assert sum(len(g["tests"]) for g in _GROUPS) == 240


@pytest.mark.parametrize("group", _GROUPS, ids=lambda g: f"{g['parameterSet']}-{g['function']}")
def test_nist_acvp(group):
    params = _PARAMS[group["parameterSet"]]
    failed = [c["tcId"] for c in group["tests"] if not check_case(params, group["function"], c)]
    assert failed == []


def test_interop_with_pyca_cryptography():
    mlkem = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.mlkem")
    d, z = os.urandom(32), os.urandom(32)
    ek, dk = _ml_kem_keygen_from_seeds(ML_KEM_768, d, z)
    theirs = mlkem.MLKEM768PrivateKey.from_seed_bytes(d + z)
    assert theirs.public_key().public_bytes_raw() == ek
    K, ct = theirs.public_key().encapsulate()
    assert ml_kem_decaps(ML_KEM_768, dk, ct) == K
    K, ct = ml_kem_encaps(ML_KEM_768, ek)
    assert theirs.decapsulate(ct) == K


def test_malformed_inputs_are_rejected():
    ek, dk = ml_kem_keygen(ML_KEM_768)
    _, ct = ml_kem_encaps(ML_KEM_768, ek)
    with pytest.raises(ValueError):
        ml_kem_encaps(ML_KEM_768, b"\xff" * 384 + ek[384:])  # coefficients >= q
    with pytest.raises(ValueError):
        ml_kem_decaps(ML_KEM_768, dk[:-33] + bytes([dk[-33] ^ 1]) + dk[-32:], ct)  # wrong H(ek)
    with pytest.raises(ValueError):
        ml_kem_decaps(ML_KEM_768, dk, ct[:-1])
