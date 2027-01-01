"""Run NIST's published ACVP sample vectors for ML-KEM (FIPS 203).

A roundtrip test only shows that our encaps and decaps agree with each other.
These vectors show that they agree with the standard, byte for byte.
"""
from __future__ import annotations
import gzip
import json
from collections import Counter
from importlib.resources import files
from typing import Dict, List, Tuple

from .ml_kem import (
    _ml_kem_encaps_from_seed,
    _ml_kem_keygen_from_seeds,
    check_decapsulation_key,
    check_encapsulation_key,
    ml_kem_decaps,
)
from .params import ALL, MLKEMParams

_PARAMS = {p.name: p for p in ALL}


def load_groups() -> List[dict]:
    """Return the test groups: one per (parameter set, function)."""
    raw = (files("pqc_edu") / "vectors" / "ml_kem_fips203_acvp.json.gz").read_bytes()
    return json.loads(gzip.decompress(raw))["groups"]


def check_case(params: MLKEMParams, function: str, case: dict) -> bool:
    """Run one test case and compare with NIST's expected result."""
    def b(key: str) -> bytes:
        return bytes.fromhex(case[key])

    if function == "keyGen":
        return _ml_kem_keygen_from_seeds(params, b("d"), b("z")) == (b("ek"), b("dk"))
    if function == "encapsulation":
        return _ml_kem_encaps_from_seed(params, b("ek"), b("m")) == (b("k"), b("c"))
    if function == "decapsulation":
        return ml_kem_decaps(params, b("dk"), b("c")) == b("k")
    if function == "encapsulationKeyCheck":
        return check_encapsulation_key(params, b("ek")) == case["testPassed"]
    if function == "decapsulationKeyCheck":
        return check_decapsulation_key(params, b("dk")) == case["testPassed"]
    raise ValueError(f"unknown function {function!r}")


def run_all() -> Dict[Tuple[str, str], Tuple[int, int]]:
    """Return {(parameter set, function): (passed, total)} over all 240 cases."""
    passed: Counter = Counter()
    total: Counter = Counter()
    for group in load_groups():
        key = (group["parameterSet"], group["function"])
        for case in group["tests"]:
            total[key] += 1
            passed[key] += check_case(_PARAMS[key[0]], key[1], case)
    return {key: (passed[key], total[key]) for key in total}
