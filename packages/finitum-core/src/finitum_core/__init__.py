# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

""":mod:`finitum_core`: Zero-dependency constructive rational dimensional algebra,
exact IEEE-754 stagnation/erasure bounds, and SHA-256 proof provenance.
"""

from finitum_core.ieee754 import (
    BF16,
    BOLTZMANN_J_PER_K,
    FP16,
    FP32,
    FP64,
    TF32,
    FloatFormat,
    PrecisionDiagnostic,
    analyze_addition,
    landauer_heat_joules,
    stagnation_threshold,
    ulp_dyadic,
)
from finitum_core.provenance import (
    ArtifactProvenance,
    LeanCertificateRef,
    canonical_json,
    sha256_bytes,
    sha256_file,
    sha256_json,
)
from finitum_core.units import (
    CURRENT,
    DIMENSIONLESS,
    LENGTH,
    MASS,
    TEMPERATURE,
    TIME,
    Dimension,
    PiGroup,
    QuantitySpec,
    buckingham_pi_basis,
)

__all__ = [
    "BF16",
    "BOLTZMANN_J_PER_K",
    "CURRENT",
    "DIMENSIONLESS",
    "FP16",
    "FP32",
    "FP64",
    "LENGTH",
    "MASS",
    "TEMPERATURE",
    "TF32",
    "TIME",
    "ArtifactProvenance",
    "Dimension",
    "FloatFormat",
    "LeanCertificateRef",
    "PiGroup",
    "PrecisionDiagnostic",
    "QuantitySpec",
    "analyze_addition",
    "buckingham_pi_basis",
    "canonical_json",
    "landauer_heat_joules",
    "sha256_bytes",
    "sha256_file",
    "sha256_json",
    "stagnation_threshold",
    "ulp_dyadic",
]
