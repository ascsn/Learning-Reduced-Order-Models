"""Small, self-contained helpers for the published neutron KDUQ ensemble.

The 37-column coefficient table committed beside the notebooks is a compact
translation of the public KDUQ Federal JSON files distributed with jitR.  The
ordering below is the ordering used by the neutron Koning--Delaroche
implementation in this repository.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

COEFFICIENT_NAMES = (
    "E_F constant", "E_F A slope",
    "V1 constant", "V1 asymmetry", "V1 A slope",
    "V2 constant", "V2 A slope", "V3 constant", "V3 A slope", "V cubic",
    "rV constant", "rV A^(-1/3)", "aV constant", "aV A slope",
    "W1 constant", "W1 A slope", "W2 constant", "W2 A slope",
    "D1 constant", "D1 asymmetry", "D2 constant", "D2 sigmoid amplitude",
    "D2 sigmoid center", "D2 sigmoid width", "D denominator",
    "rD constant", "rD A^(1/3)", "aD constant", "aD A slope",
    "Vso constant", "Vso A slope", "Vso E slope",
    "rso constant", "rso A^(-1/3)", "aso constant",
    "Wso strength", "Wso denominator",
)

CANONICAL = np.asarray([
    -11.2814, 0.02646,
    59.30, 21.0, 0.024,
    0.007228, 1.48e-6, 1.994e-5, 2.0e-8, 7.0e-9,
    1.3039, 0.4054, 0.6778, 1.487e-4,
    12.195, 0.0167, 73.55, 0.0795,
    16.0, 16.0, 0.0180, 0.003802, 156.0, 8.0, 11.5,
    1.3424, 0.01585, 0.5446, 1.656e-4,
    5.922, 0.0030, 0.0040, 1.1854, 0.647, 0.59,
    -3.1, 160.0,
])

OPTICAL_NAMES = (
    "Vv", "Rv", "av", "Wv", "RWv", "aWv", "Wd", "Rd", "ad",
    "Vso", "Rso", "aso", "Wso", "RWso", "aWso",
)


def load_federal_coefficients() -> np.ndarray:
    """Load the public 416-member Federal neutron coefficient ensemble."""
    frame = pd.read_csv(DATA / "kduq_federal_neutron_coefficients.csv")
    values = frame.loc[:, COEFFICIENT_NAMES].to_numpy(float)
    if values.shape != (416, 37):
        raise RuntimeError(f"expected (416, 37), found {values.shape}")
    return values


def optical_parameters(coefficients, a, z, energy):
    """Map global coefficients to the 15 local KD optical parameters."""
    b = np.atleast_2d(np.asarray(coefficients, float))
    a = np.asarray(a, float)[None, :]
    z = np.asarray(z, float)[None, :]
    energy = np.asarray(energy, float)[None, :]
    delta = (a - 2.0 * z) / a
    ef = b[:, 0:1] + b[:, 1:2] * a
    offset = energy - ef
    offset2 = offset**2
    a_third = a ** (1.0 / 3.0)
    v1 = b[:, 2:3] - b[:, 3:4] * delta - b[:, 4:5] * a
    v2 = b[:, 5:6] - b[:, 6:7] * a
    v3 = b[:, 7:8] - b[:, 8:9] * a
    vv = v1 * (1.0 - v2 * offset + v3 * offset2 - b[:, 9:10] * offset**3)
    rv = (b[:, 10:11] - b[:, 11:12] / a_third) * a_third
    av = b[:, 12:13] - b[:, 13:14] * a
    w1 = b[:, 14:15] + b[:, 15:16] * a
    w2 = b[:, 16:17] + b[:, 17:18] * a
    wv = w1 * offset2 / (offset2 + w2**2)
    d1 = b[:, 18:19] - b[:, 19:20] * delta
    argument = np.clip((a - b[:, 22:23]) / b[:, 23:24], -700.0, 700.0)
    d2 = b[:, 20:21] + b[:, 21:22] / (1.0 + np.exp(argument))
    wd = d1 * offset2 / (offset2 + b[:, 24:25] ** 2) * np.exp(-d2 * offset)
    rd = (b[:, 25:26] - b[:, 26:27] * a_third) * a_third
    ad = b[:, 27:28] - b[:, 28:29] * a
    vso = (b[:, 29:30] + b[:, 30:31] * a) * np.exp(-b[:, 31:32] * offset)
    rso = (b[:, 32:33] - b[:, 33:34] / a_third) * a_third
    aso = np.broadcast_to(b[:, 34:35], vv.shape)
    wso = b[:, 35:36] * offset2 / (offset2 + b[:, 36:37] ** 2)
    target = vv.shape
    rv, av, wv, rd, ad, vso, rso, aso, wso = [
        np.broadcast_to(value, target)
        for value in (rv, av, wv, rd, ad, vso, rso, aso, wso)
    ]
    return np.stack(
        [vv, rv, av, wv, rv, av, wd, rd, ad, vso, rso, aso, wso, rso, aso],
        axis=-1,
    )


def exact_curves(coefficients, a: int, z: int, energy: float, angles):
    """Evaluate exact Numerov cross sections for one case.

    This intentionally uses the full-order solver rather than the LROM: none
    of the 416 published vectors remains inside the current emulator box over
    the complete calibration corpus.
    """
    from lrom.problem import ScatteringProblem

    angles = np.asarray(angles, float)
    problem = ScatteringProblem(
        potential="kd_neutron", target_a=a, target_z=z, lab_energy=energy,
        l_max=36, mesh_points=800, s_max=14.0 * np.pi,
        matching_s=12.0 * np.pi, target_binding_energy=None,
    )
    local = optical_parameters(coefficients, [a], [z], [energy])[:, 0]
    curves = np.empty((len(local), len(angles)))
    for index, omega in enumerate(local):
        sample = dict(zip(OPTICAL_NAMES, map(float, omega)))
        sample.update(A=a, Z=z, E=energy)
        curves[index] = problem.cross_section(sample, angles)
    return curves


def central_intervals(curves: np.ndarray) -> np.ndarray:
    """Return 2.5, 16, 50, 84, and 97.5 percent pointwise quantiles."""
    return np.quantile(np.asarray(curves, float), [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
