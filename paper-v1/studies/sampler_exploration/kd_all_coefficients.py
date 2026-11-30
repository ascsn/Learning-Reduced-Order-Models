"""Work in progress. All 37 numerical coefficients in the local neutron KD implementation."""

from __future__ import annotations

import numpy as np


NAMES = (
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

BASE = np.asarray([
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

# Log-ratio priors are deliberately local because several terms combine in
# each optical parameter and the deployed LROM was trained only inside the
# original 8/3/5 percent strength/radius/diffuseness box.
PRIOR_SIGMA = np.full(len(BASE), 0.015)
BOUNDS = np.full(len(BASE), 0.06)
OPTICAL_HALF_WIDTHS = np.asarray([
    .08, .03, .05, .08, .03, .05, .08, .03, .05,
    .08, .03, .05, .08, .03, .05,
])


def coefficient_values(parameters):
    return BASE * np.exp(np.asarray(parameters, float))


def kd_parameters(a, z, energy, parameters):
    """Evaluate all 15 local KD parameters from 37 log-coefficient shifts."""
    return kd_parameters_signed(a, z, energy, coefficient_values(parameters))


def kd_parameters_signed(a, z, energy, coefficients):
    """Evaluate the local KD potential from signed global coefficients."""
    return evaluate_signed_kd(a, z, energy, coefficients, np)


def evaluate_signed_kd(a, z, energy, coefficients, xp):
    """Evaluate common KD equations with NumPy or JAX array operations."""
    b = xp.asarray(coefficients, float)
    a = xp.asarray(a, float)
    z = xp.asarray(z, float)
    energy = xp.asarray(energy, float)
    delta = (a - 2.0 * z) / a
    ef = b[0] + b[1] * a
    offset = energy - ef
    offset2 = offset**2
    a_third = a ** (1.0 / 3.0)
    v1 = b[2] - b[3] * delta - b[4] * a
    v2 = b[5] - b[6] * a
    v3 = b[7] - b[8] * a
    vv = v1 * (1.0 - v2 * offset + v3 * offset2 - b[9] * offset**3)
    rv = (b[10] - b[11] / a_third) * a_third
    av = b[12] - b[13] * a
    w1 = b[14] + b[15] * a
    w2 = b[16] + b[17] * a
    wv = w1 * offset2 / (offset2 + w2**2)
    d1 = b[18] - b[19] * delta
    d2 = b[20] + b[21] / (1.0 + xp.exp(xp.clip((a - b[22]) / b[23], -700., 700.)))
    wd = d1 * offset2 / (offset2 + b[24] ** 2) * xp.exp(-d2 * offset)
    rd = (b[25] - b[26] * a_third) * a_third
    ad = b[27] - b[28] * a
    vso = (b[29] + b[30] * a) * xp.exp(-b[31] * offset)
    rso = (b[32] - b[33] / a_third) * a_third
    aso = xp.broadcast_to(b[34], xp.shape(a))
    wso = b[35] * offset2 / (offset2 + b[36] ** 2)
    return xp.stack([
        vv, rv, av, wv, rv, av, wd, rd, ad,
        vso, rso, aso, wso, rso, aso,
    ], axis=-1)
