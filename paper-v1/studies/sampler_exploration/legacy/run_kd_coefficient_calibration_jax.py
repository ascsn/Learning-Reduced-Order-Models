"""Work in progress: historical four-coefficient KD calibration on JAX."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from kd_all_coefficients import (
    BASE as ALL_BASE, OPTICAL_HALF_WIDTHS as ALL_OPTICAL_HALF_WIDTHS,
)


AMU = 931.49410242
HBAR_C = 197.3269804
MASS_PION_INVERSE_FM = np.sqrt(0.5)
BASE = np.asarray([21.0, 0.024, 0.007228, 0.0180])


def load_array(archive, name, dtype=None):
    value = archive[name]
    if dtype is not None:
        value = value.astype(dtype)
    return jax.device_put(value)


def diagnostics(chains):
    """Return split-Rhat and a conservative initial-positive-sequence ESS."""
    draws, n_chains, n_parameters = chains.shape
    half = draws // 2
    split = np.concatenate([chains[:half], chains[-half:]], axis=1)
    n = split.shape[0]
    means = split.mean(axis=0)
    variances = split.var(axis=0, ddof=1)
    within = variances.mean(axis=0)
    between = n * means.var(axis=0, ddof=1)
    variance = (n - 1.0) / n * within + between / n
    rhat = np.sqrt(variance / within)
    ess = np.empty(n_parameters)
    centered = split - split.mean(axis=0, keepdims=True)
    for p in range(n_parameters):
        denominator = np.sum(centered[:, :, p] ** 2, axis=0)
        rho_sum = 0.0
        previous_pair = np.inf
        for lag in range(1, min(n - 1, 1000), 2):
            pair = 0.0
            for offset in (0, 1):
                current_lag = lag + offset
                numerator = np.sum(
                    centered[:-current_lag, :, p]
                    * centered[current_lag:, :, p], axis=0
                )
                pair += float(np.mean(numerator / np.maximum(denominator, 1e-300)))
            pair = min(pair, previous_pair)
            if pair <= 0.0:
                break
            rho_sum += pair
            previous_pair = pair
        ess[p] = split.shape[0] * split.shape[1] / max(1.0 + 2.0 * rho_sum, 1.0)
    return rhat, ess


def build_model(archive, parameterization="four", optical_box="hard"):
    case_a = load_array(archive, "case_a", np.float64)
    case_z = load_array(archive, "case_z", np.float64)
    case_energy = load_array(archive, "case_energy", np.float64)
    observation_case = load_array(archive, "observation_case", np.int32)
    legendre = load_array(archive, "legendre", np.float64)
    associated = load_array(archive, "associated", np.float64)
    observed = load_array(archive, "observed", np.float64)
    sigma = load_array(archive, "sigma", np.float64)
    has_correlated_normalization = "record_index" in archive.files
    if has_correlated_normalization:
        record_index = load_array(archive, "record_index", np.int32)
        normalization_fraction = load_array(
            archive, "normalization_fraction", np.float64
        )
        record_count = int(np.max(np.asarray(archive["record_index"]))) + 1
    prior_sigma = load_array(archive, "prior_sigma", np.float64)
    bounds = load_array(archive, "bounds", np.float64)
    local_optical_center = (
        jax.device_put(load_array(archive, "local_optical_center", np.float64))
        if parameterization in ("local", "local_per_case") else None
    )
    windows = []
    for index in range(3):
        indices = np.asarray(archive[f"w{index}_case_indices"], dtype=np.int32)
        if not len(indices):
            continue
        window = {"indices": jax.device_put(indices)}
        for name in [
            "spins", "selected_s", "selected_reference", "feature_scales",
            "auxiliary_reference", "matrices", "vectors",
            "boundary_reference", "boundary_vectors", "derivative_reference",
            "derivative_vectors", "h_minus", "h_plus", "dh_minus",
            "dh_plus", "plus_indices", "minus_indices",
        ]:
            source = archive[f"w{index}_{name}"]
            if np.iscomplexobj(source):
                dtype = np.complex128
            elif np.issubdtype(source.dtype, np.integer):
                dtype = np.int32
            else:
                dtype = np.float64
            window[name] = jax.device_put(source.astype(dtype))
        windows.append(window)

    reduced_mass = AMU * case_a / (case_a + 1.0)
    com_energy = case_energy * case_a / (case_a + 1.0)
    wave_number = jnp.sqrt(2.0 * reduced_mass * com_energy) / HBAR_C
    controls = jnp.stack([case_a, case_z, case_energy], axis=-1)
    # Infer the reduced dimension from the packed deployment so the JAX
    # likelihood works for retrained LROMs rather than assuming b=14.
    identity = jnp.eye(windows[0]["matrices"].shape[-1], dtype=jnp.complex128)
    plus_indices = windows[0]["plus_indices"]
    minus_indices = windows[0]["minus_indices"]

    def kd_parameters(parameters):
        if parameterization == "local":
            # Direct per-case optical-potential calibration.  Parameters are
            # logarithmic shifts of the 15 physical Woods--Saxon quantities
            # around a supplied global-potential prediction.
            return local_optical_center[None] * jnp.exp(parameters[:, None, :])
        if parameterization == "local_per_case":
            # One independent 15-parameter logarithmic shift for every
            # target-energy case. This supports a single differentiable,
            # vectorized optimization of all local curves.
            shifts = parameters.reshape(parameters.shape[0], len(case_a), 15)
            return local_optical_center[None] * jnp.exp(shifts)
        if parameterization in ("all", "all_direct"):
            # ``all`` is the historical local log-ratio parameterization used
            # by our calibration code.  ``all_direct`` accepts the 37 physical
            # KD coefficients themselves.  The latter is essential for
            # propagating the published KDUQ ensemble: several weak KD
            # coefficients change sign in that ensemble and therefore cannot
            # be represented as BASE * exp(shift).
            b = (
                parameters
                if parameterization == "all_direct"
                else jnp.asarray(ALL_BASE)[None, :] * jnp.exp(parameters)
            )
            a = case_a[None, :]
            z = case_z[None, :]
            energy = case_energy[None, :]
            delta = (a - 2.0 * z) / a
            ef = b[:, 0:1] + b[:, 1:2] * a
            offset = energy - ef
            offset2 = offset**2
            a_third = a ** (1.0 / 3.0)
            v1 = b[:, 2:3] - b[:, 3:4] * delta - b[:, 4:5] * a
            v2 = b[:, 5:6] - b[:, 6:7] * a
            v3 = b[:, 7:8] - b[:, 8:9] * a
            vv = v1 * (
                1.0 - v2 * offset + v3 * offset2 - b[:, 9:10] * offset**3
            )
            rv = (b[:, 10:11] - b[:, 11:12] / a_third) * a_third
            av = b[:, 12:13] - b[:, 13:14] * a
            w1 = b[:, 14:15] + b[:, 15:16] * a
            w2 = b[:, 16:17] + b[:, 17:18] * a
            wv = w1 * offset2 / (offset2 + w2**2)
            d1 = b[:, 18:19] - b[:, 19:20] * delta
            d2 = b[:, 20:21] + b[:, 21:22] / (
                1.0 + jnp.exp((a - b[:, 22:23]) / b[:, 23:24])
            )
            wd = d1 * offset2 / (offset2 + b[:, 24:25] ** 2) * jnp.exp(-d2 * offset)
            rd = (b[:, 25:26] - b[:, 26:27] * a_third) * a_third
            ad = b[:, 27:28] - b[:, 28:29] * a
            vso = (b[:, 29:30] + b[:, 30:31] * a) * jnp.exp(-b[:, 31:32] * offset)
            rso = (b[:, 32:33] - b[:, 33:34] / a_third) * a_third
            aso = jnp.broadcast_to(b[:, 34:35], vv.shape)
            wso = b[:, 35:36] * offset2 / (offset2 + b[:, 36:37] ** 2)
            target_shape = vv.shape
            rv, av, wv, rd, ad, vso, rso, aso, wso = [
                jnp.broadcast_to(value, target_shape)
                for value in (rv, av, wv, rd, ad, vso, rso, aso, wso)
            ]
            return jnp.stack([
                vv, rv, av, wv, rv, av, wd, rd, ad,
                vso, rso, aso, wso, rso, aso,
            ], axis=-1)
        coefficient = jnp.asarray(BASE)[None, :] * jnp.exp(parameters)
        c_delta, c_a, c_energy, c_surface = [coefficient[:, i:i + 1] for i in range(4)]
        a = case_a[None, :]
        z = case_z[None, :]
        energy = case_energy[None, :]
        delta = (a - 2.0 * z) / a
        ef = -11.2814 + 0.02646 * a
        a_third = a ** (1.0 / 3.0)
        offset = energy - ef
        offset2 = offset**2
        v1 = 59.30 - c_delta * delta - c_a * a
        v2 = c_energy - 1.48e-6 * a
        v3 = 1.994e-5 - 2.0e-8 * a
        vv = v1 * (1.0 - v2 * offset + v3 * offset2 - 7.0e-9 * offset**3)
        rv = (1.3039 - 0.4054 / a_third) * a_third
        av = 0.6778 - 1.487e-4 * a
        w1 = 12.195 + 0.0167 * a
        w2 = 73.55 + 0.0795 * a
        wv = w1 * offset2 / (offset2 + w2**2)
        d1 = 16.0 - 16.0 * delta
        d2 = c_surface + 0.003802 / (1.0 + jnp.exp((a - 156.0) / 8.0))
        wd = d1 * offset2 / (offset2 + 11.5**2) * jnp.exp(-d2 * offset)
        rd = (1.3424 - 0.01585 * a_third) * a_third
        ad = 0.5446 - 1.656e-4 * a
        vso = (5.922 + 0.0030 * a) * jnp.exp(-0.0040 * offset)
        rso = (1.1854 - 0.647 / a_third) * a_third
        aso = jnp.broadcast_to(0.59, a.shape)
        wso = -3.1 * offset2 / (offset2 + 160.0**2)
        target_shape = vv.shape
        rv, av, wv, rd, ad, vso, rso, aso, wso = [
            jnp.broadcast_to(value, target_shape)
            for value in (rv, av, wv, rd, ad, vso, rso, aso, wso)
        ]
        return jnp.stack([
            vv, rv, av, wv, rv, av, wd, rd, ad,
            vso, rso, aso, wso, rso, aso,
        ], axis=-1)

    def form(radius, radius_value, diffuseness):
        x = jnp.clip((radius - radius_value) / diffuseness, -80.0, 80.0)
        return 1.0 / (1.0 + jnp.exp(x))

    def derivative(radius, radius_value, diffuseness):
        x = jnp.clip((radius - radius_value) / diffuseness, -80.0, 80.0)
        exponential = jnp.exp(x)
        return -(exponential / diffuseness) / (1.0 + exponential) ** 2

    def window_s_matrices(omega, window):
        indices = window["indices"]
        local_omega = omega[:, indices]
        local_k = wave_number[indices]
        local_e = com_energy[indices]
        radius = window["selected_s"][None, None, :, :] / local_k[None, :, None, None]
        parameter = local_omega[:, :, None, None, :]
        vv, rv, av = parameter[..., 0], parameter[..., 1], parameter[..., 2]
        wv, rwv, awv = parameter[..., 3], parameter[..., 4], parameter[..., 5]
        wd, rd, ad = parameter[..., 6], parameter[..., 7], parameter[..., 8]
        vso, rso, aso = parameter[..., 9], parameter[..., 10], parameter[..., 11]
        wso, rwso, awso = parameter[..., 12], parameter[..., 13], parameter[..., 14]
        central = (
            -vv * form(radius, rv, av) - 1j * wv * form(radius, rwv, awv)
            + 4j * ad * wd * derivative(radius, rd, ad)
        )
        spin_factor = 0.5 * window["spins"][None, None, :, None]
        spin = spin_factor / MASS_PION_INVERSE_FM**2 * (
            vso * derivative(radius, rso, aso) / radius
            + 1j * wso * derivative(radius, rwso, awso) / radius
        )
        raw = (central + spin) / local_e[None, :, None, None]
        raw = raw - window["selected_reference"][None, None]
        control_values = controls[indices, None, :] - window["auxiliary_reference"][None]
        control_values = jnp.broadcast_to(
            control_values[None], (omega.shape[0], len(indices), raw.shape[2], 3)
        )
        features = jnp.concatenate([raw, control_values], axis=-1)
        features = features / window["feature_scales"][None, None]
        systems = identity + jnp.einsum("bkcf,cfij->bkcij", features, window["matrices"])
        right_sides = jnp.einsum("bkcf,cfi->bkci", features, window["vectors"])
        systems_single = systems.astype(jnp.complex64)
        rhs_single = right_sides.astype(jnp.complex64)
        coordinates = jnp.linalg.solve(
            systems_single, rhs_single[..., None]
        )[..., 0].astype(jnp.complex128)
        residual = right_sides - jnp.einsum("bkcij,bkcj->bkci", systems, coordinates)
        correction = jnp.linalg.solve(
            systems_single, residual.astype(jnp.complex64)[..., None]
        )[..., 0].astype(jnp.complex128)
        coordinates = coordinates + correction
        values = window["boundary_reference"] + jnp.einsum(
            "ci,bkci->bkc", window["boundary_vectors"], coordinates
        )
        derivatives = window["derivative_reference"] + jnp.einsum(
            "ci,bkci->bkc", window["derivative_vectors"], coordinates
        )
        log_derivative = derivatives / values
        return -(
            window["dh_minus"] - log_derivative * window["h_minus"]
        ) / (window["dh_plus"] - log_derivative * window["h_plus"])

    def predictions(parameters):
        omega = kd_parameters(parameters)
        all_s = jnp.zeros(
            (parameters.shape[0], len(case_a), len(windows[0]["spins"])),
            dtype=jnp.complex128,
        )
        for window in windows:
            all_s = all_s.at[:, window["indices"], :].set(window_s_matrices(omega, window))
        plus = all_s[:, :, plus_indices]
        minus = all_s[:, :, minus_indices]
        ells = jnp.arange(plus.shape[-1], dtype=jnp.float64)
        coefficient_a = (ells + 1.0) * (plus - 1.0) + ells * (minus - 1.0)
        coefficient_b = (plus - minus).at[..., 0].set(0.0)
        selected_a = coefficient_a[:, observation_case]
        selected_b = coefficient_b[:, observation_case]
        selected_k = wave_number[observation_case]
        amplitude_a = jnp.einsum("bnl,ln->bn", selected_a, legendre) / (2j * selected_k[None])
        amplitude_b = jnp.einsum("bnl,ln->bn", selected_b, associated) / (2j * selected_k[None])
        return 10.0 * (jnp.abs(amplitude_a) ** 2 + jnp.abs(amplitude_b) ** 2)

    def log_posterior(parameters):
        prediction = predictions(parameters)
        if has_correlated_normalization:
            # Analytically marginalize one Gaussian multiplicative
            # normalization nuisance per experimental angular distribution.
            # C = diag(sigma^2) + tau^2 m m^T; the expressions below are the
            # Sherman--Morrison quadratic form and determinant lemma.
            raw_residual = prediction - observed[None]
            inverse_variance = 1.0 / sigma[None] ** 2
            weighted_prediction = prediction * inverse_variance
            base_quadratic = jnp.sum(raw_residual**2 * inverse_variance, axis=1)
            projection = jnp.zeros(
                (parameters.shape[0], record_count), dtype=jnp.float64
            ).at[:, record_index].add(weighted_prediction * raw_residual)
            prediction_norm = jnp.zeros_like(projection).at[:, record_index].add(
                weighted_prediction * prediction
            )
            tau2 = normalization_fraction[None] ** 2
            denominator = 1.0 + tau2 * prediction_norm
            correction = jnp.sum(tau2 * projection**2 / denominator, axis=1)
            log_determinant = jnp.sum(jnp.log(denominator), axis=1)
            likelihood = -0.5 * (
                base_quadratic - correction + log_determinant
            )
        else:
            residual = (prediction - observed[None]) / sigma[None]
            likelihood = -0.5 * jnp.sum(residual**2, axis=1)
        prior = -0.5 * jnp.sum((parameters / prior_sigma[None]) ** 2, axis=1)
        valid = jnp.all(jnp.abs(parameters) <= bounds[None], axis=1)
        if parameterization in ("all", "all_direct", "local", "local_per_case"):
            omega = kd_parameters(parameters)
            if "optical_center" in archive.files:
                optical_center = load_array(archive, "optical_center", np.float64)
                optical_half_widths = load_array(
                    archive, "optical_half_widths", np.float64
                )
                normalized_shift = jnp.abs(
                    omega / optical_center[None] - 1.0
                ) / optical_half_widths[None, None, :]
            else:
                canonical = kd_parameters(jnp.zeros((1, len(ALL_BASE))))[0]
                normalized_shift = jnp.abs(
                    omega / canonical[None] - 1.0
                ) / jnp.asarray(ALL_OPTICAL_HALF_WIDTHS)[None, None, :]
            if optical_box == "hard":
                valid = valid & jnp.all(normalized_shift <= 0.98, axis=(1, 2))
            elif optical_box == "soft":
                prior = prior - 1e5 * jnp.sum(
                    jnp.maximum(normalized_shift - 0.95, 0.0) ** 2,
                    axis=(1, 2),
                )
        return jnp.where(valid, likelihood + prior, -jnp.inf)

    return predictions, log_posterior


def main(chains, steps, burn, seed, resume):
    jax.config.update("jax_enable_x64", True)
    root = Path(__file__).resolve().parent
    output = Path(os.environ.get("LROM_FOUR_COEFFICIENT_RUN_DIR",
                                root / "global_diagnostics/kd_coefficient_bayesian_calibration"))
    archive = np.load(output / "jax_payload.npz", allow_pickle=False)
    truth = np.asarray(archive["truth_parameters"], float)
    bounds = np.asarray(archive["bounds"], float)
    predictions, log_posterior = build_model(archive)

    prediction_one = jax.jit(predictions)
    gpu_truth = np.asarray(prediction_one(jnp.asarray(truth[None])))[0]
    reference = np.load(output / "truth_emulator_validation.npz")["prediction"]
    sigma = np.asarray(archive["sigma"], float)
    verification = {
        "maximum_sigma_difference": float(np.max(np.abs(gpu_truth - reference) / sigma)),
        "rms_sigma_difference": float(np.sqrt(np.mean(((gpu_truth - reference) / sigma) ** 2))),
    }
    if verification["maximum_sigma_difference"] > 1e-3:
        raise RuntimeError(f"JAX likelihood verification failed: {verification}")
    print("JAX/CPU verification", verification, flush=True)

    scalar = lambda x: log_posterior(x[None])[0]
    value_and_gradient = jax.jit(jax.value_and_grad(scalar))
    value_and_gradient(jnp.zeros(4))[0].block_until_ready()

    evaluations = 0
    def objective(x):
        nonlocal evaluations
        value, gradient = value_and_gradient(jnp.asarray(x))
        evaluations += 1
        return -float(value), -np.asarray(gradient, float)

    start = time.perf_counter()
    optimization = minimize(
        objective, np.zeros(4), jac=True, method="L-BFGS-B",
        bounds=list(zip(-bounds, bounds)), options={"maxiter": 150, "ftol": 1e-11},
    )
    map_seconds = time.perf_counter() - start
    map_estimate = np.asarray(optimization.x)
    # L-BFGS's low-rank inverse can be much too broad for this sharply curved
    # posterior.  Four central differences of the already-compiled gradient
    # give the actual local curvature cheaply and reliably.
    hessian = np.empty((4, 4), float)
    difference_step = 1e-4
    for column in range(4):
        displacement = np.zeros(4)
        displacement[column] = difference_step
        _, gradient_plus = objective(map_estimate + displacement)
        _, gradient_minus = objective(map_estimate - displacement)
        hessian[:, column] = (
            gradient_plus - gradient_minus
        ) / (2.0 * difference_step)
    hessian = 0.5 * (hessian + hessian.T)
    curvature, eigenvectors = np.linalg.eigh(hessian)
    curvature = np.clip(curvature, max(float(np.max(curvature)) * 1e-10, 1e-8), None)
    inverse_hessian = (eigenvectors * (1.0 / curvature)) @ eigenvectors.T
    print(
        "MAP", map_estimate, "truth", truth, "seconds", map_seconds,
        "curvature", curvature, flush=True,
    )

    checkpoint = output / "mcmc_checkpoint.npz"
    rng = np.random.default_rng(seed)
    compiled_batch = jax.jit(log_posterior)
    if resume and checkpoint.exists():
        saved = np.load(checkpoint)
        history = list(saved["samples"])
        current = saved["current"]
        current_logp = saved["current_logp"]
        scale = float(saved["scale"])
        accepted_total = saved["accepted_total"].astype(int)
        start_step = len(history)
        rng.bit_generator.state = json.loads(str(saved["rng_state"]))
    else:
        chol = np.linalg.cholesky(inverse_hessian + 1e-12 * np.eye(4))
        current = map_estimate + 0.20 * rng.normal(size=(chains, 4)) @ chol.T
        current = np.clip(current, -0.98 * bounds, 0.98 * bounds)
        current_logp = np.array(compiled_batch(jnp.asarray(current)), copy=True)
        history = []
        scale = 2.38 / np.sqrt(4.0)
        accepted_total = np.zeros(chains, int)
        start_step = 0
    proposal_chol = np.linalg.cholesky(inverse_hessian + 1e-12 * np.eye(4))
    recent_accepted = 0
    recent_trials = 0
    sampling_start = time.perf_counter()
    for step in range(start_step, steps):
        proposal = current + scale * rng.normal(size=(chains, 4)) @ proposal_chol.T
        proposal_logp = np.asarray(compiled_batch(jnp.asarray(proposal)))
        accept = np.log(rng.random(chains)) < (proposal_logp - current_logp)
        current[accept] = proposal[accept]
        current_logp[accept] = proposal_logp[accept]
        accepted_total += accept
        recent_accepted += int(np.sum(accept))
        recent_trials += chains
        history.append(current.copy())
        if step < burn and (step + 1) % 100 == 0:
            rate = recent_accepted / recent_trials
            scale *= np.exp(np.clip(rate - 0.28, -0.15, 0.15))
            recent_accepted = recent_trials = 0
        if (step + 1) % 100 == 0 or step + 1 == steps:
            elapsed = time.perf_counter() - sampling_start
            print(
                f"step {step + 1}/{steps}; acceptance={accepted_total.sum() / ((step + 1) * chains):.3f}; "
                f"{(step + 1 - start_step) * chains / elapsed:.1f} chain-steps/s",
                flush=True,
            )
            np.savez_compressed(
                checkpoint, samples=np.asarray(history), current=current,
                current_logp=current_logp, scale=scale,
                accepted_total=accepted_total,
                rng_state=json.dumps(rng.bit_generator.state),
            )
    sampling_seconds = time.perf_counter() - sampling_start
    samples = np.asarray(history)
    posterior = samples[burn:]
    rhat, ess = diagnostics(posterior)
    flat = posterior.reshape(-1, 4)
    quantiles = np.quantile(flat, [0.025, 0.5, 0.975], axis=0)
    np.savez_compressed(
        output / "posterior_samples.npz", samples=samples, posterior=posterior,
        map_estimate=map_estimate, truth=truth, quantiles=quantiles,
        rhat=rhat, ess=ess, acceptance=accepted_total / steps,
    )
    summary = {
        **verification,
        "chains": chains, "steps": steps, "burn": burn,
        "posterior_draws": int(flat.shape[0]),
        "map_seconds": map_seconds, "map_evaluations": evaluations,
        "sampling_seconds": sampling_seconds,
        "chain_steps_per_second": steps * chains / sampling_seconds,
        "mean_acceptance": float(np.mean(accepted_total / steps)),
        "maximum_rhat": float(np.max(rhat)),
        "minimum_ess": float(np.min(ess)),
        "map": map_estimate.tolist(), "truth": truth.tolist(),
        "lower_95": quantiles[0].tolist(), "median": quantiles[1].tolist(),
        "upper_95": quantiles[2].tolist(), "rhat": rhat.tolist(), "ess": ess.tolist(),
        "truth_in_95": ((truth >= quantiles[0]) & (truth <= quantiles[2])).tolist(),
    }
    (output / "mcmc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chains", type=int, default=20)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--burn", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    main(arguments.chains, arguments.steps, arguments.burn, arguments.seed, arguments.resume)
