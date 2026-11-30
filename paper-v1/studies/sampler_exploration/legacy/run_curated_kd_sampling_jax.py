"""Work in progress: historical GPU sampler for the curated KDUQ experiment."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from kd_all_coefficients import BASE, NAMES
from run_kd_coefficient_calibration_jax import build_model, diagnostics


ROOT = Path(__file__).resolve().parent
OUTPUT = Path(os.environ.get("LROM_CURATED_PAYLOAD_DIR",
                            ROOT / "global_diagnostics/curated_neutron_map"))


def fisher_covariance(predict, archive, map_estimate):
    dimension = len(map_estimate)
    step = 2e-5
    displaced = np.repeat(map_estimate[None], 2 * dimension, axis=0)
    for column in range(dimension):
        displaced[2 * column, column] += step
        displaced[2 * column + 1, column] -= step
    predictions = []
    for start in range(0, len(displaced), 8):
        predictions.append(np.asarray(predict(jnp.asarray(displaced[start:start + 8]))))
    predictions = np.concatenate(predictions)
    jacobian = np.column_stack([
        (predictions[2 * column] - predictions[2 * column + 1]) / (2.0 * step)
        for column in range(dimension)
    ])
    center_prediction = np.asarray(predict(jnp.asarray(map_estimate[None])))[0]
    sigma = np.asarray(archive["sigma"], float)
    record_index = np.asarray(archive["record_index"], int)
    tau = np.asarray(archive["normalization_fraction"], float)
    fisher = np.zeros((dimension, dimension), float)
    for record in range(len(tau)):
        selected = np.flatnonzero(record_index == record)
        local_j = jacobian[selected]
        model = center_prediction[selected]
        inverse = 1.0 / sigma[selected] ** 2
        weighted_j = inverse[:, None] * local_j
        block = local_j.T @ weighted_j
        denominator = 1.0 + tau[record] ** 2 * np.sum(model**2 * inverse)
        projected = local_j.T @ (inverse * model)
        block -= tau[record] ** 2 * np.outer(projected, projected) / denominator
        fisher += block
    prior_sigma = np.asarray(archive["prior_sigma"], float)
    fisher += np.diag(1.0 / prior_sigma**2)
    eigenvalues, eigenvectors = np.linalg.eigh(fisher)
    floor = max(float(eigenvalues[-1]) * 1e-10, 1.0)
    covariance = (
        eigenvectors * (1.0 / np.clip(eigenvalues, floor, None))
    ) @ eigenvectors.T
    return covariance, eigenvalues, floor


def main(chains, steps, burn, seed):
    jax.config.update("jax_enable_x64", True)
    archive = np.load(OUTPUT / "curated_kduq_sampling_payload.npz", allow_pickle=False)
    predictions, log_posterior = build_model(
        archive, parameterization="all", optical_box="hard"
    )
    predict = jax.jit(predictions)
    compiled = jax.jit(log_posterior)
    map_estimate = np.asarray(np.load(OUTPUT / "refined_map.npz")["theta"], float)
    map_logp = float(compiled(jnp.asarray(map_estimate[None]))[0])
    if not np.isfinite(map_logp):
        raise RuntimeError("refined MAP is outside the hard sampling domain")
    covariance, curvature, floor = fisher_covariance(predict, archive, map_estimate)
    chol = np.linalg.cholesky(covariance + 1e-14 * np.eye(len(BASE)))
    print(
        f"backend={jax.default_backend()} MAP={map_logp:.6g}; "
        f"Fisher eigenvalues [{curvature[0]:.3g}, {curvature[-1]:.3g}], "
        f"floor={floor:.3g}", flush=True,
    )

    rng = np.random.default_rng(seed)
    current = map_estimate + 0.01 * rng.normal(size=(chains, len(BASE))) @ chol.T
    current_logp = np.array(compiled(jnp.asarray(current)), copy=True)
    invalid = ~np.isfinite(current_logp)
    current[invalid] = map_estimate
    current_logp[invalid] = map_logp
    samples = np.empty((steps, chains, len(BASE)), np.float32)
    accepted = np.zeros(chains, int)
    scale = 0.12
    recent_accept = recent_trials = 0
    started = time.perf_counter()
    for index in range(steps):
        proposed = current + scale * rng.normal(size=current.shape) @ chol.T
        proposed_logp = np.asarray(compiled(jnp.asarray(proposed)))
        accept = np.log(rng.random(chains)) < (proposed_logp - current_logp)
        current[accept] = proposed[accept]
        current_logp[accept] = proposed_logp[accept]
        accepted += accept
        recent_accept += int(accept.sum())
        recent_trials += chains
        samples[index] = current
        if index < burn and (index + 1) % 50 == 0:
            rate = recent_accept / recent_trials
            scale *= np.exp(np.clip(rate - 0.234, -0.20, 0.20))
            recent_accept = recent_trials = 0
        if (index + 1) % 250 == 0 or index + 1 == steps:
            elapsed = time.perf_counter() - started
            print(
                f"step {index+1}/{steps}; acceptance="
                f"{accepted.sum()/((index+1)*chains):.3f}; scale={scale:.4g}; "
                f"{(index+1)*chains/elapsed:.1f} likelihoods/s", flush=True,
            )
            np.savez_compressed(
                OUTPUT / "curated_mcmc_checkpoint.npz",
                samples=samples[: index + 1], current=current,
                current_logp=current_logp, accepted=accepted, scale=scale,
            )
    seconds = time.perf_counter() - started
    retained = samples[burn:].astype(float)
    rhat, ess = diagnostics(retained)
    posterior = retained.reshape(-1, len(BASE))
    quantiles = np.quantile(posterior, [0.025, 0.5, 0.975], axis=0)
    np.savez_compressed(
        OUTPUT / "curated_posterior_samples.npz", samples=samples,
        posterior=posterior, map_estimate=map_estimate,
        quantiles=quantiles, rhat=rhat, ess=ess,
        acceptance=accepted / steps, covariance=covariance,
    )
    summary = {
        "status": "curated KDUQ neutron-elastic posterior",
        "sampler": "Fisher-whitened adaptive random-walk Metropolis",
        "parameters": len(BASE), "parameter_names": list(NAMES),
        "chains": chains, "steps": steps, "burn": burn,
        "posterior_draws": len(posterior), "seconds": seconds,
        "likelihoods_per_second": steps * chains / seconds,
        "mean_acceptance": float(np.mean(accepted / steps)),
        "final_scale": scale, "maximum_rhat": float(np.max(rhat)),
        "minimum_ess": float(np.min(ess)), "rhat": rhat.tolist(),
        "ess": ess.tolist(), "lower_95": quantiles[0].tolist(),
        "median": quantiles[1].tolist(), "upper_95": quantiles[2].tolist(),
    }
    (OUTPUT / "curated_mcmc_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        key: summary[key] for key in (
            "posterior_draws", "seconds", "likelihoods_per_second",
            "mean_acceptance", "maximum_rhat", "minimum_ess",
        )
    }, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chains", type=int, default=24)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--burn", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260831)
    args = parser.parse_args()
    main(args.chains, args.steps, args.burn, args.seed)
