"""Work in progress: run the same signed KD prior with zero or elastic data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import signal
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from elastic_target import (
    ALL_DIFFUSENESS, ALL_RADII, DIFFUSENESS_FLOOR, RADIUS_FLOOR,
    build_target, load_groups, local_parameters, log_prior_jax, make_likelihood,
)
from kd_all_coefficients import NAMES
from kd_physics_prior import CENTER, WIDTH
import samplers

ROOT = Path(__file__).resolve().parent
FREE = samplers.FREE
LABELS = [*NAMES[:29], "log elastic discrepancy"]


class Prior:
    """Normalized rejection draws from the constrained, prior-scaled KD coordinates."""
    dim = len(FREE)
    bounds = np.tile([-np.inf, np.inf], (dim, 1))

    def logpdf(self, q):
        values = batch(log_prior_batch, np.atleast_2d(q), 256)
        return values if np.ndim(q) > 1 else values[0]

    def rvs(self, size=1):
        accepted = []
        count = 0
        while count < size:
            proposals = np.random.standard_normal((256, self.dim))
            correction = self.logpdf(proposals) + .5 * np.sum(proposals**2, axis=1)
            keep = proposals[np.log(np.random.random(len(proposals))) < correction]
            accepted.append(keep)
            count += len(keep)
        return np.concatenate(accepted)[:size]


def batch(score, q, size):
    """Pad variable-size proposal batches to limit JAX recompilation."""
    values = np.empty(len(q))
    buffer = np.zeros((size, len(FREE)))
    for start in range(0, len(q), size):
        part = q[start:start + size]
        buffer[:len(part)] = part
        values[start:start + len(part)] = np.asarray(score(buffer))[:len(part)]
    return values


def poco_likelihood(q):
    return batch(log_like_batch, np.atleast_2d(q), 128)


def make_target(frame, cases, model_dir):
    global log_prior_batch, log_like_batch
    radii = jnp.asarray(ALL_RADII)
    widths = jnp.asarray(ALL_DIFFUSENESS)

    def state(q):
        return CENTER + WIDTH * jnp.zeros(39, dtype=q.dtype).at[FREE].set(q)

    def physical_prior(q):
        physical = state(q)
        potentials = local_parameters(*cases, physical[:37])
        valid = (jnp.isfinite(potentials).all()
                 & (potentials[:, radii] >= RADIUS_FLOOR).all()
                 & (potentials[:, widths] >= DIFFUSENESS_FLOOR).all())
        return jnp.where(valid, log_prior_jax(physical), -jnp.inf)

    log_prior_batch = jax.jit(jax.vmap(physical_prior))
    if frame is None:
        log_like_batch = lambda q: np.zeros(len(q))
        return jax.jit(physical_prior)

    sys.path.insert(0, str(ROOT.parents[1]))
    likelihood = make_likelihood(frame)
    predict, _ = build_target(load_groups(frame, model_dir), len(frame), likelihood)

    def loglike(q):
        physical = state(q)
        prediction, valid = predict(physical)
        value = likelihood(prediction[None], jnp.exp(physical[37:])[None])[0]
        return jnp.where(valid & jnp.isfinite(value), value, -jnp.inf)

    def posterior(q):
        lp = physical_prior(q)
        return jax.lax.cond(jnp.isfinite(lp), lambda x: lp + loglike(x),
                            lambda _: jnp.asarray(-jnp.inf, q.dtype), q)

    log_like_batch = jax.jit(jax.vmap(loglike))
    return jax.jit(posterior)


def run_poco(args, prior, target, folder):
    import pocomc
    import torch

    class CheckpointSampler(pocomc.Sampler):
        def _not_termination(self, current_particles):
            self.restart_numpy = np.random.get_state()
            self.restart_torch = torch.get_rng_state().numpy()
            self.save_state(folder / "latest.state")
            if samplers.PAUSED:
                raise InterruptedError
            return current_particles["beta"] < 1.0 or super()._not_termination(current_particles)

        def load_state(self, path):
            super().load_state(path)
            np.random.set_state(self.restart_numpy)
            torch.set_rng_state(torch.from_numpy(self.restart_torch))

        def _log_like(self, x):
            y, blobs = super()._log_like(x)
            if self.warmup and not np.isfinite(y).all():
                raise ValueError("Nonfinite likelihood on a prior draw. Check model coverage and inputs.")
            return y, blobs

    sampler = CheckpointSampler(
        prior, poco_likelihood, n_active=args.active, n_effective=2 * args.active,
        n_prior=4 * args.active, n_steps=4, n_max_steps=12, flow="nsf3",
        train_config={"epochs": 45, "patience": 10}, vectorize=True,
        pytorch_threads=1, random_state=args.seed, output_dir=str(folder),
    )
    checkpoint = folder / "latest.state"
    try:
        sampler.run(n_total=args.total, n_evidence=0, progress=True,
                    resume_state_path=checkpoint if checkpoint.exists() else None)
    except InterruptedError:
        return
    q, weights, ll, lp = sampler.posterior(trim_importance_weights=False)
    valid = weights > 0
    q, weights, scores = q[valid], weights[valid], (ll + lp)[valid]
    weights /= weights.sum()
    idx = np.argsort(scores)[-8:]
    np.testing.assert_allclose(jax.vmap(target)(q[idx]), scores[idx], atol=1e-4, rtol=2e-8)
    logz, _ = sampler.evidence()
    if args.data is None:
        np.testing.assert_allclose(logz, 0.0, atol=1e-12)
    samplers.atomic_npz(folder / "posterior.npz", samples=q, weights=weights, scores=scores,
                        beta_history=sampler.particles.get("beta"))
    result = {"beta": float(sampler.current_particles["beta"]), "calls": int(sampler.calls),
              "weighted_ess": float(1 / (weights @ weights)), "log_evidence": float(logz)}
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("direct", "metropolis", "adaptive", "poco", "nuts"))
    parser.add_argument("--data", type=Path, help="CSV of neutron elastic angular records")
    parser.add_argument("--models", type=Path, help="Directory of trusted signed LROM model checkpoints")
    parser.add_argument("--geometry", type=Path, default=ROOT / "geometry_cases.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=47623)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--warmup", type=int, default=400)
    parser.add_argument("--active", type=int, default=128)
    parser.add_argument("--total", type=int, default=2048)
    args = parser.parse_args()
    if (args.data is None) != (args.models is None) or (args.method == "direct" and args.data):
        parser.error("Pass both --data and --models for an elastic run, and neither for prior rejection draws.")
    if not (0 < args.warmup < args.steps and args.active >= 16 and args.total > 0):
        parser.error("Require 0 < warmup < steps, at least 16 active particles and a positive ESS target.")
    jax.config.update("jax_enable_x64", True)
    for name in ("SIGINT", "SIGTERM", "SIGUSR1"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), samplers.pause)
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    config = {k: str(v.resolve()) if isinstance(v, Path) else v
              for k, v in vars(args).items() if k != "out"}
    for name in ("data", "geometry"):
        if config[name] is not None:
            config[f"{name}_sha256"] = sha256(Path(config[name]).read_bytes()).hexdigest()
    manifest = folder / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        parser.error("This checkpoint belongs to another configuration. Choose a fresh --out.")
    manifest.write_text(json.dumps(config, indent=2) + "\n")

    frame = pd.read_csv(args.data) if args.data else None
    geometry = pd.read_csv(args.geometry)
    cases = geometry[["A", "Z", "energy_MeV"]].drop_duplicates().to_numpy().T
    if frame is not None:
        if frame.empty or not frame.observable.eq("elastic").all():
            parser.error("--data must contain only neutron elastic rows.")
        if not frame.observed.gt(0).all() or not frame.sigma.ge(0).all():
            parser.error("Log likelihood requires positive observations and nonnegative uncertainties.")
    target = make_target(frame, cases, args.models)
    prior = Prior()
    np.random.seed(args.seed)
    if args.method == "poco":
        run_poco(args, prior, target, folder)
    else:
        direct = prior.rvs(2048)
        if args.method == "direct":
            samplers.atomic_npz(folder / "prior.npz", samples=direct, names=LABELS,
                                center=CENTER[FREE], width=WIDTH[FREE])
        else:
            starts = prior.rvs(16)
            if args.method == "nuts":
                samplers.nuts(folder, starts, target, args.steps, args.warmup, args.seed)
            else:
                factor = np.zeros((len(FREE), 39))
                factor[:, :len(FREE)] = np.linalg.cholesky(np.cov(direct, rowvar=False))
                samplers.metropolis(folder, starts, factor, target, args.steps, args.warmup,
                                    args.method == "adaptive", args.seed)
    return 75 if samplers.PAUSED else 0


if __name__ == "__main__":
    raise SystemExit(main())
