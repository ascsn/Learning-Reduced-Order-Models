"""Work in progress: checkpointed Metropolis, adaptive Metropolis and BlackJAX NUTS."""
import json

import jax
import jax.numpy as jnp
import numpy as np

FREE = np.r_[np.arange(29), 37]
PAUSED = False


def atomic_npz(path, **arrays):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream,**arrays)
    tmp.replace(path)


def pause(*_):
    global PAUSED
    PAUSED = True


def metropolis(root, starts, factor, target, steps, warmup, adaptive, seed):
    rng = np.random.default_rng(seed)
    score = jax.jit(jax.vmap(target))
    q = starts.copy()
    logp = np.asarray(score(jnp.asarray(q))).copy()
    scale = np.full(len(q), .18)
    samples = np.zeros((steps, len(q), len(FREE)))
    scores = np.zeros((steps, len(q)))
    accepted = np.zeros((steps, len(q)), bool)
    scales = np.zeros((steps, len(q)))
    first = 0
    calls = len(q)
    checkpoint = root / "checkpoint.npz"
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            first = len(saved["samples"])
            q, logp, scale = (saved[k].copy() for k in ("q", "logp", "scale"))
            samples[:first], scores[:first], accepted[:first], scales[:first] = (
                saved[k] for k in ("samples", "scores", "accepted", "scales"))
            rng.bit_generator.state = json.loads(saved["rng"].item())
            calls = int(saved["calls"])
    for i in range(first, steps):
        noise = rng.standard_normal((len(q), 39))
        delta = noise @ factor.T
        diagonal = rng.random(len(q)) >= .9
        delta[diagonal] = .025 * noise[diagonal][:, FREE]
        proposal = q + scale[:, None]*delta
        trial = np.asarray(score(jnp.asarray(proposal)))
        calls += len(q)
        take = np.log(rng.random(len(q))) < (trial-logp)
        q[take], logp[take] = proposal[take], trial[take]
        if adaptive:
            scale = np.clip(scale*np.exp((i+40.)**-.6*(take-.25)), .0015, 2.5)
        elif i < warmup:
            scale = np.clip(scale*np.exp((take.mean()-.25)/np.sqrt(i+40.)), .0015, 2.5)
        samples[i], scores[i], accepted[i], scales[i] = q, logp, take, scale
        if PAUSED or (i+1) % 200 == 0 or i+1 == steps:
            atomic_npz(checkpoint, q=q, logp=logp, scale=scale, rng=json.dumps(rng.bit_generator.state),
                       samples=samples[:i+1], scores=scores[:i+1], accepted=accepted[:i+1], scales=scales[:i+1],
                       calls=calls, warmup=warmup)
            print(f"{root.name}: {i+1}/{steps} sweeps", flush=True)
        if PAUSED:
            break


def nuts(root, starts, target, steps, warmup, seed):
    import blackjax

    rng = jax.random.split(jax.random.key(seed), 4)
    q0 = jnp.asarray(starts[:4])
    settings = root / "tuning.npz"
    checkpoint = root / "checkpoint.npz"
    options = {"max_num_doublings": 6}
    if settings.exists():
        with np.load(settings) as saved:
            position = jnp.array(saved["position"])
            parameters = {key: jnp.array(saved[key]) for key in ("step_size", "inverse_mass_matrix")}
            warmup_calls = int(saved["gradient_steps"])
    else:
        adapter = blackjax.window_adaptation(blackjax.nuts, target, initial_step_size=.025,
                                             is_mass_matrix_diagonal=False, **options)
        init = jax.jit(jax.vmap(lambda key, position: adapter.run(key, position, num_steps=warmup)))
        (states, params), info = init(rng, q0)
        position = states.position
        parameters = {key: params[key] for key in ("step_size", "inverse_mass_matrix")}
        warmup_calls = int(jnp.sum(info.info.num_integration_steps))
        atomic_npz(settings, position=position, gradient_steps=warmup_calls, **parameters)
        print(f"NUTS warmup completed, {warmup_calls} integration steps", flush=True)
    if PAUSED:
        return
    kernel = blackjax.nuts.build_kernel()
    states = jax.jit(jax.vmap(lambda p: blackjax.nuts.init(p, target)))(position)

    def transition(states, step):
        keys = jax.vmap(lambda key: jax.random.fold_in(key, step+1000))(rng)
        result, info = jax.vmap(lambda key, state, size, mass:
                               kernel(key, state, target, size, mass, **options))(
            keys, states, parameters["step_size"], parameters["inverse_mass_matrix"])
        return result, (result.position, result.logdensity, info.acceptance_rate,
                        info.is_divergent, info.num_integration_steps, info.num_trajectory_expansions)

    batch = jax.jit(lambda state, indices: jax.lax.scan(transition, state, indices))
    columns = ("samples", "scores", "acceptance_probability", "diverged", "integration_steps", "depth")
    archive = {key: [] for key in columns}
    first = 0
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            for key in columns:
                archive[key].append(saved[key])
            first = len(saved["samples"])
            states = jax.jit(jax.vmap(lambda p: blackjax.nuts.init(p, target)))(saved["samples"][-1])
    for start in range(first, steps, 25):
        end = min(steps, start+25)
        states, result = batch(states, jnp.arange(start, end))
        for key, values in zip(columns, result):
            archive[key].append(np.asarray(values))
        atomic_npz(checkpoint, **{key: np.concatenate(v) for key,v in archive.items()},
                   warmup=0, warmup_gradient_steps=warmup_calls)
        print(f"NUTS: {end}/{steps} sweeps", flush=True)
        if PAUSED:
            break
