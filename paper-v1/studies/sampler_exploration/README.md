# Signed KD sampler exploration · Work in progress

These are exploratory fits for the LROM paper. The signed optical coefficients,
physical prior, discrepancy model, and sampler settings are still being studied.
The benchmark fixes the neutron spin-orbit coefficients at original KD and samples
29 optical coefficients plus the log elastic discrepancy. The likelihood uses
elastic cross sections only.

## Start with the prior

Run these commands from this directory. A Python environment with CPU JAX is
enough for these checks. Use the same environment to reload pocoMC checkpoints.

```sh
python -m pip install -r requirements.txt
python run.py direct --out runs/prior-direct
python run.py metropolis --out runs/prior-metropolis
python run.py adaptive --out runs/prior-adaptive
python run.py poco --active 32 --total 256 --out runs/prior-poco
python plot_marginal.py runs/prior-direct runs/prior-metropolis runs/prior-adaptive runs/prior-poco --parameter "E_F constant" --out runs/prior-comparison.png
```

The likelihood is constant for these runs, so pocoMC should report log-evidence
zero within numerical precision. This is a smoke check. Use longer runs and
several seeds before judging posterior agreement. `run.py nuts` runs the
BlackJAX comparison and retains divergence flags. All coordinates are stored
as offsets from the KD-centered prior divided by its input widths. The direct
draws archive includes the affine centers, widths, and coefficient names.

## Explore measured elastic data

```sh
python run.py adaptive --data selected_records.csv --models /path/to/signed_full --out runs/five-adaptive --steps 8000 --warmup 2000
python run.py poco --data selected_records.csv --models /path/to/signed_full --out runs/five-poco --seed 74219
```

Use the team's calibrated elastic CSV and trained signed LROM model directory.
The CSV columns are `record_id`, `A`, `Z`, `energy_MeV`, `angle_cm_deg`,
`observable` (`elastic`), `observed`, `sigma`, and
`normalization_fraction`. Supply trusted `model.pkl` checkpoints under
`low_energy/`, `mid_energy/`, and case-specific directories such as
`A27_Z13_E84/` when needed by the selected records. The CSV and model
checkpoints are shared separately from the source. Remaining
normalization uncertainty is treated as a shared term within each record.
The likelihood does not yet include Kyle's compound-elastic covariance.

The default geometry file records the kinematic points used to check the
reduced benchmark prior. Keep this file fixed when comparing different data
subsets under the same prior. To resume a job, rerun the same command with
the same output directory and unchanged model files. The `config.json`
manifest records the run options and input CSV hashes. Checkpoints and
chains are local outputs.

## What each file does

| File | Purpose |
| --- | --- |
| `run.py` | Chooses the target and sampler, writes run settings, and saves or resumes checkpoints. |
| `samplers.py` | Checkpointed Gaussian random-walk Metropolis, per-walker adaptive scaling, and NUTS. |
| `elastic_target.py` | Differentiable packed LROM evaluation, log-space elastic likelihood, and shared normalization term. |
| `kd_all_coefficients.py` | KD constants, coefficient labels, and conversion to local optical potentials. |
| `kd_physics_prior.py` | KD-centered scales and physical geometry and damping constraints. |
| `plot_marginal.py` | Overlays one marginal and uses the native importance weights for pocoMC. |
| `geometry_cases.csv` | Kinematic points used in the benchmark's physical support checks. |
| `legacy/run_kd_coefficient_calibration_jax.py` | Earlier four-coefficient experiment and packed-payload likelihood helper. |
| `legacy/run_curated_kd_sampling_jax.py` | Earlier curated MAP-centered Metropolis and Fisher covariance helper. |
| `legacy/kd_all_coefficients.py` | Coefficient definitions used by those historical scripts. |

The legacy curated workflow and [likelihood study](../likelihood_models/README.md)
expect `LROM_CURATED_PAYLOAD_DIR` to contain
`curated_kduq_sampling_payload.npz` and `refined_map.npz`. The diagnostic and plotting
scripts also read `map_fit_points.csv`, and the comparison plot reads
`refined_fom_verification.npz`. The earlier four-coefficient script expects
`jax_payload.npz` and `truth_emulator_validation.npz` under
`LROM_FOUR_COEFFICIENT_RUN_DIR`. These inputs are distinct from the signed-model
checkpoints used by `run.py`.

## Pilot results

- [Prior-only marginal example](figures/prior_marginals.png). Both Metropolis variants
  and both pocoMC seeds broadly matched 16,000 direct constrained-prior draws.
- [Five-cross-section marginal example](figures/five_marginals.png). The two pocoMC
  evidence estimates differed by 1.49 log units. Some coefficient marginals
  disagreed by about a prior width. Metropolis mixed poorly and NUTS had
  divergences on 5.7% of its saved draws.
- [Particle-count convergence matrix](figures/poco_convergence.png). On the
  larger reduced elastic benchmark, no tested active count and ESS target
  produced reproducible posterior marginals and evidence across seeds.
