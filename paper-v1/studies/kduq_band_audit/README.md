# Published KDUQ uncertainty-band audit

This study explains and corrects the unexpectedly invisible uncertainty bands
in the first "KDUQ-style" benchmark plots.  The short conclusion is important:
those narrow curves were **not** the published KDUQ uncertainty intervals.  The
calculation reused a KDUQ-like likelihood, but sampled a much smaller,
sign-locked parameter space constrained to the current LROM validation box.

## Main result

Propagating the public 416-member KDUQ Federal ensemble through the exact
Numerov solver produces 95% bands that are about 9.7--12.2 times wider in
median log width for the three representative cases.  The corrected comparison
is in `figures/kduq_band_correction.pdf`.

Two independent restrictions caused the original underestimate:

1. The old map used `b = b_KD exp(theta)`.  That preserves every canonical
   coefficient sign, while 21 of the 37 neutron coefficients change sign
   somewhere in the published KDUQ ensemble.
2. The old posterior was confined to the deployed emulator box.  No published
   KDUQ vector remains inside that box over the full corpus; only about 2.18% of
   individual sample--case combinations are inside.  A longer chain cannot fix
   support that excludes the published ensemble.

The exact solver is therefore used for this audit.  Using the LROM here would
mix two questions: published parameter propagation and emulator extrapolation.

## Notebooks

- `notebooks/01_diagnose_narrow_bands.ipynb` identifies the sign-lock and
  emulator-support mismatch and summarizes the numerical evidence.
- `notebooks/02_reproduce_exact_kduq_bands.ipynb` reconstructs the corrected
  representative figure from the committed exact curves.  It also contains an
  optional cell that recomputes all 1,248 full-order angular distributions from
  the 416 published parameter vectors.

Both notebooks were run cell-by-cell as part of the repository check.  The
committed notebooks are left without bulky generated cell outputs; the exact
curve caches and final PDF/PNG are included.  Run them from `paper-v1` so the
local `lrom` package is importable:

```bash
jupyter nbconvert --to notebook --execute --inplace \
  studies/kduq_band_audit/notebooks/01_diagnose_narrow_bands.ipynb
jupyter nbconvert --to notebook --execute --inplace \
  studies/kduq_band_audit/notebooks/02_reproduce_exact_kduq_bands.ipynb
```

The exact recomputation switch in notebook 02 defaults to `False`, so a normal
execution uses the committed full-order cache and finishes quickly.

## Data provenance

`data/kduq_federal_neutron_coefficients.csv` is a compact 37-column translation
of the public Federal posterior files distributed with
[jitR](https://github.com/beykyle/jitr), which mirrors the supplemental
parameter ensemble for Pruitt, Escher, and Rahman,
*Phys. Rev. C* **107**, 014602 (2023).  The fixed Fermi-energy coefficients are
included explicitly so every row has the same 37-column neutron ordering used
by this repository.

The three compressed NPZ files contain the 416 exact cross-section curves and
their pointwise quantiles.  The compact CSV of experimental points is included
only for the three representative cases.  Source links and extraction details
are recorded in `data/provenance.json`.

## Interpretation guardrails

- The dark/light red regions are pointwise 68%/95% intervals of **model
  calculations obtained from posterior parameter vectors**.  They do not add a
  fresh draw of measurement noise.
- This reproduces the type of model band shown in the KDUQ paper; it is not the
  full posterior predictive distribution for a future experiment.
- The earlier short chain also had poor mixing (worst split R-hat about 1.92),
  but the decisive problem was the wrong parameter support, not chain length.
- These three cases validate the band-construction pipeline.  They are not a
  substitute for a corpus-wide calibration or coverage study.
