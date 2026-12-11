# kerr-sbi

Amortized simulation-based inference (SBI) of Kerr black hole spin *a* and viewing inclination
*i* from ray-traced accretion disk images, together with exact-likelihood reference checks,
visibility-space observability forecasts, and forward-model validation against analytical and
astrophysical benchmarks.

![Simulated disk images at low and high spin and inclination, noiseless above and noisy below.](assets/research/synthetic-observations.png)

*Simulated 64 × 64 images (top) and the noisy observations the network sees (bottom). Higher
spin pulls the disk's inner edge closer to the horizon. Higher inclination enhances Doppler
beaming and the lensed image of the far side of the disk.*

## Method

Training images are rendered with the general-relativistic ray tracer
[nullgeo](https://github.com/James-Wirth/nullgeo). The v1 disk is geometrically thin, extends
from the prograde ISCO to 15 *M*, and uses a stylized emissivity ∝ *g*³ *r*⁻², where *g* is the
redshift factor. Parameters are drawn uniformly in *a* ∈ [0, 0.98] and cos *i* for
*i* ∈ [5°, 80°] (fixed *M* = 1, camera distance 85 *M*, FOV 22°, black sky). Deterministic
preprocessing converts each linear PFM render to sRGB luminance, blurs with a 7 × 7 Gaussian
PSF (σ = 1 px), and normalizes total flux to 4,096 (mean pixel value 1, discarding absolute
brightness). White Gaussian noise (σₙ = 20 per pixel) is added per batch, followed by the
bijective input transform *z* = asinh(*x*ₒᵦₛ / *s*).

A 5-layer CNN (no global pooling, preserving positional beaming cues) maps each image to a
64-dimensional summary that conditions a 6-layer rational-quadratic spline flow in unbounded
logit parameter space. Implemented in JAX (Equinox, Optax, FlowJAX); trains in minutes on a
laptop CPU.

## Results

### Parameter recovery and neural posterior accuracy

On 1,000 held-out development observations, a pilot estimator trained on 1,800 images (200
validation) reaches NLL 0.898 versus prior NLL 2.848, with posterior-mean RMSEs of 0.13 in *a*
and 7.4° in *i* (prior: 0.28 and 17°). Spin recovery is much stronger at high inclination
(RMSE 0.07 at 65–80° vs. 0.21 at 5–30°), and posterior widths track local Fisher-information
estimates (Spearman ρ = 0.82 in *a*, 0.79 in *i*).

![Spin recovery, spin error by inclination, and posterior width against the Fisher estimate.](assets/research/neural-posterior.png)

### Comparison with exact-likelihood posteriors

Because the renderer is deterministic and the pixel noise Gaussian, the likelihood is explicit.
Numerically certified reference posteriors for 18 development observations (6 truths × 3 noise
seeds) show that the neural estimator recovers the posterior geometry—including prior
truncation at low inclination—but exhibits both repeatable discrepancies (11/18 spin and 9/18
cos *i* cases with CDF error > 0.1 across all three matched training seeds) and seed-to-seed
variability (NLL 0.898 / 0.882 / 1.034; seed 3 stopped early).

![Neural posterior samples (orange) against exact-likelihood contours (blue) for six observations.](assets/research/reference-posteriors.png)

*Solid/dashed blue: 50% and 90% exact-likelihood HPD contours. Orange: neural posterior samples. Crosses: truth. Badges show marginal ΔCDF (spin / cos i).*

### Spin information resides largely in the ISCO

Holding the disk's inner edge fixed at 8 *M* instead of the ISCO reduces the noise-scaled
image separation between *a* = 0 and *a* = 0.98 by roughly an order of magnitude (stable to
< 0.8% under 15 × 15 supersampling):

| Inner edge | 18° | 45° | 68° | 78° |
| ---------- | --: | --: | --: | --: |
| ISCO       | 3.2 | 5.7 | 11.0 | 14.6 |
| 8 *M*      | 0.14 | 0.41 | 1.1 | 2.2 |

Under this stylized model, the spin constraint is therefore largely a measurement of the inner
edge. On a truncated 8 *M* disk (*a* = 0.15, *i* = 78°), an ISCO-assuming model returns a
misspecified 90% interval of [0.001, 0.097] (σ = 0.035) that excludes the truth, whereas
marginalizing over the inner radius broadens the posterior to σ ≈ 0.22 (illustrative; full
free-radius mesh certification remains open due to a 0.260 > 0.25 shared boundary gate).

### Visibility-space and emission-freedom forecasts

Using the 6,568 intersite (*u*, *v*) coordinates and thermal uncertainties from the public
2017 April 11 EHT M87 low-band release (synthetic-source forecasts only; no real M87 data
fitted), per-subray transfer exports validated at 49 × 49 sampling show that fitting source
scale, orientation, position, and flux removes 93.8% of the squared separation between fixed
8 *M* spin-0.98 and spin-0 disks (*D* = 18.95 → 4.73). Adding a smooth positive cubic radial
emissivity modifier at fixed nuisances gives *D* = 4.71 (within sampling uncertainty; a joint
fit reaches *D* = 4.69 but fails its sampling gate). Over half of the remaining separation
lies on 6–8 Gλ baselines; illustrative unpenalized 300 s station gains further reduce pixel-grid
separation to *D* ≈ 2.9 (provisional).

### Forward-model benchmarks

- **Luminet (1979) Schwarzschild disk (*a* = 0, *i* = 60°):** Independent orbit integration
  with explicit finite-camera correction (*R* = 4,000 *M*) passes all finite numerical gates at
  5 → 7 → 9 sampling for direct *r* = 10, 20, 30 *M* ring positions (max error ≤ 0.0035 *M*)
  and redshift profiles (max error ≤ 4.8 × 10⁻⁴), with conditional Eq. (19) residuals ≤ 3.6 × 10⁻⁹.
- **Kerr iron-line profiles (RELLINE 2.9.0):** Six monochromatic line profiles were compared
  against independently sourced RELLINE spectra (whose energy-grid refinement passes for all
  six cases). Overall validation remains unresolved: supersampled spatial quadrature does not
  yet pass its 0.02 TV convergence gate, and first-hit transfer exports must be restricted to
  zero-crossing direct images to match RELLINE's convention. A one-ray-per-pixel continuation
  is prepared and deferred.

### Limitations and open work

- **Final calibration (M5/M6):** Simulation-based calibration on the reserved seed-2 test split
  awaits a frozen model-selection and evaluation protocol (including resolving seed-3 early
  stopping and repeatable reference discrepancies).
- **Fixed-radius local derivatives:** Finite-difference derivative matrices fail step-size
  convergence, so fixed-radius Fisher bounds are unreported.
- See also the earlier [status report](assets/research/status-report-2026-09-26.pdf)
  (26 Sep 2026, covering the initial NPE, reference, and disk-edge phases).

## Usage

Requires Python 3.13, [uv](https://docs.astral.sh/uv/), and Cargo.

```sh
uv sync --locked
cargo install nullgeo-cli --version 0.2.0 --locked --root .tools/nullgeo
export NULLGEO_BIN="$PWD/.tools/nullgeo/bin/nullgeo"
uv run python scripts/run_pilot.py --dataset pilot_v1 --run pilot_01
uv run pytest -m 'not slow'
```

The pilot renders 2,000 training and 200 development images (a few hours sequentially on a
laptop CPU), then trains and evaluates the estimator (minutes). Other entry points live in
`scripts/` (each supports `--help`), and study settings live in `configs/`.
