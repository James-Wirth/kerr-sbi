<p align="center">
  <img src="assets/research/synthetic-observations.png" alt="Simulated noiseless and noisy Kerr accretion disk images" width="800">
</p>

# kerr-sbi

Amortized simulation-based inference of Kerr black hole spin $a$ and inclination $i$ from noisy horizon-scale accretion disk images, paired with exact numerical likelihood verification and disk-truncation sensitivity tests.

## Scientific significance

Measuring black hole spin from horizon-scale imaging is tightly coupled to assumptions about where the accretion disk terminates. Across image space, exact Bayesian reference posteriors, and synthetic interferometric visibilities, this work establishes three findings:

- **Spin constraints are driven by the disk inner edge, not frame-dragging across the disk body.** Holding the inner radius fixed at 8 $M$ across all spins collapses the noise-scaled separation between $a = 0$ and $a = 0.98$ by 7×–23× in image space and ~29× in calibrated EHT visibility space.
- **Moderate disk truncation produces silent, high-confidence spin bias.** A disk truncated partway between the ISCO and 8 $M$ closely mimics a *lower-spin* black hole whose ISCO sits at the same radius ($D = 0.09$ to $0.91$, median 0.33). Fixed-ISCO fits therefore return narrow, biased spin intervals that standard goodness-of-fit and Bayes-factor checks routinely miss—making moderate truncation far harder to detect than severe truncation at 8 $M$, where no spin can match the edge.
- **Amortized neural inference approaches Fisher-optimal exact posteriors.** A compact CNN + spline-flow estimator learns Fisher-optimal pixel weights ($\cos = 0.90$ SmoothGrad alignment) and scales smoothly toward exact 2D reference posteriors with more simulated geometries, cutting median exact KL divergence by 46% on a 2× data increase with no architectural floor.

## Architecture

- **Forward simulator:** General-relativistic ray tracing via [nullgeo](https://github.com/James-Wirth/nullgeo) (64 × 64 pixels, 9 × 9 supersampling) for a thin equatorial disk extending from the ISCO to 15 $M$ with emissivity $\propto g^3 r^{-2}$. Forward accuracy is verified on selected benchmarks against Luminet (1979) ($a = 0$, $i = 60^\circ$) and RELLINE 2.9.0 direct-image iron lines ($a = 0.9$, $i = 60^\circ$; TV = 0.0073, $\max|\Delta\mathrm{CDF}| = 0.0020$).
- **Observation model:** Linear luminance convolved with a Gaussian PSF ($\sigma_{\mathrm{PSF}} = 1$ px), normalized to unit mean flux (removing absolute brightness), corrupted with white Gaussian noise ($\sigma_n = 20$), and compressed via an arcsinh transform.
- **Neural posterior estimator (JAX / Equinox / FlowJAX):**
  - *Embedding network:* 5-layer strided CNN (`32 → 64 → 128 → 128 → 128` channels, 3 × 3 kernels, GELU) followed by a `256 → 64` MLP producing a 64-dimensional conditioning vector.
  - *Density estimator:* 6-layer Masked Autoregressive Flow (MAF) with 8-knot Rational-Quadratic Spline transformers modeling $p(a, \cos i \mid x)$ in unconstrained logit space, trained by exact negative log-likelihood with fresh online noise realizations per step.
- **Verification stack:** Exact 2D and 3D numerical likelihood integration on refined forward meshes (for ground-truth posterior benchmarking and free-radius marginalization), joint 2D TARP and SBC calibration, SmoothGrad Fisher-saliency checks, and per-subray Fourier-space EHT visibility modeling with penalized station-gain calibration.

## Key results

### Amortized spin and inclination recovery

Uniform prior over $a \in [0, 0.98]$ and $\cos i$ for $i \in [5^\circ, 80^\circ]$, evaluated on 1,000 development observations:

| Estimator                               | RMSE in $a$ | RMSE in $i$ |
| --------------------------------------- | ----------: | ----------: |
| Prior mean                              |       0.291 |      18.75° |
| Posterior mean (1,800 training images)  |       0.128 |       7.37° |
| Posterior mean (3,600 training images)  |       0.123 |       6.99° |

- **Inclination dependence:** Spin RMSE drops from 0.201 near face-on ($i = 5^\circ$ to $30^\circ$) to 0.064 near edge-on ($65^\circ$ to $80^\circ$); posterior spin widths track local Fisher-information estimates (Spearman $\rho = 0.82$).
- **Calibration and exact-posterior fidelity:** For the 3,600-image model, 90% credible intervals cover 89.3% ($a$) and 90.4% ($i$), with clean joint 2D TARP and 0/20 SBC bin violations. Across 18 certified numerical reference posteriors (6 disks × 3 noise realizations), median exact 2D KL divergence falls 46% from 0.201 to 0.108 nats (median spin $\max|\Delta\mathrm{CDF}| = 0.13$).

### Inner-edge dominance and truncation bias

Holding the inner edge fixed at 8 $M$ reduces the noise-scaled image separation between $a = 0$ and $a = 0.98$ by a factor of 23 at $i = 18^\circ$ and 7 at $78^\circ$.

- **False precision under severe truncation:** For a noisy disk truncated at 8 $M$ ($a = 0.15$, $i = 78^\circ$), exact numerical likelihood integration under a fixed-ISCO assumption excludes the true spin in all 3 noise realizations, whereas marginalizing the inner radius restores coverage:

| Inner-radius model                         | $\sigma_a$ | 90% credible interval for $a$ |
| ------------------------------------------ | ---------: | ----------------------------: |
| Fixed at ISCO                              |      0.035 |                [0.001, 0.097] |
| Uniform between ISCO and 8 $M$ at each spin |      0.221 |                [0.018, 0.727] |

- **Tight constraints survive when emission reaches small radii:** For an ISCO-reaching high-spin disk ($a = 0.95$, $i = 78^\circ$), free-radius fits passing numerical checks retain $\sigma_a = 0.008$ and $0.013$.
- **Silent bias under moderate truncation:** Across a 12-geometry synthetic grid truncated 3/8 of the way from the ISCO to 8 $M$, every geometry admits a radius-matched lower-spin ISCO disk (median image separation $D = 0.33$ vs. 3.80 at the true spin). Unflagged narrow ISCO misses rise to 57.9% (278/480 draws) at $t = 3/8$ compared to 3.1% (15/480) at 8 $M$, with the increase persisting on the numerically screened subset.

### Synthetic EHT visibility forecast

Evaluated on the 11 April 2017 EHT M87* $(u, v)$ baselines and thermal noise levels (synthetic sources only; no observed visibilities fitted), allowing independent fitted source parameters per pair, a 10% station amplitude gain prior, and free 300 s station phases:

- For nearly face-on disks ($i = 18^\circ$, $a = 0$ vs. $0.98$), the calibrated noise-weighted separation drops from **$D_{\mathrm{MAP}} = 91.3$** (ISCO-reaching) to **3.19** (truncated near 8 $M$).

## Usage

Requires [uv](https://docs.astral.sh/uv/) and [Cargo](https://doc.rust-lang.org/cargo/).

```sh
# Install dependencies and ray-tracing CLI
uv sync --locked
cargo install nullgeo-cli --version 0.2.0 --locked --root .tools/nullgeo
export NULLGEO_BIN="$PWD/.tools/nullgeo/bin/nullgeo"

# Run pilot pipeline and fast test suite
uv run python scripts/run_pilot.py --dataset pilot_v1 --run pilot_01
uv run pytest -m 'not slow'
```
