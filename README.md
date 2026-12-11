<p align="center">
  <img src="assets/research/synthetic-observations.png" alt="Simulated noiseless and noisy Kerr accretion disk images" width="800">
</p>

## kerr-sbi

Amortized simulation-based inference of Kerr black hole spin $a$ and viewing inclination $i$ from noisy $64 \times 64$ ray-traced accretion disk images.

Images are rendered with [nullgeo](https://github.com/James-Wirth/nullgeo) (thin disk from the ISCO to $15\,M$, emissivity $\propto g^3 r^{-2}$, Gaussian PSF, unit-mean flux normalization, and white Gaussian noise $\sigma_n = 20$). A CNN + rational-quadratic spline flow implemented in JAX (`equinox`, `optax`, `flowjax`) infers $p(a, \cos i \mid x)$ in minutes on a laptop CPU.

## Key Results

### Parameter recovery

Trained on 1,800 images and evaluated on 1,000 held-out observations, the pilot estimator achieves RMSE $0.13$ in $a$ and $7.4^\circ$ in $i$ (prior: $0.28$ and $17^\circ$). Spin recovery improves sharply at high inclination ($0.07$ at $65\text{–}80^\circ$ vs. $0.21$ at $5\text{–}30^\circ$), and posterior widths track local Fisher-information bounds (Spearman $\rho = 0.82$).

<p align="center">
  <img src="assets/research/neural-posterior.png" alt="Spin recovery, RMSE by inclination, and posterior width against Fisher estimates" width="800">
</p>

### Exact-likelihood comparison

Because the renderer is deterministic and pixel noise is Gaussian, the likelihood is explicit. Numerically certified reference posteriors across 18 observations confirm the network captures posterior geometry and prior truncation, while exposing seed-to-seed variance and repeatable discrepancies across training seeds. Three of the 18 cases are shown below: NPE samples (orange) against the exact 50% and 90% highest-posterior-density contours (navy), with the true parameters starred.

<p align="center">
  <img src="assets/research/reference-posteriors.png" alt="Neural posterior samples against exact-likelihood 50% and 90% HPD contours" width="800">
</p>

### Spin information lives in the ISCO

Fixing the disk's inner edge at $8\,M$ instead of the ISCO reduces the noise-scaled image separation between $a = 0$ and $a = 0.98$ by roughly an order of magnitude:

| Inner edge | $18^\circ$ | $45^\circ$ | $68^\circ$ | $78^\circ$ |
| ---------- | ---------: | ---------: | ---------: | ---------: |
| ISCO       | 3.2        | 5.7        | 11.0       | 14.6       |
| $8\,M$     | 0.14       | 0.41       | 1.1        | 2.2        |

Under this model, the spin constraint is therefore largely an inner-edge measurement.

### Forward-model & observability checks

- `nullgeo` passes selected Luminet (1979) Schwarzschild ring-position and redshift checks at $a = 0$, $i = 60^\circ$.
- Synthetic EHT visibility forecasts, Kerr iron-line (RELLINE) benchmarks, and final simulation-based calibration on the reserved test split are ongoing.

## Usage

Requires Python 3.13, [uv](https://docs.astral.sh/uv/), and Cargo.

```sh
uv sync --locked
cargo install nullgeo-cli --version 0.2.0 --locked --root .tools/nullgeo
export NULLGEO_BIN="$PWD/.tools/nullgeo/bin/nullgeo"
uv run python scripts/run_pilot.py --dataset pilot_v1 --run pilot_01
uv run pytest -m 'not slow'
uv run python scripts/generate_figures.py
```

Additional workflows and study configs live in `scripts/` (see `--help`) and `configs/`.
