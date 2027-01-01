<p align="center">
  <img src="assets/research/synthetic-observations.png" alt="Simulated noiseless and noisy Kerr accretion disk images" width="800">
</p>

# kerr-sbi

Amortized simulation-based inference (NPE) of Kerr black hole spin $a$ and inclination $i$ from noisy horizon-scale accretion disk images, paired with exact numerical likelihood verification, disk-truncation sensitivity tests, and synthetic EHT visibility forecasts.

## Scientific significance

Measuring black hole spin from horizon-scale imaging is tightly coupled to assumptions about where the accretion disk terminates and how noisy image information is extracted. Across image space, exact Bayesian reference posteriors, and synthetic interferometric visibilities, this work establishes four findings:

- **Spin constraints are driven by the disk inner edge, not frame-dragging across the disk body.** Holding the inner radius fixed at $8\,M$ across all spins collapses the noise-scaled separation between $a = 0$ and $a = 0.98$ by 7×–23× in image space and ~29× in calibrated EHT visibility space.
- **Moderate disk truncation produces silent, high-confidence spin bias.** A disk truncated partway between the ISCO and $8\,M$ ($t = 3/8$) closely mimics a *lower-spin* black hole whose ISCO sits at the same radius ($D = 0.09$ to $0.91$, median $0.33$). Fixed-ISCO fits therefore return narrow, biased spin intervals that standard goodness-of-fit and Bayes-factor checks routinely miss—raising unflagged narrow misses to 57.9% at $t = 3/8$ versus 3.1% at $8\,M$, where no spin can match the edge.
- **Physics-aligned input representation eliminates apparent amortization bias.** Because the observation noise is additive white Gaussian ($\sigma_n = 20$), the exact Gauss–Markov sufficient statistic is *linear* in the noisy image $x_{\mathrm{obs}}$. The original $\operatorname{arcsinh}(x_{\mathrm{obs}} / s)$ compression ($s = 1.41 \ll \sigma_n$) compressed bright ISCO peaks ~35× relative to zero-mean background noise, creating repeatable location biases on certified reference posteriors that looked like a finite-data ceiling. Switching to standardized linear input $x_{\mathrm{obs}} / \sigma_n$ with explicit $(x, y, r)$ coordinate channels, a PSF-matched $5 \times 5$ full-resolution stem, GroupNorm, EMA weights, and extended noise-pass training—using **zero new ray-traced renders**—cuts mean exact 2D reference KL divergence by **60%** ($0.162 \to 0.065$ nats) and reduces spin discrepancies ($\max|\Delta\mathrm{CDF}| > 0.1$) from **11/18 down to 1/18**.
- **Amortized neural posteriors reach within ~0.05–0.07 nats of exact Bayes posteriors at $N = 4{,}000$.** On 18 certified $512 \times 512$ exact-likelihood reference cases, a 3-seed ensemble of the upgraded NPE achieves median 2D KL $= 0.053$ nats (mean $0.065$ nats) with spotless population calibration on 1,000 development observations ($0/20$ SBC violations, joint 2D TARP KS $p = 0.55$).

## Model architecture & training design

### Forward simulator & observation model

- **General-relativistic ray tracing:** [nullgeo](https://github.com/James-Wirth/nullgeo) ($64 \times 64$ pixels, $9 \times 9$ supersampling, FOV $= 22^\circ$, $R = 85\,M$) for a thin equatorial disk from $r_{\mathrm{ISCO}}(a)$ to $15\,M$ with stylized emissivity $\propto g^3 r^{-2}$ and uniform prior $a \in [0, 0.98]$, $\cos i \in [\cos 80^\circ, \cos 5^\circ]$. Forward accuracy is verified on selected benchmarks against Luminet (1979) ($a = 0$, $i = 60^\circ$) and RELLINE 2.9.0 direct-image iron lines ($a = 0.9$, $i = 60^\circ$; TV $= 0.0073$, $\max|\Delta\mathrm{CDF}| = 0.0020$).
- **Observation model:** Linear luminance convolved with a Gaussian PSF ($\sigma_{\mathrm{PSF}} = 1$ px, $7 \times 7$ kernel), normalized to unit mean flux (discarding absolute brightness), and corrupted online during training with fresh white Gaussian noise $x_{\mathrm{obs}} = x + \sigma_n \varepsilon$, $\varepsilon \sim \mathcal{N}(0, I)$, $\sigma_n = 20$.
- **Network input representation (v2):** Standardized linear image $x_{\mathrm{obs}} / \sigma_n$ concatenated with three fixed spatial coordinate channels $(x, y, r)$ on $[-1, 1]^2$ (4 input channels total). Keeping the signal linear preserves matched-filter SNR at the bright ISCO edge, while CoordConv provides explicit radial and left/right Doppler-beaming geometry without relying on boundary padding.

### Neural posterior estimator (JAX / Equinox / FlowJAX)

- **Embedding network (`FastEmbedding`):**
  - *Full-resolution PSF-matched stem:* $5 \times 5$ convolution (`4 → 32`, stride 1, padding 2) + GroupNorm (8 groups) + GELU at full $64 \times 64$ resolution. Controlled ablations showed that striding Layer 0 ($64 \times 64 \to 32 \times 32$) sacrifices sub-pixel ISCO-edge precision ($-0.116$ nats on `dev`, $2\times$ worse KL), making a full-resolution first layer essential.
  - *Spatial hierarchy:* Four $3 \times 3$ stride-2 convolutions (`32 → 64 → 128 → 128 → 128`, downsampling $64 \to 32 \to 16 \to 8 \to 4$), each followed by GroupNorm + GELU.
  - *Positional readout:* Flatten $128 \times 4 \times 4 = 2048 \to 256 \to 64$ MLP (GELU). Global average pooling is intentionally omitted because inclination and Doppler beaming are strictly positional.
- **Conditional normalizing flow:** 6-layer Masked Autoregressive Flow (MAF) with 8-knot Rational-Quadratic Spline transformers (interval $[-5, 5]$, width 50, depth 1) conditioned on the 64-dimensional embedding, modeling $q(u \mid x_{\mathrm{obs}})$ in standardized unconstrained logit space over $(a, \cos i)$.
- **Optimization & ensembling:** Joint negative log-likelihood training with fresh online noise realizations per batch, AdamW ($\mathrm{lr} = 3 \times 10^{-4}$, warmup + cosine decay, weight decay $3 \times 10^{-4}$, gradient clipping $1.0$), Exponential Moving Average (EMA, decay $0.997$) of weights, and equal-weight 3-seed posterior mixtures.
- **CPU compute engineering:** On Apple Silicon CPU, XLA's backward pass for strided `lax.conv_general_dilated` falls back to a slow dilated-convolution path (~8–9× slower than forward). `FastConv2dNHWC` implements an exact-math NHWC `custom_vjp` (standard fast forward conv + GEMM and scatter-free interleave backward), delivering a **2.1× speedup** at `batch_size = 256` with identical gradients, alongside configurable `train_eval_every` logging to avoid redundant full-train-set passes every epoch.

### Verification stack

Exact 2D and 3D numerical likelihood integration on refined forward meshes (ground-truth posterior benchmarking and free-radius marginalization), joint 2D TARP and $u$-space SBC calibration, SmoothGrad Fisher-saliency checks, and per-subray Fourier-space EHT visibility modeling with penalized station-gain calibration.

## Key results

### Amortized spin and inclination recovery (development & exact-reference benchmarks)

Evaluated on 1,000 development observations (prior NLL $= 2.859$) and 18 certified $512 \times 512$ exact-likelihood reference posteriors (6 disks × 3 noise realizations). The reserved seed-2 test split remains untouched pending final M5/M6 evaluation.

| Model | Train geometries | `dev` NLL gain (`prior − NLL`) | RMSE in $a$ | RMSE in $i$ | Exact 2D Ref KL med / mean (nats) | Ref $\Delta\mathrm{CDF} > 0.1$ ($a$ / $\cos i$) | 90% cov ($a$ / $i$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior mean | — | 0.000 | 0.291 | 18.75° | — | — | — |
| v1 pilot (`asinh`, 100 ep) | 1,800 | 1.950 | 0.128 | 7.37° | 0.239 / 0.278 | 14 / 11 | 88.5% / 91.1% |
| v1 4k baseline (`asinh`, 200 ep) | 3,600 | 2.111 | 0.123 | 6.99° | 0.108 / 0.162 | 11 / 11 | 89.2% / 90.7% |
| v2 single seed (`linear` + CoordConv + `5×5` + GN, 400 ep, EMA) | 3,600 | 2.161 | **0.122** | **6.73°** | 0.076 / 0.085 | 5 / 4 | 88.1% / 90.6% |
| **v2 3-seed mixture (RAW / EMA)** | **3,600** | **2.166 / 2.168** | **0.122** | **6.73°** | **0.053 / 0.065** | **1 / 3** | **88.1% / 90.7%** |

- **Ablation breakdown (all at $N = 4{,}000$, zero new renders):** Replacing `arcsinh(x_obs / 1.41)` with linear `x_obs / sigma_n` was the single largest gain ($+0.142$ nats on matched architecture, $-57\%$ mean 2D KL); adding CoordConv, full $64 \times 64$ PSF-matched `5×5` stem + GroupNorm, 400-epoch noise-pass training, and 3-seed ensembling stacked cleanly to reach `0.053` nats median / `0.065` nats mean 2D KL.
- **Calibration & Fisher alignment:** The v2 3-seed mixture achieves $0/20$ SBC bin violations for both $a$ and $i$, joint 2D TARP max error $0.010$ (KS $p = 0.55$), and removes all persistent geometry-wide discrepancies across the 18 reference cases. Posterior widths track local Fisher-information estimates (Spearman $\rho = 0.82$), with spin RMSE dropping from $0.201$ near face-on ($5^\circ$–$30^\circ$) to $0.064$ near edge-on ($65^\circ$–$80^\circ$).

### Inner-edge dominance and truncation bias

Holding the inner edge fixed at $8\,M$ reduces the noise-scaled image separation between $a = 0$ and $a = 0.98$ by a factor of 23 at $i = 18^\circ$ and 7 at $78^\circ$.

- **False precision under severe truncation:** For a noisy disk truncated at $8\,M$ ($a = 0.15$, $i = 78^\circ$), exact numerical likelihood integration under a fixed-ISCO assumption excludes the true spin in all 3 noise realizations, whereas marginalizing the inner radius restores coverage:

| Inner-radius model | $\sigma_a$ | 90% credible interval for $a$ |
|---|---:|---:|
| Fixed at ISCO | 0.035 | [0.001, 0.097] |
| Uniform between ISCO and $8\,M$ at each spin | 0.221 | [0.018, 0.727] |

- **Tight constraints survive when emission reaches small radii:** For an ISCO-reaching high-spin disk ($a = 0.95$, $i = 78^\circ$), free-radius fits passing numerical checks retain $\sigma_a = 0.008$ and $0.013$.
- **Silent bias under moderate truncation:** Across a 12-geometry synthetic grid truncated $3/8$ of the way from the ISCO to $8\,M$, every geometry admits a radius-matched lower-spin ISCO disk (median image separation $D = 0.33$ vs. $3.80$ at the true spin). Unflagged narrow ISCO misses rise to 57.9% (278/480 draws) at $t = 3/8$ compared to 3.1% (15/480) at $8\,M$, with the increase persisting on the numerically screened subset.

### Synthetic EHT visibility forecast

Evaluated on the 11 April 2017 EHT M87* $(u, v)$ baselines and thermal noise levels (synthetic sources only; no observed visibilities fitted), allowing independent fitted source parameters per pair, a 10% station amplitude gain prior, and free 300 s station phases:

- For nearly face-on disks ($i = 18^\circ$, $a = 0$ vs. $0.98$), the calibrated noise-weighted separation drops from **$D_{\mathrm{MAP}} = 91.3$** (ISCO-reaching) to **3.19** (truncated near $8\,M$).

## Usage

Requires [uv](https://docs.astral.sh/uv/) and [Cargo](https://doc.rust-lang.org/).

```sh
# Install dependencies and ray-tracing CLI
uv sync --locked
cargo install nullgeo-cli --version 0.2.0 --locked --root .tools/nullgeo
export NULLGEO_BIN="$PWD/.tools/nullgeo/bin/nullgeo"

# Run fast test suite
uv run pytest -m 'not slow'

# Train v2 model (linear + CoordConv + 5x5 stem + GroupNorm + EMA + fast NHWC convs)
uv run python scripts/train_model.py --config configs/v2_4k_400ep_s1.toml --run v2_4k_s1

# Run pilot pipeline
uv run python scripts/run_pilot.py --dataset pilot_v1 --run pilot_01
```
