<p align="center">
  <img src="assets/research/synthetic-observations.png" alt="Simulated noiseless and noisy Kerr accretion disk images" width="800">
</p>

# kerr-sbi

Amortized simulation-based inference of the spin $a$ and inclination $i$ of a Kerr black hole from noisy $64 \times 64$ ray-traced images of its accretion disk.

The images are rendered with [nullgeo](https://github.com/James-Wirth/nullgeo) for a thin disk extending from the ISCO to $15\,M$ with emissivity $\propto g^3 r^{-2}$. Each image is blurred with a Gaussian PSF and normalized to unit mean flux, so absolute brightness carries no information. White Gaussian noise with $\sigma_n = 20$ is then added. A CNN feeding a rational-quadratic spline flow, written in JAX, learns the posterior $p(a, \cos i \mid x)$ in a few minutes on a laptop CPU.

## Results

The estimator was trained on $1{,}800$ images and evaluated on $1{,}000$ held-out observations.

|                     |    $a$ |         $i$ |
| ------------------- | -----: | ----------: |
| Posterior-mean RMSE | $0.13$ | $7.4^\circ$ |
| Prior RMSE          | $0.28$ |  $17^\circ$ |

Spin is much better constrained when the disk is seen close to edge-on: the RMSE in $a$ is $0.07$ for $i = 65\text{–}80^\circ$ and $0.21$ for $i = 5\text{–}30^\circ$. The posterior widths follow local Fisher-information estimates closely (Spearman $\rho = 0.82$).

Most of the spin information comes from the inner edge of the disk, which sits at the ISCO and moves inward as the spin increases. Truncating the disk at $8\,M$ for every spin reduces the noise-scaled difference between images at $a = 0$ and $a = 0.98$ by roughly an order of magnitude. In this model, measuring the spin is largely a measurement of where the disk ends.

## Usage

Requires [uv](https://docs.astral.sh/uv/), which installs the pinned Python, and Cargo.

```sh
uv sync --locked
cargo install nullgeo-cli --version 0.2.0 --locked --root .tools/nullgeo
export NULLGEO_BIN="$PWD/.tools/nullgeo/bin/nullgeo"
uv run python scripts/run_pilot.py --dataset pilot_v1 --run pilot_01
uv run pytest -m 'not slow'
```
