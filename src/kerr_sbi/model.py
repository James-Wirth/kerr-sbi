import math

import equinox as eqx
import jax
import jax.numpy as jnp
from flowjax.bijections import RationalQuadraticSpline
from flowjax.distributions import AbstractDistribution, StandardNormal
from flowjax.flows import masked_autoregressive_flow
from jax import lax

from kerr_sbi.config import Config
from kerr_sbi.obs_model import input_channels


def _im2col_3x3(x: jax.Array, stride: int) -> jax.Array:
    n, h, w, ci = x.shape
    ho = (h + stride - 1) // stride
    wo = (w + stride - 1) // stride
    xp = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    patches = [
        xp[:, ky : ky + ho * stride : stride, kx : kx + wo * stride : stride, :]
        for ky in range(3)
        for kx in range(3)
    ]
    return jnp.stack(patches, axis=-2).reshape(n * ho * wo, 9 * ci)


def _conv3x3_nhwc(x: jax.Array, weight: jax.Array, bias: jax.Array, stride: int) -> jax.Array:
    @jax.custom_vjp
    def _conv(x_in: jax.Array, w_in: jax.Array, b_in: jax.Array) -> jax.Array:
        return (
            lax.conv_general_dilated(
                x_in,
                w_in,
                (stride, stride),
                ((1, 1), (1, 1)),
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            )
            + b_in
        )

    def _fwd(
        x_in: jax.Array, w_in: jax.Array, b_in: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        return _conv(x_in, w_in, b_in), (x_in, w_in)

    def _bwd(
        res: tuple[jax.Array, jax.Array], dy: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        x_in, w_in = res
        n, _, _, ci = x_in.shape
        _, ho, wo, co = dy.shape
        db = jnp.sum(dy, axis=(0, 1, 2))
        dy_mat = dy.reshape(n * ho * wo, co)
        col = _im2col_3x3(x_in, stride)
        dw = (col.T @ dy_mat).reshape(3, 3, ci, co)
        if stride == 1:
            w_rev = jnp.transpose(jnp.flip(w_in, axis=(0, 1)), (0, 1, 3, 2))
            dx = lax.conv_general_dilated(
                dy,
                w_rev,
                (1, 1),
                ((1, 1), (1, 1)),
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            )
        else:
            w_mat = w_in.reshape(9 * ci, co)
            cols = (dy_mat @ w_mat.T).reshape(n, ho, wo, 3, 3, ci)
            y_even = cols[:, :, :, 1, :, :]
            y_odd = cols[:, :, :, 2, :, :] + jnp.pad(
                cols[:, 1:, :, 0, :, :], ((0, 0), (0, 1), (0, 0), (0, 0), (0, 0))
            )
            by_y = jnp.stack([y_even, y_odd], axis=2).reshape(n, 2 * ho, wo, 3, ci)
            x_even = by_y[:, :, :, 1, :]
            x_odd = by_y[:, :, :, 2, :] + jnp.pad(
                by_y[:, :, 1:, 0, :], ((0, 0), (0, 0), (0, 1), (0, 0))
            )
            dx = jnp.stack([x_even, x_odd], axis=3).reshape(n, 2 * ho, 2 * wo, ci)
        return dx, dw, db

    _conv.defvjp(_fwd, _bwd)
    return _conv(x, weight, bias)


class FastConv2dNHWC(eqx.Module):
    weight: jax.Array
    bias: jax.Array
    kernel_size: int = eqx.field(static=True)
    stride: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        key: jax.Array,
    ):
        if kernel_size not in (3, 5) or stride not in (1, 2):
            raise ValueError("FastConv2dNHWC supports 3x3 (stride 1/2) or 5x5 (stride 1)")
        if kernel_size == 5 and stride != 1:
            raise ValueError("5x5 fast convolution requires stride 1")
        limit = 1.0 / math.sqrt(in_channels * kernel_size * kernel_size)
        w_key, b_key = jax.random.split(key)
        self.weight = jax.random.uniform(
            w_key,
            (kernel_size, kernel_size, in_channels, out_channels),
            minval=-limit,
            maxval=limit,
            dtype=jnp.float32,
        )
        self.bias = jax.random.uniform(
            b_key, (out_channels,), minval=-limit, maxval=limit, dtype=jnp.float32
        )
        self.kernel_size = kernel_size
        self.stride = stride

    def __call__(self, x: jax.Array) -> jax.Array:
        if self.kernel_size == 3:
            return _conv3x3_nhwc(x, self.weight, self.bias, self.stride)
        return (
            lax.conv_general_dilated(
                x,
                self.weight,
                (1, 1),
                ((2, 2), (2, 2)),
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            )
            + self.bias
        )


class GroupNormNHWC(eqx.Module):
    weight: jax.Array
    bias: jax.Array
    groups: int = eqx.field(static=True)

    def __init__(self, channels: int, groups: int = 8):
        self.weight = jnp.ones((channels,), dtype=jnp.float32)
        self.bias = jnp.zeros((channels,), dtype=jnp.float32)
        self.groups = min(groups, channels)

    def __call__(self, x: jax.Array) -> jax.Array:
        n, h, w, c = x.shape
        g = self.groups
        xg = x.reshape(n, h, w, g, c // g)
        mean = jnp.mean(xg, axis=(1, 2, 4), keepdims=True)
        var = jnp.var(xg, axis=(1, 2, 4), keepdims=True)
        xn = (xg - mean) * lax.rsqrt(var + 1e-5)
        return xn.reshape(n, h, w, c) * self.weight + self.bias


class Embedding(eqx.Module):
    convolutions: tuple[eqx.nn.Conv2d, ...]
    hidden: eqx.nn.Linear
    output: eqx.nn.Linear

    def __init__(self, cfg: Config, key: jax.Array):
        settings = cfg["training"]
        in_ch = input_channels(
            str(settings.get("input_transform", "asinh")),
            bool(settings.get("coord_conv", False)),
        )
        stem_kernel = int(settings.get("stem_kernel", 3))
        if stem_kernel not in (3, 5):
            raise ValueError("stem_kernel must be 3 or 5")
        channels = [in_ch, *settings["conv_channels"]]
        if len(channels) != 6 or any(type(c) is not int or c < 1 for c in channels):
            raise ValueError("embedding requires five positive channel counts")
        keys = jax.random.split(key, 7)
        self.convolutions = tuple(
            eqx.nn.Conv2d(
                channels[index],
                channels[index + 1],
                kernel_size=stem_kernel if index == 0 else 3,
                stride=1 if index == 0 else 2,
                padding=(stem_kernel // 2) if index == 0 else 1,
                key=keys[index],
            )
            for index in range(5)
        )
        self.hidden = eqx.nn.Linear(channels[-1] * 4 * 4, settings["dense_width"], key=keys[5])
        self.output = eqx.nn.Linear(settings["dense_width"], settings["embedding_dim"], key=keys[6])

    def __call__(self, image: jax.Array) -> jax.Array:
        for convolution in self.convolutions:
            image = jax.nn.gelu(convolution(image))
        return self.output(jax.nn.gelu(self.hidden(image.reshape(-1))))


class FastEmbedding(eqx.Module):
    convolutions: tuple[FastConv2dNHWC, ...]
    norms: tuple[GroupNormNHWC, ...] | None
    hidden: eqx.nn.Linear
    output: eqx.nn.Linear

    def __init__(self, cfg: Config, key: jax.Array):
        settings = cfg["training"]
        in_ch = input_channels(
            str(settings.get("input_transform", "asinh")),
            bool(settings.get("coord_conv", False)),
        )
        stem_kernel = int(settings.get("stem_kernel", 3))
        use_group_norm = bool(settings.get("group_norm", False))
        channels = [in_ch, *settings["conv_channels"]]
        if len(channels) != 6 or any(type(c) is not int or c < 1 for c in channels):
            raise ValueError("embedding requires five positive channel counts")
        keys = jax.random.split(key, 7)
        self.convolutions = tuple(
            FastConv2dNHWC(
                channels[index],
                channels[index + 1],
                kernel_size=stem_kernel if index == 0 else 3,
                stride=1 if index == 0 else 2,
                key=keys[index],
            )
            for index in range(5)
        )
        self.norms = (
            tuple(GroupNormNHWC(channels[index + 1]) for index in range(5))
            if use_group_norm
            else None
        )
        self.hidden = eqx.nn.Linear(channels[-1] * 4 * 4, settings["dense_width"], key=keys[5])
        self.output = eqx.nn.Linear(settings["dense_width"], settings["embedding_dim"], key=keys[6])

    def encode_batch(self, images_nchw: jax.Array) -> jax.Array:
        h = jnp.transpose(images_nchw, (0, 2, 3, 1))
        for index, convolution in enumerate(self.convolutions):
            h = convolution(h)
            if self.norms is not None:
                h = self.norms[index](h)
            h = jax.nn.gelu(h)
        flat = h.reshape(h.shape[0], -1)
        hidden = jax.nn.gelu(jax.vmap(self.hidden)(flat))
        return jax.vmap(self.output)(hidden)

    def __call__(self, image: jax.Array) -> jax.Array:
        return self.encode_batch(image[None])[0]


class Posterior(eqx.Module):
    embedding: Embedding | FastEmbedding
    flow: AbstractDistribution

    def __init__(self, cfg: Config, key: jax.Array):
        embedding_key, flow_key = jax.random.split(key)
        settings = cfg["training"]
        use_fast = bool(settings.get("fast_conv", False)) or bool(settings.get("group_norm", False))
        self.embedding = (
            FastEmbedding(cfg, embedding_key) if use_fast else Embedding(cfg, embedding_key)
        )
        self.flow = masked_autoregressive_flow(
            flow_key,
            base_dist=StandardNormal((2,)),
            transformer=RationalQuadraticSpline(
                knots=settings["spline_knots"], interval=settings["spline_interval"]
            ),
            cond_dim=settings["embedding_dim"],
            flow_layers=settings["flow_layers"],
            nn_width=settings["flow_nn_width"],
            nn_depth=settings["flow_nn_depth"],
            invert=True,
        )

    def encode(self, z: jax.Array) -> jax.Array:
        if isinstance(self.embedding, FastEmbedding):
            return self.embedding.encode_batch(z)
        return jax.vmap(self.embedding)(z)

    def log_prob(self, z: jax.Array, u: jax.Array) -> jax.Array:
        return self.flow.log_prob(u, condition=self.encode(z))

    def sample(self, z: jax.Array, key: jax.Array, count: int) -> jax.Array:
        return self.flow.sample(key, (count,), condition=self.encode(z))


def masked_nll(model: Posterior, z: jax.Array, u: jax.Array, mask: jax.Array) -> jax.Array:
    values = model.log_prob(z, u)
    return -jnp.where(mask, values, 0).sum() / mask.sum()
