from copy import deepcopy

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from kerr_sbi.config import Config
from kerr_sbi.model import FastConv2dNHWC, Posterior, masked_nll
from kerr_sbi.obs_model import input_channels, transform_observation


def test_full_embedding_and_flow_shapes(cfg: Config) -> None:
    model = Posterior(cfg, jax.random.PRNGKey(3))
    image = jnp.zeros((1, 64, 64))
    feature = image
    for layer, expected in zip(
        model.embedding.convolutions,
        [(32, 64, 64), (64, 32, 32), (128, 16, 16), (128, 8, 8), (128, 4, 4)],
        strict=True,
    ):
        feature = layer(feature)
        assert feature.shape == expected
    assert model.embedding.hidden.in_features == 2048
    assert model.embedding(image).shape == (64,)
    values = eqx.filter_jit(lambda m: m.log_prob(image[None], jnp.zeros((1, 2))))(model)
    assert values.shape == (1,) and np.isfinite(values).all()
    assert jax.tree_util.tree_leaves(eqx.filter(model.flow.base_dist, eqx.is_inexact_array)) == []


def test_conditional_samples_and_joint_gradients(small_model_cfg: Config) -> None:
    model = Posterior(small_model_cfg, jax.random.PRNGKey(1))
    z = jax.random.normal(jax.random.PRNGKey(2), (2, 1, 64, 64))
    u = jnp.array([[0.3, -0.4], [1.0, 0.8]])
    mask = jnp.array([True, False])
    loss, gradients = eqx.filter_jit(eqx.filter_value_and_grad(masked_nll))(model, z, u, mask)
    assert np.isfinite(loss)
    np.testing.assert_allclose(loss, -model.log_prob(z[:1], u[:1])[0], atol=1e-6)
    for component in (gradients.embedding, gradients.flow):
        leaves = jax.tree_util.tree_leaves(eqx.filter(component, eqx.is_inexact_array))
        assert all(np.isfinite(leaf).all() for leaf in leaves)
        assert any(np.any(np.asarray(leaf) != 0) for leaf in leaves)
    sample = eqx.filter_jit(lambda m: m.sample(z, jax.random.key(9), 3))(model)
    assert sample.shape == (3, 2, 2) and np.isfinite(sample).all()


@pytest.mark.parametrize(("kernel_size", "stride", "pad"), [(3, 1, 1), (3, 2, 1), (5, 1, 2)])
def test_fast_conv2d_matches_lax_forward_and_gradients(
    kernel_size: int, stride: int, pad: int
) -> None:
    k_layer, k_x, k_w = jax.random.split(jax.random.PRNGKey(11 + kernel_size + stride), 3)
    layer = FastConv2dNHWC(4, 6, kernel_size, stride, k_layer)
    x = jax.random.normal(k_x, (3, 16, 16, 4), dtype=jnp.float32)
    target = jax.random.normal(k_w, (3, 16 // stride, 16 // stride, 6), dtype=jnp.float32)

    def ref_loss(x_in: jax.Array, w: jax.Array, b: jax.Array) -> jax.Array:
        y = (
            lax.conv_general_dilated(
                x_in,
                w,
                (stride, stride),
                ((pad, pad), (pad, pad)),
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            )
            + b
        )
        return jnp.mean((y - target) ** 2)

    def fast_loss(x_in: jax.Array, w: jax.Array, b: jax.Array) -> jax.Array:
        fast = eqx.tree_at(lambda m: (m.weight, m.bias), layer, (w, b))
        return jnp.mean((fast(x_in) - target) ** 2)

    v_ref, g_ref = jax.value_and_grad(ref_loss, argnums=(0, 1, 2))(x, layer.weight, layer.bias)
    v_fast, g_fast = jax.value_and_grad(fast_loss, argnums=(0, 1, 2))(x, layer.weight, layer.bias)
    np.testing.assert_allclose(v_fast, v_ref, atol=1e-6, rtol=1e-5)
    for gf, gr in zip(g_fast, g_ref, strict=True):
        np.testing.assert_allclose(gf, gr, atol=1e-5, rtol=1e-4)


def test_v2_linear_coord_group_norm_and_5x5_stem(small_model_cfg: Config) -> None:
    cfg = deepcopy(small_model_cfg)
    cfg["training"].update(
        input_transform="linear",
        coord_conv=True,
        stem_kernel=5,
        group_norm=True,
        fast_conv=True,
    )
    assert input_channels("linear", True) == 4
    assert input_channels("dual", True) == 5
    x_obs = jax.random.normal(jax.random.PRNGKey(21), (2, 64, 64), dtype=jnp.float32) * 20.0
    z = transform_observation(x_obs, 1.4, 20.0, input_transform="linear", coord_conv=True)
    assert z.shape == (2, 4, 64, 64)
    np.testing.assert_allclose(z[:, 0], x_obs / 20.0, atol=1e-6)
    model = Posterior(cfg, jax.random.PRNGKey(22))
    u = jnp.array([[0.1, -0.2], [-0.5, 0.4]])
    mask = jnp.array([True, True])
    loss, grads = eqx.filter_jit(eqx.filter_value_and_grad(masked_nll))(model, z, u, mask)
    assert np.isfinite(loss)
    np.testing.assert_allclose(model.encode(z[:1])[0], model.embedding(z[0]), atol=1e-5)
    for leaf in jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_inexact_array)):
        assert np.isfinite(leaf).all()
    draws = eqx.filter_jit(lambda m: m.sample(z, jax.random.key(23), 4))(model)
    assert draws.shape == (4, 2, 2) and np.isfinite(draws).all()
