from types import SimpleNamespace

import numpy as np
import pytest

from kerr_sbi.data import Normalization
from kerr_sbi.mixture import (
    combine_equal_component_draws,
    mixture_nll_from_component_log_probs,
    verify_compatible_components,
)


def test_mixture_nll_exact_logsumexp_and_jensen() -> None:
    log_probs = np.array(
        [
            [-1.0, -2.0, -0.5],
            [-1.0, -4.0, -1.5],
            [-1.0, -3.0, -0.5],
        ],
        dtype=np.float64,
    )
    nll_mix = mixture_nll_from_component_log_probs(log_probs)
    expected = -np.log(np.mean(np.exp(log_probs), axis=0))
    np.testing.assert_allclose(nll_mix, expected, rtol=1e-12, atol=1e-12)
    mean_nll = (-log_probs).mean(axis=0)
    assert np.all(nll_mix <= mean_nll + 1e-12)
    assert nll_mix[0] == pytest.approx(mean_nll[0])
    assert nll_mix[1] < mean_nll[1]


def test_mixture_nll_numerical_stability_large_negative() -> None:
    log_probs = np.array([[-1000.0, -900.0], [-1001.0, -900.0]], dtype=np.float64)
    nll_mix = mixture_nll_from_component_log_probs(log_probs)
    assert np.all(np.isfinite(nll_mix))
    expected_0 = 1000.0 - np.log(0.5 * (1.0 + np.exp(-1.0)))
    assert nll_mix[0] == pytest.approx(expected_0, rel=1e-12)
    assert nll_mix[1] == pytest.approx(900.0, rel=1e-12)


def test_mixture_nll_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        mixture_nll_from_component_log_probs(np.array([-1.0, -2.0]))
    with pytest.raises(ValueError):
        mixture_nll_from_component_log_probs(np.array([[np.nan, -1.0], [-1.0, -1.0]]))


def test_combine_equal_component_draws() -> None:
    a = np.zeros((5, 3, 2))
    b = np.ones((5, 3, 2))
    c = np.full((5, 3, 2), 2.0)
    combined = combine_equal_component_draws([a, b, c])
    assert combined.shape == (15, 3, 2)
    assert combined.mean() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        combine_equal_component_draws([a, np.ones((4, 3, 2))])
    with pytest.raises(ValueError):
        combine_equal_component_draws([])


def test_verify_compatible_components() -> None:
    norm = Normalization(
        mean=(0.0, 0.0),
        std=(1.0, 1.0),
        lower=(0.0, 0.17),
        upper=(0.98, 0.99),
        clip=1e-6,
        asinh_scale=1.0,
    )
    identity = {
        "effective_sigma_n": 20.0,
        "config": {"prior": {"a_min": 0.0, "a_max": 0.98}},
        "dataset": {"seed": 1},
    }
    comp1 = SimpleNamespace(normalization=norm, identity=identity)
    comp2 = SimpleNamespace(normalization=norm, identity=identity)
    verify_compatible_components([comp1, comp2])
    bad = SimpleNamespace(
        normalization=norm,
        identity={**identity, "effective_sigma_n": 10.0},
    )
    with pytest.raises(ValueError):
        verify_compatible_components([comp1, bad])
    with pytest.raises(ValueError):
        verify_compatible_components([comp1])
