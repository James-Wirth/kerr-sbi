from __future__ import annotations

import numpy as np
import pytest

from kerr_sbi.direct_line import OrderedTransfer
from kerr_sbi.ring_fourier import RegroupedOrderFourier, direct_order_visibility
from kerr_sbi.transfer import BUILD_FIELDS, SAMPLE_DTYPE, TRACE_FIELDS, Transfer


def _synthetic_ordered_transfer(
    width: int = 16,
    fov_deg: float = 22.0,
    include_order1: bool = True,
    supersample: int = 1,
) -> OrderedTransfer:
    n = width * width
    samples = np.zeros(n, dtype=SAMPLE_DTYPE)
    scale = np.tan(np.deg2rad(fov_deg) / 2.0)

    gy, gx = np.indices((width, width))
    gx_f = gx.ravel().astype(np.float64)
    gy_f = gy.ravel().astype(np.float64)
    ox = np.full(n, 0.5, dtype=np.float64)
    oy = np.full(n, 0.5, dtype=np.float64)
    u = (2.0 * ((gx_f + ox) / width) - 1.0) * scale
    v = (1.0 - 2.0 * ((gy_f + oy) / width)) * scale

    samples["pixel_index"] = np.arange(n, dtype=np.uint64)
    samples["sample_index"] = 0
    samples["offset_x"] = ox
    samples["offset_y"] = oy
    samples["screen_u"] = u
    samples["screen_v"] = v
    samples["weight"] = 1.0
    samples["render_weight"] = np.float32(1.0)
    samples["finished"] = 1

    r = np.hypot(u, v) / scale
    hit = (r > 0.15) & (r < 0.85)
    samples["has_intersection"] = hit.astype(np.uint8)
    samples["outcome"] = np.where(hit, 3, 0).astype(np.uint8)
    samples["radius_valid"] = hit.astype(np.uint8)
    samples["g_available"] = hit.astype(np.uint8)
    samples["g_valid"] = hit.astype(np.uint8)
    samples["radiance_valid"] = 1
    samples["radius"] = np.where(hit, 2.0 + 10.0 * r, np.nan)
    samples["g"] = np.where(hit, 0.8 + 0.3 * np.cos(np.arctan2(v, u)), np.nan)
    rad = np.where(hit, samples["g"] ** 3 / samples["radius"] ** 2, 0.0)
    samples["radiance"] = rad.astype(np.float32)

    counts = np.zeros(n, dtype=np.int64)
    if include_order1:
        ring1 = hit & (r > 0.30) & (r < 0.42)
        ring2 = hit & (r > 0.22) & (r < 0.28)
        counts[ring1] = 1
        counts[ring2] = 2

    scene = {
        "metric": {"kind": "kerr", "mass": 1.0, "spin": 0.98},
        "camera": {
            "fov_deg": fov_deg,
            "width": width,
            "height": width,
            "supersample": supersample,
            "supersample_max": supersample,
            "jitter": False,
        },
        "disk": {
            "model": "stylized",
            "g_power": 3.0,
            "emissivity_index": 2.0,
            "r_in": 2.0,
            "r_out": 15.0,
        },
        "sky": {"uniform": [0.0, 0.0, 0.0]},
    }
    metadata: dict = {
        "schema": "nullgeo.thin-disk-transfer",
        "schema_version": 1,
        "sampling": "camera-grid-v1-adaptive-replacement",
        "width": width,
        "height": width,
        "sample_count": n,
        "effective_r_in": 2.0,
        "effective_r_out": 15.0,
        "resolved_scene": scene,
    }
    for field in BUILD_FIELDS:
        metadata[field] = "test"
    for field in TRACE_FIELDS:
        metadata[field] = 1.0
    transfer = Transfer(samples=samples, metadata=metadata, scene=scene)
    return OrderedTransfer(transfer=transfer, prior_crossings=counts)


def test_regrouped_moments_match_direct_at_35_glambda_and_algebra() -> None:
    ordered = _synthetic_ordered_transfer(width=64, include_order1=True)
    evaluator = RegroupedOrderFourier(ordered, parent_width=64, order=20)

    # 35 Gλ diagonal baselines (scaled by 1.1 -> 38.5 Gλ effective)
    angles = np.linspace(0.0, 2 * np.pi, 16, endpoint=False)
    uv_35 = 35e9 * np.column_stack((np.cos(angles), np.sin(angles)))
    uv_zero = np.array([[0.0, 0.0]])
    uv = np.vstack((uv_zero, uv_35))

    for sel in ("all", "n=0", "n>=1", "n=1", "all_except_n1"):
        v_mom, bound = evaluator.evaluate(
            uv,
            fov_uas=125.0 * 1.1,
            selection=sel,  # type: ignore[arg-type]
            flux_jy=1.2,
            angle_deg=37.0,
            offset_uas=(12.5, -8.3),
            max_truncation_error=1e-12,
        )
        v_dir = direct_order_visibility(
            ordered,
            uv,
            fov_uas=125.0 * 1.1,
            selection=sel,  # type: ignore[arg-type]
            flux_jy=1.2,
            angle_deg=37.0,
            offset_uas=(12.5, -8.3),
        )
        assert np.all(bound <= 1e-12)
        np.testing.assert_allclose(v_mom, v_dir, atol=1e-12, rtol=0)

    # Zero spacing, additivity, conjugacy
    v_all, _ = evaluator.evaluate(uv, 125.0, selection="all", flux_jy=0.6)
    v_0, _ = evaluator.evaluate(uv, 125.0, selection="n=0", flux_jy=0.6)
    v_1, _ = evaluator.evaluate(uv, 125.0, selection="n=1", flux_jy=0.6)
    v_ge1, _ = evaluator.evaluate(uv, 125.0, selection="n>=1", flux_jy=0.6)
    v_no1, _ = evaluator.evaluate(uv, 125.0, selection="all_except_n1", flux_jy=0.6)

    assert v_all[0] == pytest.approx(0.6 + 0j, abs=1e-13)
    np.testing.assert_allclose(v_all, v_0 + v_ge1, atol=2e-13, rtol=0)
    np.testing.assert_allclose(v_all, v_no1 + v_1, atol=2e-13, rtol=0)

    v_neg, _ = evaluator.evaluate(-uv, 125.0, selection="all", flux_jy=0.6)
    np.testing.assert_allclose(v_neg, v_all.conj(), atol=2e-13, rtol=0)


def test_empty_order_returns_zero_and_rejects_renormalization() -> None:
    ordered = _synthetic_ordered_transfer(width=16, include_order1=False)
    evaluator = RegroupedOrderFourier(ordered, parent_width=4, order=20)
    uv = np.array([[0.0, 0.0], [10e9, 5e9]])

    v_1, bound = evaluator.evaluate(uv, 125.0, selection="n=1", flux_jy=0.6)
    np.testing.assert_array_equal(v_1, np.zeros(2, dtype=np.complex128))
    np.testing.assert_array_equal(bound, np.zeros(2, dtype=np.float64))

    with pytest.raises(ValueError, match="empty order selection"):
        evaluator.evaluate(uv, 125.0, selection="n=1", flux_jy=0.6, renormalize_component=True)


def test_long_baseline_truncation_bound_rejection_and_supersample_guard() -> None:
    ordered = _synthetic_ordered_transfer(width=16, include_order1=True)
    # Coarse parent_width=1 with low order=4 must reject 35 Gλ
    coarse = RegroupedOrderFourier(ordered, parent_width=1, order=4)
    uv_35 = np.array([[35e9, 35e9]])
    with pytest.raises(ValueError, match="truncation allowance exceeded"):
        coarse.evaluate(uv_35, 125.0, max_truncation_error=1e-12)

    bad_ss = _synthetic_ordered_transfer(width=16, supersample=3)
    with pytest.raises(ValueError, match="contributing"):
        RegroupedOrderFourier(bad_ss, parent_width=4, order=12)
