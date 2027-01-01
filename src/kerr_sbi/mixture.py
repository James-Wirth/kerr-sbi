import csv
import json
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from kerr_sbi.checkpoint import read_checkpoint
from kerr_sbi.data import (
    load_split,
    observation_input_options,
    prior_log_prob,
    theta_to_u,
    u_to_theta,
    validation_observations,
)
from kerr_sbi.evaluation import (
    bin_rows,
    check_prior_support,
    interval_statistics,
    paired_bootstrap,
    reference_observations,
)
from kerr_sbi.inference import LoadedPosterior, load_posterior
from kerr_sbi.obs_model import transform_observation
from kerr_sbi.persistence import file_sha256, write_json
from kerr_sbi.reference import compare_samples, mass_summary


def mixture_nll_from_component_log_probs(log_probs: np.ndarray) -> np.ndarray:
    arr = np.asarray(log_probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1:
        raise ValueError("component log_probs must have shape (n_components, n_observations)")
    if not np.isfinite(arr).all():
        raise ValueError("nonfinite component log_probs")
    max_lp = np.max(arr, axis=0)
    mix_lp = max_lp + np.log(np.mean(np.exp(arr - max_lp[None, :]), axis=0))
    return -mix_lp


def combine_equal_component_draws(component_draws: Sequence[np.ndarray]) -> np.ndarray:
    if not component_draws:
        raise ValueError("at least one component draw array is required")
    first_shape = component_draws[0].shape
    for arr in component_draws[1:]:
        if arr.shape != first_shape:
            raise ValueError("all component draw arrays must have identical shape")
    return np.concatenate(component_draws, axis=0)


def verify_compatible_components(posteriors: Sequence[LoadedPosterior]) -> None:
    if len(posteriors) < 2:
        raise ValueError("mixture requires at least two components")
    base = posteriors[0]
    for item in posteriors[1:]:
        if item.normalization != base.normalization:
            raise ValueError("mixture components must share normalization statistics")
        if item.identity["effective_sigma_n"] != base.identity["effective_sigma_n"]:
            raise ValueError("mixture components must share effective_sigma_n")
        if item.identity["config"]["prior"] != base.identity["config"]["prior"]:
            raise ValueError("mixture components must share prior bounds")
        if item.identity["dataset"]["seed"] != base.identity["dataset"]["seed"]:
            raise ValueError("mixture components must share training dataset seed")
        if observation_input_options(item.identity["config"]) != observation_input_options(
            base.identity["config"]
        ):
            raise ValueError("mixture components must share observation input options")


def evaluate_mixture(
    root: Path,
    run_names: Sequence[str],
    protocol: Mapping[str, Any],
    destination: Path,
    *,
    dev_draws_per_component: int = 667,
    reference_draws_per_component: int = 3333,
) -> dict[str, Any]:
    started = time.monotonic()
    development, reference = protocol["development"], protocol["reference"]
    analysis = protocol["analysis"]
    seeds = protocol["sampling"]["posterior_seeds"]
    posteriors: list[LoadedPosterior] = []
    component_provenance: list[dict[str, Any]] = []
    for run_name in run_names:
        run_dir = root / "runs" / run_name
        loaded = load_posterior(run_dir)
        identity = loaded.identity
        if identity["dummy"] or identity["overfit"]:
            raise ValueError(f"mixture requires noisy physical run: {run_name}")
        checkpoint, metadata = read_checkpoint(run_dir, identity)
        if metadata["summary"]["stop_reason"] not in ("complete", "early_stopping"):
            raise ValueError(f"training not completed: {run_name}")
        posteriors.append(loaded)
        component_provenance.append(
            {
                "run": run_name,
                "checkpoint": json.loads((run_dir / "latest.json").read_text()),
                "best_weights_sha256": file_sha256(checkpoint / "best.eqx"),
                "best_validation_nll": float(metadata["summary"]["best_validation_nll"]),
                "stop_step": int(metadata["summary"]["step"]),
            }
        )
    verify_compatible_components(posteriors)
    base_identity = posteriors[0].identity
    stats = posteriors[0].normalization
    sigma_n = base_identity["effective_sigma_n"]
    cfg = {**base_identity["config"], "project_root": root}
    dev = load_split(cfg, development["split"])
    if dev.metadata["seed"] == base_identity["dataset"]["seed"]:
        raise ValueError("development and training prior seeds overlap")
    if len(dev.idx) != development["count"]:
        raise ValueError("wrong development set size")
    input_transform, coord_conv = observation_input_options(base_identity["config"])
    z = validation_observations(
        jnp.asarray(dev.x),
        jnp.asarray(dev.idx),
        development["observation_noise_seed"],
        stats,
        sigma_n,
        input_transform=input_transform,
        coord_conv=coord_conv,
    )
    truth_u = theta_to_u(jnp.asarray(dev.theta), stats)
    reference_dir = root / reference["path"]
    report = json.loads((reference_dir / "summary.json").read_text())
    if not report["reference_certified"]:
        raise ValueError("reference is not certified")
    with np.load(reference_dir / "posteriors.npz") as data:
        a, c, mass, observations = [data[k] for k in ("a", "c", "reference_mass", "observations")]
    cases = report["cases"]
    if len(cases) != reference["cases"] or not np.allclose(mass.sum((1, 2)), 1):
        raise ValueError("invalid reference masses")
    if not np.array_equal(observations, reference_observations(dev, cases, sigma_n)):
        raise ValueError("reference observations mismatch")
    reference_z = transform_observation(
        jnp.asarray(observations),
        stats.asinh_scale,
        sigma_n,
        input_transform=input_transform,
        coord_conv=coord_conv,
    )
    reference_summary = mass_summary(a, c, mass)

    batch = development["batch_size"]
    log_prob_fn = eqx.filter_jit(lambda model, images, values: model.log_prob(images, values))
    dev_sample_fn = eqx.filter_jit(
        lambda model, images, key: model.sample(images, key, dev_draws_per_component)
    )
    ref_sample_fn = eqx.filter_jit(
        lambda model, images, key: model.sample(images, key, reference_draws_per_component)
    )

    destination.mkdir(parents=True, exist_ok=True)
    component_log_probs: list[np.ndarray] = []
    for posterior in posteriors:
        lp = np.concatenate(
            [
                np.asarray(
                    log_prob_fn(
                        posterior.model, z[start : start + batch], truth_u[start : start + batch]
                    ),
                    dtype=np.float64,
                )
                for start in range(0, len(z), batch)
            ]
        )
        component_log_probs.append(lp)
    component_lp_array = np.stack(component_log_probs, axis=0)
    nll_mix = mixture_nll_from_component_log_probs(component_lp_array)
    prior_nll = np.asarray(-prior_log_prob(truth_u, stats), dtype=np.float64)
    mean_component_nll = (-component_lp_array).mean(axis=0)
    jensen_gain = mean_component_nll - nll_mix

    levels = analysis["coverage_levels"]
    headline = str(analysis["headline_coverage_level"])
    repetitions: dict[str, Any] = {}
    reference_medians: dict[str, Any] = {}
    reference_comparisons: dict[int, dict[str, Any]] = {}
    per_mix_by_seed: dict[int, dict[str, np.ndarray]] = {}
    bin_table: list[dict[str, Any]] = []
    reference_rows: list[dict[str, Any]] = []

    for seed in seeds:
        dev_components: list[np.ndarray] = []
        ref_components: list[np.ndarray] = []
        for comp_idx, posterior in enumerate(posteriors):
            comp_batches = []
            for start in range(0, len(z), batch):
                key = jax.random.fold_in(jax.random.fold_in(jax.random.key(seed), start), comp_idx)
                u = dev_sample_fn(posterior.model, z[start : start + batch], key)
                comp_batches.append(np.asarray(u_to_theta(u, stats)))
            dev_components.append(np.concatenate(comp_batches, axis=1))
            ref_key = jax.random.fold_in(jax.random.key(seed), comp_idx)
            ref_u = ref_sample_fn(posterior.model, reference_z, ref_key)
            ref_components.append(np.asarray(u_to_theta(ref_u, stats)))
        theta_mix = combine_equal_component_draws(dev_components)
        reference_theta_mix = combine_equal_component_draws(ref_components)
        check_prior_support(theta_mix, cfg["prior"])
        check_prior_support(reference_theta_mix, cfg["prior"])

        artifact = destination / f"samples_{seed}.npz"
        np.savez(
            artifact,
            theta=theta_mix,
            reference_theta=reference_theta_mix,
            nll=nll_mix,
            component_nll=-component_lp_array,
            prior_nll=prior_nll,
            truth_theta=dev.theta,
            idx=dev.idx,
        )
        rep_report, per_mix = interval_statistics(theta_mix, dev.theta, nll_mix, prior_nll, levels)
        repetitions[str(seed)] = rep_report
        per_mix_by_seed[seed] = per_mix
        if seed == seeds[0]:
            bin_table = bin_rows(
                "mixture_3seed", theta_mix, dev.theta, nll_mix, prior_nll, analysis
            )
        comparison = compare_samples(a, c, mass, reference_theta_mix)
        reference_std = np.asarray(reference_summary["std"])
        comparison["signed_mean_shift_in_std"] = (
            (reference_theta_mix.mean(0) - reference_summary["mean"]) / reference_std
        ).tolist()
        comparison["std_ratio"] = (reference_theta_mix.std(0) / reference_std).tolist()
        reference_comparisons[seed] = comparison
        reference_medians[str(seed)] = {
            key: np.median(comparison[key], axis=0).tolist()
            for key in (
                "marginal_cdf_change",
                "mean_shift_in_std",
                "relative_std_change",
                "signed_mean_shift_in_std",
                "std_ratio",
            )
        }
        write_json(
            destination / f"reference_{seed}.json",
            {
                "sampling_seed": seed,
                "cases": cases,
                "comparison": comparison,
                "reference_summary": reference_summary,
                "samples_sha256": file_sha256(artifact),
            },
        )
        for index, case in enumerate(cases):
            reference_rows.append(
                {
                    "run": "mixture_3seed",
                    "sampling_seed": seed,
                    "case": index,
                    "dev_idx": case["dev_idx"],
                    "observation_noise_seed": case["noise_seed"],
                    "true_spin": case["truth"][0],
                    "true_inclination_deg": case["truth"][1],
                    "spin_cdf_error": comparison["marginal_cdf_change"][index][0],
                    "cos_inclination_cdf_error": comparison["marginal_cdf_change"][index][1],
                    "spin_signed_mean_shift_ref_std": comparison["signed_mean_shift_in_std"][index][
                        0
                    ],
                    "inclination_signed_mean_shift_ref_std": comparison["signed_mean_shift_in_std"][
                        index
                    ][1],
                    "spin_std_ratio": comparison["std_ratio"][index][0],
                    "inclination_std_ratio": comparison["std_ratio"][index][1],
                }
            )

    primary = seeds[0]
    mc_change: dict[str, Any] = {}
    if len(seeds) > 1:
        first, second = repetitions[str(seeds[0])], repetitions[str(seeds[1])]
        first_ref, second_ref = reference_medians[str(seeds[0])], reference_medians[str(seeds[1])]
        mc_change = {
            key: np.abs(np.array(second[key]) - first[key]).tolist()
            for key in ("rmse", "mean_std", "mean_width90")
        }
        mc_change["coverage"] = np.abs(
            np.array(second["coverage"][headline]["value"]) - first["coverage"][headline]["value"]
        ).tolist()
        mc_change["median_reference_cdf"] = np.abs(
            np.array(second_ref["marginal_cdf_change"]) - first_ref["marginal_cdf_change"]
        ).tolist()

    summary: dict[str, Any] = {
        "completed_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": time.monotonic() - started,
        "components": list(run_names),
        "weights": [1.0 / len(run_names)] * len(run_names),
        "dev_draws_per_component": dev_draws_per_component,
        "dev_total_draws": dev_draws_per_component * len(run_names),
        "reference_draws_per_component": reference_draws_per_component,
        "reference_total_draws": reference_draws_per_component * len(run_names),
        "component_provenance": component_provenance,
        "dataset_arrays": dev.metadata["arrays"],
        "reference_archive_sha256": file_sha256(reference_dir / "posteriors.npz"),
        "jensen_diversity_gain": {
            "mean_component_nll": float(mean_component_nll.mean()),
            "mixture_nll": float(nll_mix.mean()),
            "mean_gain": float(jensen_gain.mean()),
            "median_gain": float(np.median(jensen_gain)),
            "min_gain": float(np.min(jensen_gain)),
            "max_gain": float(np.max(jensen_gain)),
            "per_component_mean_nll": {
                name: float((-component_lp_array[idx]).mean()) for idx, name in enumerate(run_names)
            },
        },
        "repetitions": repetitions,
        "reference": reference_medians,
        "mc_absolute_repeat_change": mc_change,
    }

    threshold = float(analysis["descriptive_cdf_threshold"])
    mix_cdf = np.asarray(reference_comparisons[primary]["marginal_cdf_change"], dtype=np.float64)
    mix_std_ratio = np.asarray(reference_comparisons[primary]["std_ratio"], dtype=np.float64)
    summary["mixture_reference_counts"] = {
        "descriptive_cdf_threshold": threshold,
        "cdf_above_threshold_count": np.sum(mix_cdf > threshold, axis=0).tolist(),
        "wider_than_reference_count": np.sum(mix_std_ratio > 1.0, axis=0).tolist(),
    }

    write_json(destination / "summary.json", summary)
    with (destination / "bins.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(bin_table[0]))
        writer.writeheader()
        writer.writerows(bin_table)
    with (destination / "reference_cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(reference_rows[0]))
        writer.writeheader()
        writer.writerows(reference_rows)
    return summary


def compare_mixture_against_single_seeds(
    mixture_dir: Path,
    stage1_eval_dir: Path,
    component_runs: Sequence[str],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    primary = protocol["sampling"]["posterior_seeds"][0]
    analysis = protocol["analysis"]
    levels = analysis["coverage_levels"]
    threshold = float(analysis["descriptive_cdf_threshold"])

    with np.load(mixture_dir / f"samples_{primary}.npz") as data:
        mix_theta, truth, mix_nll, prior_nll = [
            data[k] for k in ("theta", "truth_theta", "nll", "prior_nll")
        ]
    _, per_mix = interval_statistics(mix_theta, truth, mix_nll, prior_nll, levels)

    rng = np.random.default_rng(analysis["bootstrap_seed"])
    indices = rng.integers(0, len(truth), (analysis["bootstrap_repeats"], len(truth)))

    paired_vs_single: dict[str, Any] = {}
    single_cdfs: list[np.ndarray] = []
    single_signed: list[np.ndarray] = []
    single_ratios: list[np.ndarray] = []
    for run in component_runs:
        with np.load(stage1_eval_dir / run / f"samples_{primary}.npz") as data:
            theta, s_truth, nll, s_prior = [
                data[k] for k in ("theta", "truth_theta", "nll", "prior_nll")
            ]
        if not np.array_equal(truth, s_truth):
            raise ValueError(f"truth mismatch for {run}")
        _, per_single = interval_statistics(theta, truth, nll, s_prior, levels)
        paired_vs_single[run] = paired_bootstrap(per_mix, per_single, indices, levels)
        ref_data = json.loads((stage1_eval_dir / run / f"reference_{primary}.json").read_text())
        single_cdfs.append(np.asarray(ref_data["comparison"]["marginal_cdf_change"]))
        single_signed.append(np.asarray(ref_data["comparison"]["signed_mean_shift_in_std"]))
        single_ratios.append(np.asarray(ref_data["comparison"]["std_ratio"]))

    mix_ref = json.loads((mixture_dir / f"reference_{primary}.json").read_text())
    mix_cdf = np.asarray(mix_ref["comparison"]["marginal_cdf_change"])
    mix_signed = np.asarray(mix_ref["comparison"]["signed_mean_shift_in_std"])
    mix_ratios = np.asarray(mix_ref["comparison"]["std_ratio"])
    single_cdf_arr = np.stack(single_cdfs, axis=0)
    single_signed_arr = np.stack(single_signed, axis=0)
    single_ratios_arr = np.stack(single_ratios, axis=0)

    mean_single_cdf = single_cdf_arr.mean(axis=0)
    median_single_cdf = np.median(single_cdf_arr, axis=0)
    min_single_cdf = single_cdf_arr.min(axis=0)
    max_single_cdf = single_cdf_arr.max(axis=0)
    all_single_above = np.all(single_cdf_arr > threshold, axis=0)
    any_single_above = np.any(single_cdf_arr > threshold, axis=0)
    mix_above = mix_cdf > threshold

    per_case_decomposition: list[dict[str, Any]] = []
    for idx, case in enumerate(mix_ref["cases"]):
        per_case_decomposition.append(
            {
                "case": idx,
                "dev_idx": int(case["dev_idx"]),
                "noise_seed": int(case["noise_seed"]),
                "true_spin": float(case["truth"][0]),
                "true_inclination_deg": float(case["truth"][1]),
                "spin_single_cdfs": single_cdf_arr[:, idx, 0].tolist(),
                "spin_single_mean_cdf": float(mean_single_cdf[idx, 0]),
                "spin_single_range_cdf": float(max_single_cdf[idx, 0] - min_single_cdf[idx, 0]),
                "spin_mixture_cdf": float(mix_cdf[idx, 0]),
                "spin_cdf_reduction_vs_mean": float(mean_single_cdf[idx, 0] - mix_cdf[idx, 0]),
                "spin_persists_above_threshold": bool(mix_above[idx, 0]),
                "spin_all_single_above_threshold": bool(all_single_above[idx, 0]),
                "cos_i_single_cdfs": single_cdf_arr[:, idx, 1].tolist(),
                "cos_i_single_mean_cdf": float(mean_single_cdf[idx, 1]),
                "cos_i_single_range_cdf": float(max_single_cdf[idx, 1] - min_single_cdf[idx, 1]),
                "cos_i_mixture_cdf": float(mix_cdf[idx, 1]),
                "cos_i_cdf_reduction_vs_mean": float(mean_single_cdf[idx, 1] - mix_cdf[idx, 1]),
                "cos_i_persists_above_threshold": bool(mix_above[idx, 1]),
                "cos_i_all_single_above_threshold": bool(all_single_above[idx, 1]),
                "spin_mixture_signed_shift": float(mix_signed[idx, 0]),
                "inclination_mixture_signed_shift": float(mix_signed[idx, 1]),
                "spin_mixture_std_ratio": float(mix_ratios[idx, 0]),
                "inclination_mixture_std_ratio": float(mix_ratios[idx, 1]),
                "spin_single_mean_std_ratio": float(single_ratios_arr[:, idx, 0].mean()),
                "inclination_single_mean_std_ratio": float(single_ratios_arr[:, idx, 1].mean()),
                "same_sign_all_single_spin": bool(
                    np.all(single_signed_arr[:, idx, 0] > 0)
                    or np.all(single_signed_arr[:, idx, 0] < 0)
                ),
                "same_sign_all_single_inclination": bool(
                    np.all(single_signed_arr[:, idx, 1] > 0)
                    or np.all(single_signed_arr[:, idx, 1] < 0)
                ),
            }
        )

    decomposition = {
        "component_runs": list(component_runs),
        "primary_posterior_seed": primary,
        "paired_mixture_minus_single": paired_vs_single,
        "variance_vs_bias_18cases": {
            "descriptive_cdf_threshold": threshold,
            "all_3_single_above_threshold": np.sum(all_single_above, axis=0).tolist(),
            "any_single_above_threshold": np.sum(any_single_above, axis=0).tolist(),
            "mixture_above_threshold": np.sum(mix_above, axis=0).tolist(),
            "persisted_of_all_3_single": np.sum(all_single_above & mix_above, axis=0).tolist(),
            "resolved_of_all_3_single": np.sum(all_single_above & (~mix_above), axis=0).tolist(),
            "new_in_mixture_only": np.sum((~all_single_above) & mix_above, axis=0).tolist(),
            "per_component_above_threshold": {
                run: np.sum(single_cdf_arr[idx] > threshold, axis=0).tolist()
                for idx, run in enumerate(component_runs)
            },
            "median_single_cdf_per_component": {
                run: np.median(single_cdf_arr[idx], axis=0).tolist()
                for idx, run in enumerate(component_runs)
            },
            "median_of_casewise_mean_single_cdf": np.median(mean_single_cdf, axis=0).tolist(),
            "median_of_casewise_median_single_cdf": np.median(median_single_cdf, axis=0).tolist(),
            "median_mixture_cdf": np.median(mix_cdf, axis=0).tolist(),
            "median_cdf_reduction_vs_mean_single": np.median(
                mean_single_cdf - mix_cdf, axis=0
            ).tolist(),
            "mean_cdf_reduction_vs_mean_single": np.mean(
                mean_single_cdf - mix_cdf, axis=0
            ).tolist(),
            "median_casewise_single_seed_range": np.median(
                max_single_cdf - min_single_cdf, axis=0
            ).tolist(),
            "mixture_better_than_mean_single_count": np.sum(
                mix_cdf < mean_single_cdf, axis=0
            ).tolist(),
            "mixture_better_than_all_single_count": np.sum(
                mix_cdf < min_single_cdf, axis=0
            ).tolist(),
            "median_mixture_std_ratio": np.median(mix_ratios, axis=0).tolist(),
            "median_single_mean_std_ratio": np.median(
                single_ratios_arr.mean(axis=0), axis=0
            ).tolist(),
        },
        "per_case": per_case_decomposition,
    }
    write_json(mixture_dir / "comparison_vs_single.json", decomposition)
    return decomposition
