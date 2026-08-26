"""Hybrid legacy/current-runtime dataset and validation-loss audits."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

import numpy as np


class TransitionAdapter(Protocol):
    def restore(self, state: np.ndarray, model_xml: str | None) -> Any: ...
    def step(self, action: np.ndarray) -> Any: ...
    def sim_state(self) -> np.ndarray: ...
    def close(self) -> None: ...


_MODEL_GRAPH_INCOMPATIBILITY = 'No "geom" with name'


def assess_recorded_model_xml_restore(
    legacy: Path, adapter_factory: Callable[[], TransitionAdapter], *, trajectory_ids: Iterable[str],
) -> dict[str, Any]:
    """Test the recorded XML restore contract before transition replay.

    Robosuite v1.5.1 maintains robot-model geometry identifiers in Python.  An
    older serialized XML can reference a model graph with a different naming
    convention even after all asset files are available.  This assessment
    probes every unique selected XML with its first selected state.  It permits
    the current-runtime, state-only diagnostic only when *all* selected XMLs
    exhibit that exact known graph incompatibility; any other or mixed outcome
    is an invalid run rather than an implicit rescue.
    """
    import h5py

    selected: list[str]
    rows: list[dict[str, Any]] = []
    by_hash: dict[str, dict[str, Any]] = {}
    with h5py.File(legacy, "r") as handle:
        data = handle.get("data")
        if not isinstance(data, h5py.Group):
            raise ValueError("legacy dataset has no /data group")
        selected = _selected_ids(data, trajectory_ids)
        if not selected:
            raise ValueError("recorded-model XML assessment selection is empty")
        for trajectory_id in selected:
            demo = data[trajectory_id]
            states = np.asarray(demo.get("states"), dtype=np.float64)
            if states.ndim != 2 or not len(states) or not np.isfinite(states[0]).all():
                raise ValueError(f"{trajectory_id} has no finite initial state for XML assessment")
            model_xml = demo.attrs.get("model_file")
            if isinstance(model_xml, bytes):
                model_xml = model_xml.decode("utf-8")
            if not isinstance(model_xml, str) or not model_xml:
                raise ValueError(f"{trajectory_id} has no model XML")
            digest = hashlib.sha256(model_xml.encode("utf-8")).hexdigest()
            outcome = by_hash.get(digest)
            if outcome is None:
                adapter = adapter_factory()
                try:
                    adapter.restore(states[0], model_xml)
                    value = np.asarray(adapter.sim_state(), dtype=np.float64)
                    if value.shape != states[0].shape or not np.isfinite(value).all():
                        raise ValueError("recorded XML restore returned an invalid simulator state")
                    outcome = {"status": "COMPATIBLE", "error": None}
                except Exception as error:
                    message = str(error)
                    outcome = {
                        "status": "MODEL_GRAPH_INCOMPATIBLE" if _MODEL_GRAPH_INCOMPATIBILITY in message else "OTHER_FAILURE",
                        "error": message,
                    }
                finally:
                    adapter.close()
                by_hash[digest] = outcome
            rows.append({"trajectory_id": trajectory_id, "model_xml_sha256": digest, **outcome})
    statuses = {str(row["status"]) for row in rows}
    if statuses == {"COMPATIBLE"}:
        mode = "RECORDED_XML"
        allowed = True
    elif statuses == {"MODEL_GRAPH_INCOMPATIBLE"}:
        mode = "CURRENT_RUNTIME_STATE_ONLY"
        allowed = True
    else:
        mode = "INVALID"
        allowed = False
    return {
        "schema_version": "collector-recorded-model-xml-restore-assessment/v1",
        "scientific_evidence": False,
        "trajectory_count": len(selected), "trajectory_ids": selected,
        "unique_model_xml_count": len(by_hash), "rows": rows,
        "transition_restore_mode": mode,
        "state_only_diagnostic_permitted": mode == "CURRENT_RUNTIME_STATE_ONLY",
        "assessment_passed": allowed,
        "locked_test_values_accessed": False,
        "interpretation": (
            "state-only mode is a non-scientific current-runtime diagnostic; it does not establish recorded-XML parity"
            if mode == "CURRENT_RUNTIME_STATE_ONLY" else "recorded XML restore compatibility was assessed before replay"
        ),
    }


def classify_candidate_mismatch(summary: dict[str, Any], *, minimum_transitions: int = 1000) -> dict[str, Any]:
    """Apply the prospective candidate thresholds without altering historical evidence."""
    if int(summary.get("same_runtime_repetitions", 0)) != 3:
        return {"classification": "INVALID", "reason": "three same-runtime replicas were not used"}
    if int(summary.get("transition_count", 0)) < minimum_transitions:
        return {"classification": "INVALID", "reason": "transition coverage is below the locked minimum"}
    candidate = summary.get("legacy_candidate_linf")
    replay = summary.get("same_runtime_self_linf")
    if not isinstance(candidate, dict) or not isinstance(replay, dict):
        return {"classification": "INVALID", "reason": "transition summaries are absent"}
    if candidate.get("finite_count") != candidate.get("count") or replay.get("finite_count") != replay.get("count"):
        return {"classification": "INVALID", "reason": "transition evidence contains non-finite values"}
    values = (candidate.get("median"), candidate.get("q99"), replay.get("median"), replay.get("q99"))
    if any(not isinstance(value, (int, float)) or not np.isfinite(value) for value in values):
        return {"classification": "INVALID", "reason": "transition quantiles are not finite"}
    median_limit = max(2.0 * float(replay["median"]), 1.0e-5)
    q99_limit = max(3.0 * float(replay["q99"]), 1.0e-4)
    passed = float(candidate["median"]) <= median_limit and float(candidate["q99"]) <= q99_limit
    return {
        "classification": "SMALL" if passed else "SUBSTANTIAL",
        "candidate_median": float(candidate["median"]), "candidate_q99": float(candidate["q99"]),
        "self_median": float(replay["median"]), "self_q99": float(replay["q99"]),
        "median_limit": median_limit, "q99_limit": q99_limit,
        "median_passed": float(candidate["median"]) <= median_limit,
        "q99_passed": float(candidate["q99"]) <= q99_limit,
    }


def distribution_summary(values: np.ndarray) -> dict[str, Any]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = np.isfinite(flat)
    if not finite.any():
        return {"count": int(flat.size), "finite_count": 0, "mean": None, "median": None,
                "q95": None, "q99": None, "maximum": None}
    good = np.abs(flat[finite])
    return {"count": int(flat.size), "finite_count": int(finite.sum()), "mean": float(np.mean(good)),
            "median": float(np.median(good)), "q95": float(np.quantile(good, 0.95)),
            "q99": float(np.quantile(good, 0.99)), "maximum": float(np.max(good))}


def _selected_ids(data: Any, trajectory_ids: Iterable[str] | None) -> list[str]:
    available = set(data)
    if trajectory_ids is None:
        return sorted(available)
    requested = list(trajectory_ids)
    if len(requested) != len(set(requested)):
        raise ValueError("trajectory selection contains duplicate IDs")
    missing = sorted(set(requested) - available)
    if missing:
        raise ValueError(f"trajectory selection contains absent IDs: {missing[:3]}")
    return requested


def action_target_support(path: Path, trajectory_ids: Iterable[str] | None = None) -> dict[str, Any]:
    import h5py

    per_dimension: list[list[np.ndarray]] = [[] for _ in range(7)]
    anomalies = []
    trajectories = 0
    with h5py.File(path, "r") as handle:
        data = handle.get("data")
        if not isinstance(data, h5py.Group):
            raise ValueError("dataset has no /data group")
        selected = _selected_ids(data, trajectory_ids)
        if not selected:
            raise ValueError("action-support selection is empty")
        for trajectory_id in selected:
            actions = np.asarray(data[trajectory_id].get("actions"))
            if actions.ndim != 2 or actions.shape[1] != 7:
                raise ValueError(f"{trajectory_id} does not contain seven-dimensional actions")
            trajectories += 1
            for dimension in range(7):
                per_dimension[dimension].append(actions[:, dimension])
            bad = np.argwhere(~np.isfinite(actions) | (np.abs(actions) > 1.0))
            if bad.size:
                anomalies.append({"trajectory_id": trajectory_id, "count": int(len(bad)),
                                  "first": [int(x) for x in bad[0]]})
    columns = [np.concatenate(values) for values in per_dimension]
    return {
        "schema_version": "collector-action-target-support/v1", "scientific_evidence": False,
        "trajectory_count": trajectories, "trajectory_ids": selected,
        "per_dimension": [{"dimension": i, "minimum": float(np.min(values)), "maximum": float(np.max(values)),
                           "near_boundary_mass": float(np.mean(np.abs(values) >= 0.95)),
                           "out_of_range_count": int(np.sum(np.abs(values) > 1.0))}
                          for i, values in enumerate(columns)],
        "gripper_value_counts": {str(float(value)): int(count) for value, count in zip(*np.unique(columns[6], return_counts=True))},
        "anomalies": anomalies,
    }


def observation_shift_rows(legacy: Path, derived: Path, keys: Iterable[str],
                           trajectory_ids: Iterable[str] | None = None) -> list[dict[str, Any]]:
    import h5py

    rows = []
    with h5py.File(legacy, "r") as old, h5py.File(derived, "r") as new:
        old_data, new_data = old.get("data"), new.get("data")
        if not isinstance(old_data, h5py.Group) or not isinstance(new_data, h5py.Group):
            raise ValueError("both datasets must contain /data")
        common = _selected_ids(old_data, trajectory_ids)
        missing_new = sorted(set(common) - set(new_data))
        if missing_new:
            raise ValueError(f"derived dataset lacks selected trajectories: {missing_new[:3]}")
        if not common:
            raise ValueError("datasets have no common trajectories")
        for key in keys:
            differences = []
            finite_mismatches = 0
            for trajectory_id in common:
                left = np.asarray(old_data[trajectory_id]["obs"][key])
                right = np.asarray(new_data[trajectory_id]["obs"][key])
                if left.shape != right.shape:
                    raise ValueError(f"shape mismatch for {trajectory_id}/{key}")
                finite_mismatches += int(np.sum(np.isfinite(left) != np.isfinite(right)))
                differences.append(left.astype(np.float64) - right.astype(np.float64))
            merged = np.concatenate([value.reshape(-1) for value in differences])
            summary = distribution_summary(merged)
            scale = float(np.std(np.concatenate([
                np.asarray(old_data[item]["obs"][key], dtype=np.float64).reshape(-1) for item in common
            ])))
            rows.append({"feature_family": key, **summary, "standardised_mean_absolute_difference":
                         summary["mean"] / max(scale, 1e-12) if summary["mean"] is not None else None,
                         "finite_mismatch_count": finite_mismatches})
    return rows


def legacy_transition_mismatch(
    legacy: Path, adapter_factory: Callable[[], TransitionAdapter], *, repetitions: int = 3,
    trajectory_ids: Iterable[str] | None = None, recorded_model_xml_mode: str = "RECORDED_XML",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Replay every usable legacy transition in the current runtime.

    Candidate error is kept separate from the same-runtime replay floor. No
    universal tolerance or pass/fail threshold is imposed by this diagnostic.
    """
    import h5py

    if repetitions < 3:
        raise ValueError("transition mismatch requires three same-runtime replicas")
    if recorded_model_xml_mode not in {"RECORDED_XML", "CURRENT_RUNTIME_STATE_ONLY"}:
        raise ValueError("transition mismatch has an invalid recorded-model XML restore mode")
    adapters = [adapter_factory() for _ in range(repetitions)]
    rows: list[dict[str, Any]] = []
    legacy_linf: list[float] = []
    self_linf: list[float] = []
    selected: list[str] = []
    try:
        with h5py.File(legacy, "r") as handle:
            data = handle.get("data")
            if not isinstance(data, h5py.Group):
                raise ValueError("legacy dataset has no /data group")
            selected = _selected_ids(data, trajectory_ids)
            if not selected:
                raise ValueError("transition selection is empty")
            for trajectory_id in selected:
                demo = data[trajectory_id]
                states = np.asarray(demo.get("states"), dtype=np.float64)
                actions = np.asarray(demo.get("actions"), dtype=np.float64)
                if states.ndim != 2 or actions.ndim != 2 or actions.shape[1:] != (7,):
                    raise ValueError(f"{trajectory_id} has malformed states or actions")
                usable = min(len(actions), len(states) - 1)
                if usable <= 0:
                    raise ValueError(f"{trajectory_id} has no usable legacy transitions")
                model = demo.attrs.get("model_file")
                if isinstance(model, bytes):
                    model = model.decode("utf-8")
                if not isinstance(model, str) or not model:
                    raise ValueError(f"{trajectory_id} has no model XML")
                for timestep in range(usable):
                    predicted = []
                    for repetition, adapter in enumerate(adapters):
                        adapter.restore(states[timestep], model if (
                            recorded_model_xml_mode == "RECORDED_XML" and timestep == 0
                        ) else None)
                        adapter.step(actions[timestep])
                        value = np.asarray(adapter.sim_state(), dtype=np.float64)
                        if value.shape != states[timestep + 1].shape or not np.isfinite(value).all():
                            raise ValueError(f"{trajectory_id}/{timestep} produced an invalid current-runtime state")
                        predicted.append(value)
                    candidate_delta = predicted[0] - states[timestep + 1]
                    pairwise = [predicted[left] - predicted[right]
                                for left in range(repetitions) for right in range(left + 1, repetitions)]
                    candidate_linf = float(np.max(np.abs(candidate_delta)))
                    candidate_rmse = float(np.sqrt(np.mean(np.square(candidate_delta))))
                    candidate_l2 = float(np.linalg.norm(candidate_delta))
                    replay_linf = float(max(np.max(np.abs(value)) for value in pairwise))
                    replay_rmse = float(max(np.sqrt(np.mean(np.square(value))) for value in pairwise))
                    legacy_linf.append(candidate_linf); self_linf.append(replay_linf)
                    rows.append({
                        "trajectory_id": trajectory_id, "timestep": timestep,
                        "state_dimension": int(candidate_delta.size),
                        "legacy_candidate_linf": candidate_linf,
                        "legacy_candidate_rmse": candidate_rmse,
                        "legacy_candidate_l2": candidate_l2,
                        "same_runtime_self_linf_max": replay_linf,
                        "same_runtime_self_rmse_max": replay_rmse,
                        "scientific_evidence": False,
                    })
    finally:
        for adapter in adapters:
            adapter.close()
    if not rows:
        raise ValueError("legacy transition mismatch produced no rows")
    resolution_rows = []
    for adapter in adapters:
        records = getattr(adapter, "model_xml_resolutions", ())
        if records is None or not isinstance(records, list):
            continue
        resolution_rows.extend(records)
    unique_resolutions: dict[tuple[Any, ...], dict[str, Any]] = {}
    for item in resolution_rows:
        if not isinstance(item, dict):
            raise ValueError("adapter returned malformed recorded-model XML attestation")
        key = (
            item.get("original_model_xml_sha256"), item.get("resolved_model_xml_sha256"),
            tuple(str(entry.get("relative_path")) for entry in item.get("legacy_asset_rewrites", ())),
        )
        unique_resolutions.setdefault(key, item)
    return rows, {
        "schema_version": "collector-legacy-transition-mismatch/v1",
        "scientific_evidence": False,
        "transition_count": len(rows), "same_runtime_repetitions": repetitions,
        "trajectory_count": len(selected), "trajectory_ids": selected,
        "recorded_model_xml_restore_mode": recorded_model_xml_mode,
        "recorded_model_xml_loaded_during_transition_replay": recorded_model_xml_mode == "RECORDED_XML",
        "legacy_candidate_linf": distribution_summary(np.asarray(legacy_linf)),
        "same_runtime_self_linf": distribution_summary(np.asarray(self_linf)),
        "recorded_model_xml_resolutions": list(unique_resolutions.values()),
        "recorded_model_xml_resolution_count": len(resolution_rows),
        "interpretation": "compare distributions directly; no universal tolerance was invented",
    }


def _selection_record(path: Path) -> dict[str, Any]:
    prefix = "HISPA_COLLECTOR_SELECTION="
    records = [json.loads(line.removeprefix(prefix)) for line in path.read_text(encoding="utf-8").splitlines()
               if line.startswith(prefix)]
    if len(records) != 1:
        raise ValueError("training log has no unique selection record")
    return records[0]


def selection_curve_from_log(path: Path) -> list[dict[str, Any]]:
    record = _selection_record(path)
    candidates = record.get("checkpoint_candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("selection record has no checkpoint candidates")
    return [{"epoch": int(item["epoch"]),
             "trajectory_validation_loss": float(item["trajectory_validation_loss"]),
             "selected": item == record.get("selection"), "scientific_evidence": False}
            for item in candidates]


def reconstruct_selection_from_log(path: Path, expected_value: float = 1342070.5875) -> dict[str, Any]:
    record = _selection_record(path)
    candidates = record.get("checkpoint_candidates")
    selected = record.get("selection")
    if not isinstance(candidates, list) or not candidates or not isinstance(selected, dict):
        raise ValueError("selection record is incomplete")
    minimum = min(float(item["trajectory_validation_loss"]) for item in candidates)
    chosen = min((item for item in candidates if float(item["trajectory_validation_loss"]) == minimum),
                 key=lambda item: int(item["epoch"]))
    if selected != chosen:
        raise ValueError("selection is not the earliest minimum")
    actual = float(selected["trajectory_validation_loss"])
    return {
        "schema_version": "collector-validation-loss-reconstruction/v1", "scientific_evidence": False,
        "recorded_value": actual, "expected_locked_value": expected_value,
        "exact_value_reproduced_from_retained_log": actual == expected_value,
        "selected_epoch": int(selected["epoch"]),
        "formula": "BC_RNN_GMM negative log likelihood: -mean(log_prob(actions)) per loader batch",
        "trajectory_aggregation": "run_epoch per complete validation trajectory, then unweighted mean across 30 trajectories",
        "sequence_length": 10, "padding": "Robomimic SequenceDataset pad_seq_length=true",
        "target_space": "raw stored action space; action normalization absent",
        "selection_rule": "earliest checkpoint attaining minimum complete-trajectory validation loss",
        "dynamic_checkpoint_recomputation_required": True,
    }


def recompute_checkpoint_validation_loss(
    checkpoint: Path, dataset: Path, *, epoch: int = 450, expected_value: float = 1342070.5875,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Re-evaluate the retained checkpoint using the original complete-demo rule."""
    import torch
    from torch.utils.data import DataLoader, Subset
    import robomimic.utils.file_utils as file_utils
    import robomimic.utils.train_utils as train_utils

    checkpoint_payload = file_utils.load_dict_from_checkpoint(str(checkpoint))
    config, _ = file_utils.config_from_checkpoint(ckpt_dict=checkpoint_payload)
    keys = checkpoint_payload.get("shape_metadata", {}).get("all_obs_keys")
    if not isinstance(keys, list) or not keys:
        raise ValueError("checkpoint does not retain observation keys")
    with config.values_unlocked():
        config.train.data = str(dataset.resolve(strict=True))
        config.train.num_data_workers = 0
    validset = train_utils.dataset_factory(
        config, keys, filter_by_attribute=config.train.hdf5_validation_filter_key,
    )
    if len(validset.demos) != 30:
        raise ValueError(f"dynamic loss reconstruction requires 30 validation demos, found {len(validset.demos)}")
    rollout, _ = file_utils.policy_from_checkpoint(ckpt_path=str(checkpoint), verbose=False)
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for demo_id in validset.demos:
            indices = [index for index, value in validset._index_to_demo_id.items() if value == demo_id]
            if not indices:
                raise ValueError(f"validation trajectory {demo_id} has no loader samples")
            loader = DataLoader(Subset(validset, indices), batch_size=config.train.batch_size,
                                shuffle=False, num_workers=0, drop_last=False)
            log = train_utils.run_epoch(
                model=rollout.policy, data_loader=loader, epoch=epoch, validate=True,
                num_steps=None, obs_normalization_stats=rollout.obs_normalization_stats,
            )
            value = float(log.get("Loss", float("nan")))
            if not np.isfinite(value):
                raise ValueError(f"validation loss for {demo_id} is non-finite")
            rows.append({"trajectory_id": str(demo_id), "loss": value, "scientific_evidence": False})
    computed = float(np.mean([row["loss"] for row in rows]))
    relative_error = abs(computed - expected_value) / max(abs(expected_value), np.finfo(np.float64).tiny)
    return rows, {
        "schema_version": "collector-validation-loss-dynamic-reconstruction/v1",
        "scientific_evidence": False, "checkpoint_epoch": epoch,
        "trajectory_count": len(rows), "computed_value": computed,
        "expected_retained_value": expected_value,
        "absolute_error": abs(computed - expected_value), "relative_error": relative_error,
        "tolerance": 1.0e-6, "reconstruction_passed": relative_error <= 1.0e-6,
        "exact_value_reproduced": computed == expected_value,
        "aggregation": "unweighted mean of 30 complete-trajectory run_epoch Loss values",
    }
