from __future__ import annotations

import json
from pathlib import Path

import pytest

from hispa.governance.v5_inputs import validate_c1_input_dataset_receipt
from hispa.kaggle.storage import (
    KaggleStorageError,
    create_once_and_verify,
    inventory,
    private_dataset_handle,
    validate_dataset_receipt,
    verify_remote_version,
    wait_until_ready,
)


def _custody(tmp_path: Path) -> Path:
    root = tmp_path / "custody"
    (root / "payload" / "nested").mkdir(parents=True)
    (root / "payload" / "nested" / "state.bin").write_bytes(b"state")
    (root / "archive.zip").write_bytes(b"archive")
    (root / "executed_notebook.ipynb").write_text("{}\n", encoding="utf-8")
    return root


def test_dataset_handle_is_deterministic_and_safe() -> None:
    first = private_dataset_handle(
        "ranamuhammadahmed6", "collector_training", "20260923T010203Z"
    )
    second = private_dataset_handle(
        "ranamuhammadahmed6", "collector_training", "20260923T010203Z"
    )
    assert first == second
    assert first.startswith("ranamuhammadahmed6/hispa-v5-")
    with pytest.raises(KaggleStorageError):
        private_dataset_handle(
            "bad owner", "collector_training", "20260923T010203Z"
        )


def test_inventory_is_recursive_and_rejects_symlinks(tmp_path: Path) -> None:
    root = _custody(tmp_path)
    values = inventory(root)
    assert "payload/nested/state.bin" in values
    link = root / "payload" / "bad-link"
    try:
        link.symlink_to(root / "archive.zip")
    except OSError:
        pytest.skip("symlinks unavailable on this platform")
    with pytest.raises(KaggleStorageError, match="symlink"):
        inventory(root)


def test_wait_until_ready_rejects_version_drift() -> None:
    with pytest.raises(KaggleStorageError, match="version 2"):
        wait_until_ready(
            "owner/dataset",
            status_loader=lambda _: {
                "status": "COMPLETE",
                "current_version_number": 2,
            },
            attempts=1,
            interval_seconds=0,
        )


def test_remote_verifier_detects_missing_nested_file(tmp_path: Path) -> None:
    root = _custody(tmp_path)
    expected = inventory(root)

    def downloader(_: str, output: Path) -> Path:
        target = output / "download"
        target.mkdir()
        (target / "archive.zip").write_bytes(b"archive")
        (target / "executed_notebook.ipynb").write_text("{}\n", encoding="utf-8")
        return target

    with pytest.raises(KaggleStorageError, match="differs"):
        verify_remote_version(
            "owner/dataset",
            version=1,
            expected_inventory=expected,
            downloader=downloader,
        )


def test_ambiguous_upload_adopts_visible_v1_without_second_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _custody(tmp_path)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "token-value")
    monkeypatch.setenv("HISPA_KAGGLE_OWNER", "owner")
    upload_calls = 0
    status_calls = 0

    def uploader(_: str, __: Path) -> None:
        nonlocal upload_calls
        upload_calls += 1
        raise TimeoutError("lost acknowledgement")

    def status(_: str):
        nonlocal status_calls
        status_calls += 1
        if status_calls <= 3:
            return None
        return {"status": "COMPLETE", "current_version_number": 1}

    def downloader(_: str, output: Path) -> Path:
        import shutil

        target = output / "download"
        shutil.copytree(root, target)
        return target

    receipt = create_once_and_verify(
        root,
        stage="g2",
        run_id="20260923T010203Z",
        uploader=uploader,
        status_loader=status,
        downloader=downloader,
        recovery_polls=2,
        poll_seconds=0,
    )
    assert upload_calls == 1
    assert receipt["dataset_version"] == 1
    assert receipt["adopted_existing_version_one"] is True
    assert (
        validate_dataset_receipt(receipt)["decision"]
        == "KAGGLE_DATASET_VERIFIED"
    )


def test_ambiguous_upload_never_blindly_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _custody(tmp_path)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "token-value")
    monkeypatch.setenv("HISPA_KAGGLE_OWNER", "owner")
    upload_calls = 0

    def uploader(_: str, __: Path) -> None:
        nonlocal upload_calls
        upload_calls += 1
        raise TimeoutError("lost acknowledgement")

    with pytest.raises(
        KaggleStorageError, match="automatic re-upload is prohibited"
    ):
        create_once_and_verify(
            root,
            stage="g2",
            run_id="20260923T010203Z",
            uploader=uploader,
            status_loader=lambda _: None,
            recovery_polls=2,
            poll_seconds=0,
        )
    assert upload_calls == 1


def test_existing_version_one_must_match_remote_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _custody(tmp_path)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "token-value")
    monkeypatch.setenv("HISPA_KAGGLE_OWNER", "owner")

    def downloader(_: str, output: Path) -> Path:
        target = output / "download"
        target.mkdir()
        (target / "wrong.bin").write_bytes(b"wrong")
        return target

    with pytest.raises(KaggleStorageError, match="differs"):
        create_once_and_verify(
            root,
            stage="g2",
            run_id="20260923T010203Z",
            uploader=lambda *_: pytest.fail("existing v1 must not upload"),
            status_loader=lambda _: {
                "status": "COMPLETE",
                "current_version_number": 1,
            },
            downloader=downloader,
            recovery_polls=1,
            poll_seconds=0,
        )


def test_receipt_rejects_inventory_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _custody(tmp_path)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "token-value")
    monkeypatch.setenv("HISPA_KAGGLE_OWNER", "owner")

    def downloader(_: str, output: Path) -> Path:
        import shutil

        target = output / "download"
        shutil.copytree(root, target)
        return target

    receipt = create_once_and_verify(
        root,
        stage="g2",
        run_id="20260923T010203Z",
        uploader=lambda *_: None,
        status_loader=lambda _: {
            "status": "COMPLETE",
            "current_version_number": 1,
        },
        downloader=downloader,
        recovery_polls=1,
        poll_seconds=0,
    )
    receipt = json.loads(json.dumps(receipt))
    receipt["dataset_inventory"]["archive.zip"]["sha256"] = "0" * 64
    with pytest.raises(KaggleStorageError, match="contract"):
        validate_dataset_receipt(receipt)


def _write_c1_receipt(root: Path, *, extra: bool = False) -> None:
    from hispa.artifacts.records import canonical_json_hash
    from hispa.training.v5_data import (
        BOOTSTRAP_MANIFEST_SHA256,
        DERIVED_DATASET_SHA256,
    )

    inventory = {
        "collector_training_derived.hdf5": {
            "size_bytes": 100,
            "sha256": DERIVED_DATASET_SHA256,
        },
        "bootstrap_training_manifest.json": {
            "size_bytes": 10,
            "sha256": BOOTSTRAP_MANIFEST_SHA256,
        },
    }
    if extra:
        inventory["unexpected.bin"] = {
            "size_bytes": 1,
            "sha256": "0" * 64,
        }
    digest = canonical_json_hash(inventory)
    value = {
        "schema_version": "hispa-v5-kaggle-dataset-receipt/v1",
        "decision": "KAGGLE_DATASET_VERIFIED",
        "scientific_evidence": False,
        "stage": "c1_input",
        "run_id": "20260923T010203Z",
        "verified_utc": "2026-09-23T01:02:03+00:00",
        "dataset_handle": "owner/hispa-v5-c1-input-20260923t010203z",
        "dataset_version": 1,
        "creation_visibility_requested": "private",
        "adopted_existing_version_one": False,
        "dataset_inventory": inventory,
        "dataset_inventory_hash": digest,
        "remote_verification": {
            "decision": "KAGGLE_REMOTE_VERIFIED",
            "dataset_handle": "owner/hispa-v5-c1-input-20260923t010203z",
            "dataset_version": 1,
            "dataset_inventory_hash": digest,
        },
    }
    path = root / "governance/v5/c1_input_dataset_receipt.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_c1_input_receipt_requires_exact_locked_two_file_substrate(
    tmp_path: Path,
) -> None:
    _write_c1_receipt(tmp_path)
    receipt = validate_c1_input_dataset_receipt(tmp_path)
    assert receipt["stage"] == "c1_input"
    assert receipt["dataset_version"] == 1


def test_c1_input_receipt_rejects_extra_file(tmp_path: Path) -> None:
    _write_c1_receipt(tmp_path, extra=True)
    with pytest.raises(RuntimeError, match="outside the two-file locked substrate"):
        validate_c1_input_dataset_receipt(tmp_path)


def test_transient_not_found_before_create_is_rechecked_and_never_uploads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _custody(tmp_path)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "token-value")
    monkeypatch.setenv("HISPA_KAGGLE_OWNER", "owner")
    statuses = iter(
        [
            None,
            {"status": "COMPLETE", "current_version_number": 1},
            {"status": "COMPLETE", "current_version_number": 1},
        ]
    )
    uploads = 0

    def status(_: str):
        return next(statuses)

    def uploader(_: str, __: Path) -> None:
        nonlocal uploads
        uploads += 1

    def downloader(_: str, output: Path) -> Path:
        import shutil

        target = output / "download"
        shutil.copytree(root, target)
        return target

    result = create_once_and_verify(
        root,
        stage="g2",
        run_id="20260923T010203Z",
        uploader=uploader,
        status_loader=status,
        downloader=downloader,
        absence_probes=3,
        recovery_polls=1,
        poll_seconds=0,
    )
    assert uploads == 0
    assert result["adopted_existing_version_one"] is True


def test_confirmed_absence_issues_exactly_one_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _custody(tmp_path)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "token-value")
    monkeypatch.setenv("HISPA_KAGGLE_OWNER", "owner")
    status_calls = 0
    uploads = 0

    def status(_: str):
        nonlocal status_calls
        status_calls += 1
        if status_calls <= 3:
            return None
        return {"status": "COMPLETE", "current_version_number": 1}

    def uploader(_: str, __: Path) -> None:
        nonlocal uploads
        uploads += 1

    def downloader(_: str, output: Path) -> Path:
        import shutil

        target = output / "download"
        shutil.copytree(root, target)
        return target

    create_once_and_verify(
        root,
        stage="g2",
        run_id="20260923T010203Z",
        uploader=uploader,
        status_loader=status,
        downloader=downloader,
        absence_probes=3,
        recovery_polls=1,
        poll_seconds=0,
    )
    assert uploads == 1


def test_c0_a_storage_recovery_does_not_recapture_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from hispa.cli import v5_kaggle
    import hispa.governance.v5_protocol as protocol
    from hispa.artifacts.records import canonical_json_hash

    candidate = tmp_path / "candidate.json"
    candidate.write_text('{"preserved":true}\n', encoding="utf-8")
    receipt_path = tmp_path / "receipt.json"
    calls: dict[str, object] = {}

    def validate(root: Path, path: Path):
        calls["validated"] = (root, path)
        return {"decision": "RUNTIME_EXECUTION_CANDIDATE"}

    def create(root: Path, *, stage: str, run_id: str):
        values = inventory(root)
        calls["created"] = (stage, run_id, values)
        digest = canonical_json_hash(values)
        return {
            "schema_version": "hispa-v5-kaggle-dataset-receipt/v1",
            "decision": "KAGGLE_DATASET_VERIFIED",
            "scientific_evidence": False,
            "stage": stage,
            "run_id": run_id,
            "verified_utc": "2026-09-23T00:00:00+00:00",
            "dataset_handle": "owner/hispa-v5-c0-a-fixture",
            "dataset_version": 1,
            "creation_visibility_requested": "private",
            "adopted_existing_version_one": False,
            "dataset_inventory": values,
            "dataset_inventory_hash": digest,
            "remote_verification": {
                "decision": "KAGGLE_REMOTE_VERIFIED",
                "dataset_handle": "owner/hispa-v5-c0-a-fixture",
                "dataset_version": 1,
                "dataset_inventory_hash": digest,
            },
        }

    monkeypatch.setattr(protocol, "validate_execution_attestation_candidate", validate)
    monkeypatch.setattr(v5_kaggle, "create_once_and_verify", create)

    rc = v5_kaggle.main(
        [
            "finalize-c0-a",
            "--root",
            str(tmp_path),
            "--candidate",
            str(candidate),
            "--run-id",
            "20260923T010203Z",
            "--receipt",
            str(receipt_path),
        ]
    )
    assert rc == 0
    assert calls["validated"] == (tmp_path.resolve(), candidate.resolve())
    stage, run_id, values = calls["created"]
    assert stage == "c0_a"
    assert run_id == "20260923T010203Z"
    assert set(values) == {"hispa-v5-execution-runtime-candidate-a.json"}
    assert "C0_A_STORAGE_VERIFIED" in capsys.readouterr().out
    assert receipt_path.is_file()


def test_c0_review_storage_recovery_recomputes_preserved_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from hispa.cli import v5_kaggle
    import hispa.governance.v5_protocol as protocol
    from hispa.artifacts.records import canonical_json_hash, sha256_file
    import zipfile

    review = tmp_path / "review"
    review.mkdir()
    first = review / "hispa-v5-execution-runtime-candidate-a.json"
    second = review / "hispa-v5-execution-runtime-candidate-b.json"
    comparison = review / "comparison.json"
    first.write_text('{"a":1}\n', encoding="utf-8")
    second.write_text('{"b":2}\n', encoding="utf-8")
    expected_comparison = {
        "decision": "RUNTIME_EXECUTION_BASELINE_MATCH",
        "scientific_evidence": False,
    }
    comparison.write_text(json.dumps(expected_comparison), encoding="utf-8")
    bundle = tmp_path / "hispa-v5-c0-review-bundle.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        for item in (first, second, comparison):
            archive.write(item, item.name)
    sidecar = tmp_path / "hispa-v5-c0-review-bundle.zip.sha256"
    sidecar.write_text(
        f"{sha256_file(bundle)}  {bundle.name}\n", encoding="utf-8"
    )
    receipt_path = tmp_path / "review-receipt.json"
    calls: dict[str, object] = {}

    def compare(root: Path, a: Path, b: Path):
        calls["compared"] = (root, a.name, b.name)
        return expected_comparison

    def create(root: Path, *, stage: str, run_id: str):
        values = inventory(root)
        calls["created"] = (stage, run_id, values)
        digest = canonical_json_hash(values)
        return {
            "schema_version": "hispa-v5-kaggle-dataset-receipt/v1",
            "decision": "KAGGLE_DATASET_VERIFIED",
            "scientific_evidence": False,
            "stage": stage,
            "run_id": run_id,
            "verified_utc": "2026-09-23T00:00:00+00:00",
            "dataset_handle": "owner/hispa-v5-c0-review-fixture",
            "dataset_version": 1,
            "creation_visibility_requested": "private",
            "adopted_existing_version_one": False,
            "dataset_inventory": values,
            "dataset_inventory_hash": digest,
            "remote_verification": {
                "decision": "KAGGLE_REMOTE_VERIFIED",
                "dataset_handle": "owner/hispa-v5-c0-review-fixture",
                "dataset_version": 1,
                "dataset_inventory_hash": digest,
            },
        }

    monkeypatch.setattr(protocol, "compare_execution_attestation_candidates", compare)
    monkeypatch.setattr(v5_kaggle, "create_once_and_verify", create)

    rc = v5_kaggle.main(
        [
            "finalize-c0-review",
            "--root",
            str(tmp_path),
            "--bundle",
            str(bundle),
            "--sidecar",
            str(sidecar),
            "--run-id",
            "20260923T010203Z",
            "--receipt",
            str(receipt_path),
        ]
    )
    assert rc == 0
    assert calls["compared"][0] == tmp_path.resolve()
    stage, run_id, values = calls["created"]
    assert stage == "c0_review"
    assert run_id == "20260923T010203Z"
    assert set(values) == {
        "review/hispa-v5-execution-runtime-candidate-a.json",
        "review/hispa-v5-execution-runtime-candidate-b.json",
        "review/comparison.json",
        bundle.name,
        sidecar.name,
    }
    assert "C0_REVIEW_STORAGE_VERIFIED" in capsys.readouterr().out
    assert receipt_path.is_file()


@pytest.mark.parametrize("marker_content,marker_handle,accepted", [
    (b"", "owner/dataset", True),
    (b"unexpected", "owner/dataset", False),
    (b"", "owner/other-dataset", False),
])
def test_exact_empty_kagglehub_client_marker_only(tmp_path, monkeypatch, marker_content, marker_handle, accepted):
    import sys
    from types import SimpleNamespace
    kagglehub = SimpleNamespace(dataset_download=None)
    monkeypatch.setitem(sys.modules, "kagglehub", kagglehub)
    from hispa.kaggle import storage
    monkeypatch.setenv("KAGGLE_API_TOKEN", "test-token")
    monkeypatch.setenv("HISPA_KAGGLE_OWNER", "owner")
    expected = {"evidence.bin": {"size_bytes": 8, "sha256": storage.hashlib.sha256(b"evidence").hexdigest()}}
    def downloaded(_handle, **kwargs):
        target = Path(kwargs["output_dir"])
        (target / "evidence.bin").write_bytes(b"evidence")
        marker = target / ".complete/datasets" / marker_handle / "1/bundle.complete"
        marker.parent.mkdir(parents=True)
        marker.write_bytes(marker_content)
        return str(target)
    monkeypatch.setattr(kagglehub, "dataset_download", downloaded)
    if accepted:
        assert storage.verify_remote_version("owner/dataset", version=1, expected_inventory=expected)["decision"] == "KAGGLE_REMOTE_VERIFIED"
    else:
        with pytest.raises(storage.KaggleStorageError, match="differs"):
            storage.verify_remote_version("owner/dataset", version=1, expected_inventory=expected)
