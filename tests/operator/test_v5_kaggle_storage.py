from __future__ import annotations

import json
from pathlib import Path

import pytest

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
        if status_calls == 1:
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
