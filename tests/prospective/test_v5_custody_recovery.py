"""Non-scientific recovery fixtures exercise the actual custody CLI."""

import json
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import pytest

from hispa.artifacts.records import sha256_file
from hispa.artifacts.v5_custody import package_private_payload, audit_custody_receipt, restore_saved_custody
from hispa.cli.v5_custody import main


def test_complete_then_record_without_reexecuting_science(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "repo"
    relative = "evidence/v5/collector_training/runs/20260905T010203Z/training_decision.json"
    decision = root / relative
    decision.parent.mkdir(parents=True)
    decision.write_text(json.dumps({"decision": "FAIL", "synthetic_fixture": True,
                                    "scientific_evidence": False}), encoding="utf-8")
    for args in (("init",), ("config", "user.email", "fixture@example.invalid"),
                 ("config", "user.name", "Fixture"), ("add", "."), ("commit", "-m", "fixture")):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", commit], cwd=root, check=True)
    custody = tmp_path / "saved-output"
    payload = custody / "payload"
    payload.mkdir(parents=True)
    (payload / "fixture.json").write_text('{"synthetic_fixture":true,"scientific_evidence":false}')
    packaged = package_private_payload(payload, custody, archive_filename="private.zip")
    original_hash = packaged["archive_sha256"]
    export = tmp_path / "final.ipynb"
    complete = ["complete", "--root", str(root), "--custody-root", str(custody),
                "--stage", "collector_training", "--run-id", "20260905T010203Z",
                "--public-evidence-commit", commit, "--public-decision", str(decision),
                "--archive-filename", "private.zip", "--executed-notebook", str(export)]
    assert main(complete + ["--executed-notebook-sha256", "0" * 64]) == 1
    export.write_text('{"cells":[],"nbformat":4,"nbformat_minor":5,"metadata":{}}')
    assert main(complete + ["--executed-notebook-sha256", sha256_file(export)]) == 0
    assert main(complete + ["--executed-notebook-sha256", sha256_file(export)]) == 0
    assert sha256_file(custody / "private.zip") == original_hash
    from hispa.kaggle.storage import create_once_and_verify, verify_remote_version
    import shutil
    def downloader(handle, output):
        target = output / "download"
        shutil.copytree(custody, target)
        return target
    monkeypatch.setenv("KAGGLE_API_TOKEN", "fixture-token")
    monkeypatch.setenv("HISPA_KAGGLE_OWNER", "fixture")
    dataset_receipt = create_once_and_verify(
        custody, stage="collector_training", run_id="20260905T010203Z",
        uploader=lambda *_: None,
        status_loader=lambda _: {"status": "COMPLETE", "current_version_number": 1},
        downloader=downloader, poll_seconds=0,
    )
    dataset_receipt_path = tmp_path / "dataset_receipt.json"
    dataset_receipt_path.write_text(json.dumps(dataset_receipt), encoding="utf-8")
    monkeypatch.setattr("hispa.cli.v5_custody.verify_remote_version",
                        lambda *args, **kwargs: verify_remote_version(*args, **kwargs, downloader=downloader))
    receipt = tmp_path / "receipt.json"
    record = ["record", "--root", str(root), "--private-dataset-root", str(custody),
              "--private-payload-root", str(payload), "--archive", str(custody / "private.zip"),
              "--archive-sidecar", str(custody / "private.zip.sha256"),
              "--executed-notebook", str(custody / "executed_notebook.ipynb"),
              "--private-handoff", str(custody / "private_handoff.json"), "--output", str(receipt),
              "--stage", "collector_training", "--run-id", "20260905T010203Z",
              "--public-evidence-commit", commit, "--public-decision", str(decision),
              "--kaggle-dataset-receipt", str(dataset_receipt_path)]
    assert main(record + ["--executed-notebook-sha256", "0" * 64]) == 1
    assert not receipt.exists()
    assert main(record + ["--executed-notebook-sha256", sha256_file(export)]) == 0
    assert audit_custody_receipt(receipt, custody, root)["decision"] == "CUSTODY_AUDITED"


def test_archive_recovery_streams_and_rejects_changed_payload(tmp_path: Path, monkeypatch) -> None:
    payload = tmp_path / "payload"
    payload.mkdir()
    item = payload / "fixture.bin"
    item.write_bytes(b"synthetic_fixture scientific_evidence=false" * 100000)
    def forbidden(*args, **kwargs):
        raise AssertionError("whole archive member read is prohibited")
    monkeypatch.setattr(zipfile.ZipFile, "read", forbidden)
    first = package_private_payload(payload, tmp_path, archive_filename="private.zip")
    assert package_private_payload(payload, tmp_path, archive_filename="private.zip") == first
    item.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="changed since packaging"):
        package_private_payload(payload, tmp_path, archive_filename="private.zip")


def test_interrupted_archive_is_retained_and_not_published(tmp_path: Path, monkeypatch) -> None:
    payload = tmp_path / "payload"
    payload.mkdir()
    (payload / "fixture.json").write_text('{"synthetic_fixture":true,"scientific_evidence":false}')
    original = zipfile.ZipFile.write
    def interrupted(*args, **kwargs):
        raise OSError("injected disk interruption")
    monkeypatch.setattr(zipfile.ZipFile, "write", interrupted)
    with pytest.raises(OSError, match="interruption"):
        package_private_payload(payload, tmp_path, archive_filename="private.zip")
    assert not (tmp_path / "private.zip").exists()
    interrupted_files = list(tmp_path.glob(".interrupted-archive-*.zip"))
    assert len(interrupted_files) == 1
    monkeypatch.setattr(zipfile.ZipFile, "write", original)
    package_private_payload(payload, tmp_path, archive_filename="private.zip")
    assert interrupted_files[0].exists()


def test_saved_dataset_copy_is_verified_and_never_overwritten(tmp_path):
    source = tmp_path / 'saved'
    payload = source / 'payload'
    payload.mkdir(parents=True)
    (payload / 'fixture.json').write_text('{"synthetic_fixture":true,"scientific_evidence":false}')
    packaged = package_private_payload(payload, source, archive_filename='private.zip')
    destination = tmp_path / 'recovery'
    restore_saved_custody(source, destination, archive_filename='private.zip')
    assert sha256_file(destination / 'private.zip') == packaged['archive_sha256']
    assert sha256_file(source / 'private.zip') == packaged['archive_sha256']
    with pytest.raises(RuntimeError, match='overwrite'):
        restore_saved_custody(source, destination, archive_filename='private.zip')
    (payload / 'fixture.json').write_text('changed')
    with pytest.raises(RuntimeError, match='immutable inventory'):
        restore_saved_custody(source, tmp_path / 'another', archive_filename='private.zip')


@pytest.mark.parametrize('scientific_decision', ['PASS', 'FAIL', 'INVALID'])
def test_generated_final_cell_preserves_decision_and_exact_path(tmp_path, monkeypatch, capsys, scientific_decision):
    root = Path(__file__).resolve().parents[2]
    notebook = json.loads((root / 'notebooks/prospective/KAGGLE_V5_COLLECTOR_TRAINING.ipynb').read_text())
    code = ''.join(notebook['cells'][-1]['source'])
    display = types.ModuleType('IPython.display')
    display.display = lambda *args: None
    display.HTML = lambda value: value
    display.FileLink = lambda value: value
    monkeypatch.setitem(sys.modules, 'IPython.display', display)
    run = tmp_path / 'evidence/v5/collector_training/runs/20260905T010203Z'
    run.mkdir(parents=True)
    custody = tmp_path / 'custody'
    payload = custody / 'payload'
    payload.mkdir(parents=True)
    (payload / 'fixture.json').write_text('{"synthetic_fixture":true,"scientific_evidence":false}')
    preservation = package_private_payload(payload, custody, archive_filename='private.zip')
    namespace = dict(ROOT=tmp_path, RUN_DIRECTORY=run, CUSTODY_ROOT=custody,
                     PRIVATE_OUTPUT=payload, REPOSITORY_URL='https://example.invalid/repo.git',
                     EVIDENCE_COMMIT='a' * 40, RELEASE_CERTIFICATION_READY=True,
                     EXECUTION_ATTESTATION_READY=True, DELIVERY={'delivery_status': 'VERIFIED', 'public_evidence_commit': 'a' * 40},
                     PRESERVATION=preservation, SOURCE_COMMIT='b' * 40,
                     RESULT={'decision': scientific_decision, 'run_id': run.name}, json=json)
    exec(compile(code, '<generated-final-cell>', 'exec'), namespace)
    terminal = next(line for line in capsys.readouterr().out.splitlines() if line.startswith('HISPA_C1_RESULT_JSON='))
    value = json.loads(terminal.split('=', 1)[1])
    assert value['scientific_decision'] == scientific_decision
    assert value['decision'] == (scientific_decision + '_PENDING_CUSTODY' if scientific_decision != 'INVALID' else 'INVALID')
    assert value['public_decision_path'].endswith('/training_decision.json')
    assert value['custody_status'] == 'AWAITING_FINAL_EXPORT_AND_DATASET'
    assert not (custody / 'executed_notebook.ipynb').exists()
    assert (custody / 'private_handoff.json').exists() is False
