from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from hispa.governance.v5_delivery import REPOSITORY_URL
from hispa.training.v5_data import BOOTSTRAP_MANIFEST_SHA256, DERIVED_DATASET_SHA256


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = {
    "KAGGLE_V5_COLLECTOR_TRAINING.ipynb": ("train", "collector_training"),
    "KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb": ("qualify", "collector_qualification"),
    "KAGGLE_V5_DATASET_COLLECTION.ipynb": ("collect", "collection"),
}


def test_custody_completion_notebook_requires_explicit_metadata_and_runs_no_science():
    notebook = json.loads((ROOT / 'notebooks/prospective/KAGGLE_V5_CUSTODY_COMPLETION.ipynb').read_text())
    cells = [item for item in notebook['cells'] if item['cell_type'] == 'code']
    for item in cells:
        assert item['outputs'] == [] and item['execution_count'] is None
        compile(''.join(item['source']), '<custody-completion>', 'exec')
    source = '\n'.join(''.join(item['source']) for item in cells)
    assert "CUSTODY_COMPLETION_READY=False" in source
    assert "'complete'" in source and "--executed-notebook-sha256" in source
    assert "get_secret('HISPA_KAGGLE_OWNER')" in source
    assert "KAGGLE_API_TOKEN" in source
    assert "hispa.cli.v5_kaggle" in source and "'create'" in source
    assert "--kaggle-dataset-receipt" in source
    assert "CUSTODY_FINALIZATION_PASS" in source
    for stage in ("collector_training", "collector_qualification", "collection", "phase1", "parity", "reference", "g1", "g2", "g3", "g4"):
        assert repr(stage) in source
    assert 'hispa.cli.v5_collector' not in source and 'torch' not in source
    assert 'push_v5' not in source


@pytest.mark.parametrize(("name", "contract"), NOTEBOOKS.items())
def test_v5_notebook_is_output_free_self_contained_and_pushes_only_its_stage(
    name: str,
    contract: tuple[str, str],
) -> None:
    command, stage = contract
    path = ROOT / "notebooks/prospective" / name
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code and all(
        cell["execution_count"] is None and cell["outputs"] == [] for cell in code
    )
    for cell in code:
        compile("".join(cell["source"]), f"{name}:cell", "exec")
    source = "\n".join("".join(cell["source"]) for cell in code)
    assert REPOSITORY_URL in source and "GITHUB_TOKEN" in source
    assert "merge','--ff-only'" in source and "git pull" not in source.lower()
    assert "rebase" not in source.lower()
    assert "push','--force" not in source.lower() and "push', '--force" not in source.lower()
    assert DERIVED_DATASET_SHA256 in source and BOOTSTRAP_MANIFEST_SHA256 in source
    bootstrap = (ROOT / "scripts/v5_kaggle_bootstrap.py").read_text(encoding="utf-8")
    assert "mujoco==3.2.3" in bootstrap
    assert "51cc01785bab80ffeed20da15e67d7dd4140e76a" in bootstrap
    assert "7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9" in bootstrap
    assert f"stage='{stage}'" in source and f"'{command}'" in source
    assert "deliver_evidence" in source and "parse_cli_result" in source
    assert "FileLink" in source and "test_access_authorized" in source
    assert "attest_execution_runtime" in source
    assert "reconcile_runtime_package_hashes" not in source
    assert "v5_kaggle_bootstrap.py" in source
    assert "[kaggle,dev]" not in source
    if name == "KAGGLE_V5_COLLECTOR_TRAINING.ipynb":
        assert "scientific_child_environment" in source
        assert "env=scientific_child_environment()" in source
        assert "validate_c1_input_dataset_receipt" in source
        assert source.index("validate_c1_input_dataset_receipt") < source.index("Path('/kaggle/input')")


def test_c0_runtime_baseline_notebook_is_output_free_and_cannot_open_data() -> None:
    path = ROOT / "notebooks/prospective/KAGGLE_V5_RUNTIME_BASELINE.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code and all(
        cell["execution_count"] is None and cell["outputs"] == [] for cell in code
    )
    source = "\n".join("".join(cell["source"]) for cell in code)
    for item in code:
        compile("".join(item["source"]), "KAGGLE_V5_RUNTIME_BASELINE.ipynb:cell", "exec")
    assert "capture-candidate" in source and "compare" in source
    assert "collector_training_derived.hdf5" not in source
    assert "bootstrap_training_manifest.json" not in source
    assert "KAGGLE_V5_COLLECTOR_TRAINING" not in source
    assert "RUNTIME_RECONCILIATION" not in source
    assert "--runtime-reconciliation" not in source
    assert "hispa-v5-execution-runtime-candidate-a.json" in source
    assert "hispa-v5-execution-runtime-candidate-b.json" in source
    assert "hispa-v5-c0-review-bundle.zip" in source
    assert "testzip" in source
    assert "hispa.cli.v5_kaggle" in source and "'c0_a'" in source and "'c0_review'" in source
    assert "KAGGLE_API_TOKEN" in source and "HISPA_KAGGLE_OWNER" in source
    assert "storage_stage" in source and "storage_run_id" in source
    assert "'c0_a'" in source and "'c0_review'" in source
    assert source.index("'capture-candidate'") < source.index("'kaggle==2.2.4'")
    assert "C0_CAPTURE_READY" in source and "C0_COMPARISON_READY" in source
    assert "C0 candidate capture was INVALID" in source
    assert "RELEASE_CERTIFICATION_READY=False" in source
    assert "STOP: C0 did not install the runtime or capture a candidate." in source
    assert "release_certification_attestation" in source
    assert "validate_release_certification_attestation" in source
    assert source.index("release_certification_attestation") < source.index("v5_kaggle_bootstrap.py")
    assert "C:\\Users" not in source and "D:\\research" not in source


def test_training_notebook_runs_two_attempt_workflow_without_old_v4_notebooks() -> None:
    source = (
        ROOT / "notebooks/prospective/KAGGLE_V5_COLLECTOR_TRAINING.ipynb"
    ).read_text(encoding="utf-8")
    assert "hispa-v5-prospective-collector-training" in source
    assert (
        "route_b_repilot" not in source
        and "01a_train_bootstrap_collector" not in source
    )
    assert "PASS_PENDING_CUSTODY" in source and "FAIL_PENDING_CUSTODY" in source
    assert "package_private_payload" in source and "SAVE VERSION" in source
    assert "v5_custody complete" in source and "CUSTODY_ROOT" in source
    assert "INVALID_PREREQUISITE" in source
    assert "data_accessed':False" in source
    assert source.index("execution_runtime_attestation.json") < source.index("v5_kaggle_bootstrap.py")


def test_qualification_and_collection_require_receipt_bound_private_inputs() -> (
    None
):
    for name in (
        "KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb",
        "KAGGLE_V5_DATASET_COLLECTION.ipynb",
    ):
        source = (ROOT / "notebooks/prospective" / name).read_text(encoding="utf-8")
        assert "validate_successor_private_input" in source
        assert "selected_collector.pth" in source and "CHECKPOINT_HASH" in source
        assert "hispa-v5-private-handoff/v2" in source
        assert "PASS_PENDING_CUSTODY" in source and "FAIL_PENDING_CUSTODY" in source and "CUSTODY_INCOMPLETE" in source
        assert "package_private_payload" in source and "SAVE VERSION" in source
        assert "v5_custody complete" in source and "CUSTODY_ROOT" in source
    qualification = (ROOT / "notebooks/prospective/KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb").read_text(encoding="utf-8")
    assert qualification.count("'--training-private-dataset'") == 1
    collection = (ROOT / "notebooks/prospective/KAGGLE_V5_DATASET_COLLECTION.ipynb").read_text(encoding="utf-8")
    assert collection.count("'--training-private-dataset'") == 1
    assert collection.count("'--qualification-private-dataset'") == 1


def test_d1_notebook_is_output_free_receipt_bound_and_test_value_safe() -> None:
    path = ROOT / "notebooks/prospective/KAGGLE_V5_D1_PHASE1.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code and all(cell["execution_count"] is None and cell["outputs"] == [] for cell in code)
    for cell in code:
        compile("".join(cell["source"]), "KAGGLE_V5_D1_PHASE1.ipynb:cell", "exec")
    source = "\n".join("".join(cell["source"]) for cell in code)
    assert "validate_successor_private_input" in source
    assert "stage='collection'" in source
    assert "'derive-phase1'" in source
    assert "stage='phase1'" in source
    assert "package_private_payload" in source
    assert "test_access_authorized" in source
    assert "v5_kaggle_bootstrap.py" in source
    assert "Do not run G0A" in source


def test_g0a_notebook_is_output_free_and_receipt_bound() -> None:
    path = ROOT / "notebooks/prospective/KAGGLE_V5_G0A_PARITY.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code and all(cell["execution_count"] is None and cell["outputs"] == [] for cell in code)
    for cell in code:
        compile("".join(cell["source"]), "KAGGLE_V5_G0A_PARITY.ipynb:cell", "exec")
    source = "\n".join("".join(cell["source"]) for cell in code)
    assert "validate_successor_private_input" in source
    assert "'run-parity'" in source
    assert "stage='parity'" in source
    assert "test_access_authorized" in source
    assert "Do not run G0B yet" in source


def test_g0b_notebook_is_output_free_bounded_and_deterministic() -> None:
    path = ROOT / "notebooks/prospective/KAGGLE_V5_G0B_REFERENCE.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code and all(cell["execution_count"] is None and cell["outputs"] == [] for cell in code)
    for cell in code:
        compile("".join(cell["source"]), "KAGGLE_V5_G0B_REFERENCE.ipynb:cell", "exec")
    source = "\n".join("".join(cell["source"]) for cell in code)
    assert "validate_successor_private_input" in source
    assert "'run-reference'" in source
    assert "scientific_child_environment" in source
    assert "normalization_manifest.json" in source
    assert "'--normalization-statistics'" in source
    assert "stage='phase1'" in source
    assert "stage='reference'" in source
    assert "test_access_authorized" in source
    assert "separate G0/G1 authorization" in source


def test_g1_notebook_is_output_free_and_pins_official_mamba() -> None:
    path = ROOT / "notebooks/prospective/KAGGLE_V5_G1_MAMBA_FIDELITY.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code and all(cell["execution_count"] is None and cell["outputs"] == [] for cell in code)
    for cell in code:
        compile("".join(cell["source"]), "KAGGLE_V5_G1_MAMBA_FIDELITY.ipynb:cell", "exec")
    source = "\n".join("".join(cell["source"]) for cell in code)
    assert "a07faffa36a7b89e754b5de972418475bcdd77b6" in source
    assert "v5_mamba_source_install.py" in source
    assert "MAMBA_BUILD_IMPORT_PASS" in source
    assert "mamba_dependency_versions" in source
    assert "mamba_nvcc_version" in source
    assert "release_certification_attestation.json" in source
    assert "'run-g1'" in source
    assert "stage='g1'" in source
    assert "test_access_authorized" in source
    assert "separate mamba-training authorization" in source


def test_g2_notebook_is_output_free_custody_bound_and_seed_safe() -> None:
    path = ROOT / "notebooks/prospective/KAGGLE_V5_G2_MAMBA_COMPETENCE.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code and all(cell["execution_count"] is None and cell["outputs"] == [] for cell in code)
    for cell in code:
        compile("".join(cell["source"]), "KAGGLE_V5_G2_MAMBA_COMPETENCE.ipynb:cell", "exec")
    source = "\n".join("".join(cell["source"]) for cell in code)
    assert source.count("validate_successor_private_input") >= 3
    assert "'run-g2'" in source
    assert "scientific_child_environment" in source
    assert "stage='g2'" in source
    assert "test_access_authorized" in source
    assert "Do not authorize or run G3" in source


def test_g3_notebook_is_output_free_custody_bound_and_fail_terminal() -> None:
    path = ROOT / "notebooks/prospective/KAGGLE_V5_G3_HISTORY.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code and all(cell["execution_count"] is None and cell["outputs"] == [] for cell in code)
    for cell in code:
        compile("".join(cell["source"]), "KAGGLE_V5_G3_HISTORY.ipynb:cell", "exec")
    source = "\n".join("".join(cell["source"]) for cell in code)
    assert source.count("validate_successor_private_input") >= 3
    assert "'run-g3'" in source
    assert "scientific_child_environment" in source
    assert "stage='g3'" in source
    assert "If G3 is FAIL, the present pilot stops" in source
    assert "test_access_authorized" in source


def test_g4_notebook_is_output_free_custody_bound_and_test_locked() -> None:
    path = ROOT / "notebooks/prospective/KAGGLE_V5_G4_ATTACK.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code and all(cell["execution_count"] is None and cell["outputs"] == [] for cell in code)
    for cell in code:
        compile("".join(cell["source"]), "KAGGLE_V5_G4_ATTACK.ipynb:cell", "exec")
    source = "\n".join("".join(cell["source"]) for cell in code)
    assert source.count("validate_successor_private_input") >= 4
    assert "'run-g4'" in source
    assert "scientific_child_environment" in source
    assert "stage='g4'" in source
    assert "attack_validation_authorized" in source
    assert "test_access_authorized" in source
    assert "seed_43" not in source
    assert "confirmatory planning only" in source


RUNTIME_SYMBOLS = {"FileLink", "display", "HTML", "UserSecretsClient",
                   "parse_cli_result", "package_private_payload", "deliver_evidence"}


def _missing_notebook_runtime_symbols(source):
    tree = ast.parse(source)
    bindings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            bindings.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bindings.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bindings.add(node.id)
    used = {node.id for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    return (used & RUNTIME_SYMBOLS) - bindings


@pytest.mark.parametrize("path", sorted((ROOT / "notebooks/prospective").glob("KAGGLE_V5_*.ipynb")), ids=lambda path: path.name)
def test_v5_notebook_runtime_symbols_are_explicitly_bound(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell["source"]) for cell in notebook["cells"]
                       if cell["cell_type"] == "code")
    assert not _missing_notebook_runtime_symbols(source)


@pytest.mark.parametrize("symbol", sorted(RUNTIME_SYMBOLS))
def test_notebook_runtime_symbol_check_detects_removed_import(symbol):
    assert _missing_notebook_runtime_symbols(f"{symbol}('fixture')") == {symbol}
    assert not _missing_notebook_runtime_symbols(f"from fixture import {symbol}\n{symbol}('fixture')")


def test_kaggle_package_initializer_is_valid_python():
    compile((ROOT / "src/hispa/kaggle/__init__.py").read_text(encoding="utf-8"), "kaggle/__init__.py", "exec")



def test_notebook_regeneration_preserves_exact_lf_bytes(tmp_path):
    import shutil
    import subprocess
    import sys
    helper = tmp_path / "src/hispa/governance/github_auth.py"
    helper.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "src/hispa/governance/github_auth.py", helper)
    image_helper = tmp_path / "src/hispa/runtime/v5_image.py"
    image_helper.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "src/hispa/runtime/v5_image.py", image_helper)
    shutil.copyfile(ROOT / "src/hispa/runtime/v5_stage_clone.py", image_helper.parent / "v5_stage_clone.py")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    target = tmp_path / "notebooks/prospective"
    shutil.copytree(ROOT / "notebooks/prospective", target)
    before = {path.name: path.read_bytes() for path in target.glob("KAGGLE_V5_*.ipynb")}
    for name in ("generate_v5_execution_reset_notebooks.py", "generate_v5_release_certification_notebook.py",
                 "generate_v5_protocol_lock_notebook.py", "generate_prospective_cohort_notebook.py"):
        shutil.copyfile(ROOT / "scripts" / name, scripts / name)
        subprocess.run([sys.executable, str(scripts / name)], cwd=tmp_path, check=True)
    after = {path.name: path.read_bytes() for path in target.glob("KAGGLE_V5_*.ipynb")}
    assert after == before
    generated = {
        "KAGGLE_V5_RUNTIME_BASELINE.ipynb", "KAGGLE_V5_COLLECTOR_TRAINING.ipynb",
        "KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb", "KAGGLE_V5_DATASET_COLLECTION.ipynb",
        "KAGGLE_V5_CUSTODY_COMPLETION.ipynb", "KAGGLE_V5_RELEASE_CERTIFICATION.ipynb",
    }
    assert all(b"\r\n" not in after[name] for name in generated)


@pytest.fixture
def equal_decision_runs(tmp_path, monkeypatch):
    from hispa.artifacts import v5_custody as custody
    from hispa.artifacts.records import sha256_file
    stage='collector_training'
    paths=[]
    for run in ('20261004T160509Z','20261004T164439Z'):
        path=tmp_path/'evidence/v5'/stage/'runs'/run/'training_decision.json'
        path.parent.mkdir(parents=True);path.write_bytes(b'{"decision":"PASS"}\n');paths.append(path)
    receipt=custody.custody_receipt_path(tmp_path,stage,paths[1].parent.name)
    receipt.parent.mkdir(parents=True);receipt.write_bytes(b'{"sealed":"approved receipt"}\n')
    calls=[]
    def validate(root,**kwargs):
        calls.append(kwargs)
        return {'public_decision_path':paths[1].relative_to(root).as_posix()}
    monkeypatch.setattr(custody,'validate_public_custody_receipt',validate)
    monkeypatch.setattr(custody,'committed_custody_receipt_sha256',lambda root,stage,run_id:sha256_file(custody.custody_receipt_path(root,stage,run_id)))
    kwargs={'stage':stage,'decision_filename':'training_decision.json','decision_sha256':sha256_file(paths[1]),'custody_sha256':sha256_file(receipt)}
    return custody,tmp_path,paths,receipt,kwargs,calls


def test_equal_decisions_resolve_only_by_authorized_custody(equal_decision_runs):
    custody,root,paths,receipt,kwargs,calls=equal_decision_runs
    assert custody.resolve_custody_bound_decision(root,**kwargs)==paths[1]
    assert calls==[{'stage':'collector_training','run_id':paths[1].parent.name,'decision_sha256':kwargs['decision_sha256']}]


def test_equal_decisions_without_matching_custody_fail(equal_decision_runs):
    custody,root,paths,receipt,kwargs,calls=equal_decision_runs
    receipt.unlink()
    with pytest.raises(custody.V5CustodyError,match='missing or ambiguous'):
        custody.resolve_custody_bound_decision(root,**kwargs)
    assert not calls


def test_equal_custody_hashes_remain_ambiguous(equal_decision_runs):
    custody,root,paths,receipt,kwargs,calls=equal_decision_runs
    second=custody.custody_receipt_path(root,'collector_training',paths[0].parent.name)
    second.parent.mkdir(parents=True);second.write_bytes(receipt.read_bytes())
    with pytest.raises(custody.V5CustodyError,match='ambiguous'):
        custody.resolve_custody_bound_decision(root,**kwargs)
    assert not calls


def test_modified_custody_receipt_cannot_select_a_run(equal_decision_runs):
    custody,root,paths,receipt,kwargs,calls=equal_decision_runs
    receipt.write_bytes(b'changed')
    with pytest.raises(custody.V5CustodyError,match='missing or ambiguous'):
        custody.resolve_custody_bound_decision(root,**kwargs)
    assert not calls


def test_modified_decision_cannot_select_the_other_identical_run(equal_decision_runs):
    custody,root,paths,receipt,kwargs,calls=equal_decision_runs
    paths[1].write_bytes(b'changed')
    with pytest.raises(custody.V5CustodyError,match='missing or ambiguous'):
        custody.resolve_custody_bound_decision(root,**kwargs)
    assert not calls


def test_custody_path_must_name_the_selected_decision(equal_decision_runs,monkeypatch):
    custody,root,paths,receipt,kwargs,calls=equal_decision_runs
    monkeypatch.setattr(custody,'validate_public_custody_receipt',lambda *a,**k:{'public_decision_path':paths[0].relative_to(root).as_posix()})
    with pytest.raises(custody.V5CustodyError,match='different predecessor'):
        custody.resolve_custody_bound_decision(root,**kwargs)


def test_actual_preserved_c1_collision_resolves_to_approved_run():
    from hispa.artifacts.v5_custody import resolve_custody_bound_decision
    state=json.loads((ROOT/'config/route_b/v5_authorization_state.json').read_text())
    path=resolve_custody_bound_decision(ROOT,stage='collector_training',decision_filename='training_decision.json',decision_sha256=state['collector_qualification_evidence_sha256'],custody_sha256=state['collector_training_custody_sha256'])
    assert path.parent.name=='20261004T164439Z'


def test_c2_c3_and_d1_select_predecessors_by_both_authorized_hashes():
    for name in ('COLLECTOR_QUALIFICATION','DATASET_COLLECTION','D1_PHASE1'):
        notebook=json.loads((ROOT/f'notebooks/prospective/KAGGLE_V5_{name}.ipynb').read_text())
        inputs=''.join(notebook['cells'][2]['source'])
        assert 'resolve_custody_bound_decision' in inputs
        if name=='D1_PHASE1':
            assert "custody_sha256=state['collection_custody_sha256']" in inputs
        else:
            assert "custody_sha256=state['collector_training_custody_sha256']" in inputs
        if name=='DATASET_COLLECTION':
            assert "custody_sha256=state['collector_qualification_custody_sha256']" in inputs
