"""Regression coverage for pre-create 403 and immutable private creation."""

import functools
import hashlib
import json
import shutil

import requests
from kagglesdk.datasets.types.dataset_api_service import (
    ApiCreateDatasetRequest, ApiDatasetNewFile, ApiUploadDirectoryInfo,
)
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

from hispa.kaggle import storage


@pytest.fixture
def sdk(monkeypatch):
    monkeypatch.setenv('KAGGLE_API_TOKEN', 'fixture-token-not-real')
    monkeypatch.setenv('HISPA_KAGGLE_OWNER', 'owner')
    state = NS(pages=[NS(datasets=[], next_page_token='')], requests=[],
               creates=[], tokens=[], list_error=None, create_error=None, create_payload={}, direct=False, listed=False,
               expected_handle='owner/dataset',
               metadata=NS(ref='owner/dataset', is_private=True, current_version_number=1))
    file = ApiDatasetNewFile(); file.token = 'fixture-root-blob'
    nested_file = ApiDatasetNewFile(); nested_file.token = 'fixture-nested-blob'
    nested = ApiUploadDirectoryInfo(); nested.name = 'nested'; nested.files = [nested_file]
    def send(session, prepared, **kwargs):
        body = json.loads(prepared.body)
        state.creates.append(body)
        assert prepared.url == 'https://www.kaggle.com/api/v1/datasets/create/new'
        assert prepared.method == 'POST'
        assert prepared.headers['Authorization'] == 'Bearer fixture-token-not-real'
        owner, slug = state.expected_handle.split('/', 1)
        assert body['ownerSlug'] == owner and body['slug'] == slug
        assert body['title'] == slug and body['isPrivate'] is True
        assert kwargs['timeout'] == (10, 120) and kwargs['allow_redirects'] is False
        if state.create_error:
            raise state.create_error
        state.direct = True
        response = requests.Response(); response.status_code = 200
        response._content = json.dumps(state.create_payload).encode()
        return response
    monkeypatch.setattr(requests.sessions.Session, 'send', send)
    class API:
        def list_datasets(self, request):
            state.requests.append(request)
            if state.list_error:
                raise state.list_error
            response = state.pages.pop(0) if state.pages else NS(datasets=[], next_page_token='')
            state.listed = any(storage.normalize_dataset_identity(item.ref) == state.expected_handle for item in (response.datasets or []))
            return response
        def get_dataset(self, request):
            if not state.listed and not state.direct:
                response = requests.Response(); response.status_code = 404
                raise requests.HTTPError('404 missing in fixture', response=response)
            return state.metadata
        def create_dataset(self, request):
            pytest.fail('the failing RPC create route must not be used')
        def create_dataset_version(self, request):
            pytest.fail('automatic version creation is forbidden')
    class Client:
        def __init__(self, **kwargs):
            assert kwargs == {'env': 'production', 'api_token': 'fixture-token-not-real'}
            self.datasets = NS(dataset_api_client=API())
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
    modules = {
        'kagglesdk': NS(KaggleClient=Client),
        'kagglesdk.kaggle_env': NS(KaggleEnv=NS(PROD='production')),
        'kagglesdk.datasets.types.dataset_api_service': NS(
            ApiListDatasetsRequest=NS, ApiGetDatasetRequest=NS, ApiCreateDatasetRequest=ApiCreateDatasetRequest,
            DatasetSelectionGroup=NS(DATASET_SELECTION_GROUP_MY='authenticated-my')),
        'kagglesdk.blobs.types.blob_api_service': NS(ApiBlobType=NS(DATASET='dataset')),
        'kagglehub.config': NS(set_kaggle_api_token=state.tokens.append),
        'kagglehub.gcs_upload': NS(upload_files_and_directories=lambda *a, **kw:
                                 NS(to_proto=lambda: NS(files=[file], directories=[nested]))),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return state


def test_missing_dataset_never_calls_forbidden_status_endpoint(sdk):
    def forbidden(*args):
        pytest.fail('GetDatasetStatus must not be called for a missing Dataset')
    assert storage.dataset_status('owner/dataset', runner=forbidden) is None
    assert sdk.requests[0].group == 'authenticated-my'


def test_lookup_paginates_private_datasets_and_preserves_version(sdk):
    sdk.pages = [NS(datasets=[NS(ref='owner/other')], next_page_token='second'),
                 NS(datasets=[NS(ref='owner/dataset')], next_page_token='')]
    assert storage._lookup_owned_dataset('owner/dataset') == {'is_private': True, 'current_version_number': 1}
    assert [r.page_token for r in sdk.requests] == ['', 'second']


@pytest.mark.parametrize('bad', ['public', 'wrong_identity'])
def test_existing_identity_or_privacy_failure_is_blocking(sdk, bad):
    sdk.pages = [NS(datasets=[NS(ref='owner/dataset')], next_page_token='')]
    if bad == 'public':
        sdk.metadata.is_private = False
    else:
        sdk.metadata.ref = 'owner/other'
    with pytest.raises(storage.KaggleStorageError):
        storage._lookup_owned_dataset('owner/dataset')


@pytest.mark.parametrize('bad', ['403', 'malformed', 'pagination_cycle'])
def test_discovery_failure_never_means_absent_or_upload(sdk, tmp_path, bad):
    if bad == '403':
        sdk.list_error = RuntimeError('403 Forbidden fixture-token-not-real')
    elif bad == 'malformed':
        sdk.pages = [NS(datasets=None, next_page_token='')]
    else:
        sdk.pages = [NS(datasets=[], next_page_token='repeat')] * 2
    (tmp_path / 'private.bin').write_bytes(b'fixture')
    with pytest.raises(storage.KaggleStorageError) as error:
        storage.create_once_and_verify(
            tmp_path, stage='canary', run_id='20261003T010203Z',
            uploader=lambda *a: pytest.fail('upload must not happen'), sleeper=lambda *a: None,
            status_loader=functools.partial(storage.dataset_status, lookup=storage._lookup_owned_dataset),
        )
    assert 'fixture-token-not-real' not in str(error.value)
    assert sdk.creates == []


def test_owner_mismatch_stops_before_lookup(sdk):
    with pytest.raises(storage.KaggleStorageError, match='owner must match'):
        storage._lookup_owned_dataset('another/dataset')
    assert sdk.requests == []


def test_existing_dataset_status_lag_does_not_mean_absent():
    result = storage.dataset_status(
        'owner/dataset', lookup=lambda _: {'current_version_number': 1, 'is_private': True},
        runner=lambda _: subprocess.CompletedProcess([], 1, '', '404 Not Found'),
    )
    assert result['status'] is None and result['current_version_number'] == 1


def test_discovery_status_version_disagreement_is_blocking():
    with pytest.raises(storage.KaggleStorageError, match='version changed'):
        storage.dataset_status(
            'owner/dataset', lookup=lambda _: {'current_version_number': 1},
            runner=lambda _: subprocess.CompletedProcess([], 0, '{"status":"complete","current_version_number":2}', ''),
        )


@pytest.mark.parametrize('conflict', [False, True, 'body'])
def test_upload_is_private_create_only_even_on_conflict(sdk, tmp_path, conflict):
    if conflict:
        if conflict == 'body':
            sdk.create_payload = {'error': 'Dataset exists', 'errorCode': 409}
        else:
            sdk.create_error = RuntimeError('409 Conflict')
        with pytest.raises(storage.KaggleStorageError, match='409'):
            storage._upload_recursive_private('owner/dataset', tmp_path)
    else:
        storage._upload_recursive_private('owner/dataset', tmp_path)
    assert len(sdk.creates) == 1
    assert sdk.creates[0]['isPrivate'] is True
    assert sdk.creates[0]['files'][0]['token'] == 'fixture-root-blob'
    assert sdk.creates[0]['directories'][0]['name'] == 'nested'
    assert sdk.creates[0]['directories'][0]['files'][0]['token'] == 'fixture-nested-blob'
    assert sdk.tokens == ['fixture-token-not-real']


def test_nil_slug_backend_error_is_reported_without_accepting_create(sdk, tmp_path):
    sdk.create_payload = {'ref': '', 'status': 'Error', 'error': "Dataset url's dataset slugs and hashlink are all null"}
    with pytest.raises(storage.KaggleStorageError, match='all null'):
        storage._upload_recursive_private('owner/dataset', tmp_path)
    assert len(sdk.creates) == 1


def test_lost_slug_in_real_serializer_stops_before_create(sdk, monkeypatch, tmp_path):
    original = ApiCreateDatasetRequest.to_dict
    def missing_slug(request, *args, **kwargs):
        payload = original(request, *args, **kwargs)
        payload.pop('slug', None)
        return payload
    monkeypatch.setattr(ApiCreateDatasetRequest, 'to_dict', missing_slug)
    with pytest.raises(storage.KaggleStorageError, match='serialization lost'):
        storage._upload_recursive_private('owner/dataset', tmp_path)
    assert sdk.creates == []


@pytest.mark.parametrize('problem', [None, 'missing', 'changed', 'duplicate'])
def test_nested_kaggle_input_mount_is_checked_before_provisioning(tmp_path, problem):
    mounted = tmp_path / 'datasets/sabahatabbas/hispa-route-b-hybrid-inputs'
    mounted.mkdir(parents=True)
    expected = {}
    for name in ['collector_training_derived.hdf5', 'bootstrap_training_manifest.json']:
        data = ('synthetic-no-science-' + name).encode()
        (mounted / name).write_bytes(data)
        expected[name] = hashlib.sha256(data).hexdigest()
    target = mounted / 'collector_training_derived.hdf5'
    if problem == 'missing':
        target.unlink()
    elif problem == 'changed':
        target.write_bytes(b'wrong bytes')
    elif problem == 'duplicate':
        duplicate = tmp_path / 'second'
        duplicate.mkdir()
        (duplicate / target.name).write_bytes(target.read_bytes())
    if problem:
        with pytest.raises(storage.KaggleStorageError, match='exactly one hash-valid'):
            storage.discover_locked_inputs(tmp_path, expected)
    else:
        found = storage.discover_locked_inputs(tmp_path, expected)
        assert all(path.parent == mounted for path in found.values())


def test_failed_canary_preserves_uploaded_source_files(sdk, monkeypatch, tmp_path, capsys):
    from hispa.cli import v5_kaggle
    def rejected(*args, **kwargs):
        raise storage.KaggleStorageError("Dataset url's dataset slugs and hashlink are all null")
    monkeypatch.setattr(v5_kaggle, 'create_once_and_verify', rejected)
    receipt = tmp_path / 'receipt.json'
    assert v5_kaggle.main(['canary', '--run-id', '20261003T010203Z', '--receipt', str(receipt)]) == 1
    result = json.loads(capsys.readouterr().out.split('HISPA_RESULT_JSON=', 1)[1])
    root = tmp_path / 'hispa-v5-storage-canary-20261003T010203Z'
    assert result['preserved_canary_root'] == str(root)
    assert (root / 'nested/deeper/sentinel.json').is_file()
    assert not receipt.exists()


@pytest.mark.parametrize('value', [
    'SabahatAbbas/hispa-v5-storage-canary-20261003t091901z',
    'https://www.kaggle.com/datasets/sabahatabbas/hispa-v5-storage-canary-20261003t091901z',
    '/datasets/sabahatabbas/hispa-v5-storage-canary-20261003t091901z/',
])
def test_dataset_ref_formats_preserve_owner_and_slug(value):
    assert storage.normalize_dataset_identity(value) == 'sabahatabbas/hispa-v5-storage-canary-20261003t091901z'


@pytest.mark.parametrize('value', [
    'https://www.kaggle.com.evil.invalid/datasets/owner/dataset',
    'https://user:password@www.kaggle.com/datasets/owner/dataset',
    'https://www.kaggle.com/', 'owner/dataset/versions/2',
])
def test_unexpected_dataset_identities_are_rejected(value):
    with pytest.raises(storage.KaggleStorageError):
        storage.normalize_dataset_identity(value)


def test_created_url_is_verified_before_my_listing_is_indexed(sdk, tmp_path):
    run_id = '20261003T091901Z'
    handle = storage.private_dataset_handle('owner', 'storage_canary', run_id)
    sdk.expected_handle = handle
    sdk.create_payload = {'ref': 'https://www.kaggle.com/datasets/' + handle,
                          'url': 'https://www.kaggle.com/datasets/' + handle, 'status': 'ready'}
    sdk.metadata.ref = sdk.create_payload['ref']
    (tmp_path / 'root.txt').write_bytes(b'synthetic-canary')
    (tmp_path / 'nested').mkdir()
    (tmp_path / 'nested/payload.bin').write_bytes(b'nested')
    runner = lambda _: subprocess.CompletedProcess([], 0, '{"status":"complete","current_version_number":1}', '')
    def download(versioned, output):
        assert versioned == handle + '/versions/1'
        target = output / 'download'
        shutil.copytree(tmp_path, target)
        return target
    result = storage.create_once_and_verify(
        tmp_path, stage='storage_canary', run_id=run_id,
        status_loader=functools.partial(storage.dataset_status, runner=runner),
        downloader=download, sleeper=lambda _: None,
    )
    assert result['decision'] == 'KAGGLE_DATASET_VERIFIED'
    assert len(sdk.creates) == 1
    # Only the three pre-create absence probes used listing; post-create reads were direct.
    assert len(sdk.requests) == 3


@pytest.mark.parametrize('visible', [True, False])
def test_read_only_recovery_can_never_upload(tmp_path, monkeypatch, visible):
    monkeypatch.setenv('KAGGLE_API_TOKEN', 'fixture-token-not-real')
    monkeypatch.setenv('HISPA_KAGGLE_OWNER', 'owner')
    (tmp_path / 'root.txt').write_bytes(b'synthetic-canary')
    def download(_, output):
        target = output / 'download'
        shutil.copytree(tmp_path, target)
        return target
    kwargs = dict(stage='storage_canary', run_id='20261003T091901Z', allow_create=False,
                  status_loader=lambda _: {'status':'COMPLETE','current_version_number':1} if visible else None,
                  uploader=lambda *a: pytest.fail('read-only recovery must not upload'),
                  downloader=download, sleeper=lambda _: None)
    if visible:
        result = storage.create_once_and_verify(tmp_path, **kwargs)
        assert result['adopted_existing_version_one'] is True
    else:
        with pytest.raises(storage.KaggleStorageError, match='no upload or create'):
            storage.create_once_and_verify(tmp_path, **kwargs)


def test_other_owner_with_same_run_is_not_treated_as_absent(sdk):
    sdk.pages = [NS(datasets=[NS(ref='https://www.kaggle.com/datasets/different/dataset')], next_page_token='')]
    with pytest.raises(storage.KaggleStorageError, match='different canonical owner'):
        storage._lookup_owned_dataset('owner/dataset')
    assert sdk.creates == []


def test_preserved_canary_corruption_is_not_repaired(sdk, tmp_path, capsys):
    from hispa.cli import v5_kaggle
    root = tmp_path / 'hispa-v5-storage-canary-20261003T091901Z'
    root.mkdir()
    (root / 'root.txt').write_bytes(b'corrupted')
    assert v5_kaggle.main(['canary', '--recover-existing', '--run-id', '20261003T091901Z',
                          '--receipt', str(tmp_path / 'receipt.json')]) == 1
    assert 'refusing to overwrite' in capsys.readouterr().out
    assert (root / 'root.txt').read_bytes() == b'corrupted'
    assert sdk.creates == []
