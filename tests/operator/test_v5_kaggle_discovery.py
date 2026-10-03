"""Regression coverage for pre-create 403 and immutable private creation."""

import functools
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
               creates=[], tokens=[], list_error=None, create_error=None, create_payload={},
               metadata=NS(ref='owner/dataset', is_private=True, current_version_number=1))
    class API:
        def list_datasets(self, request):
            state.requests.append(request)
            if state.list_error:
                raise state.list_error
            return state.pages.pop(0)
        def get_dataset(self, request):
            return state.metadata
        def create_dataset(self, request):
            state.creates.append(request)
            if state.create_error:
                raise state.create_error
            return NS(to_dict=lambda: state.create_payload)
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
            ApiListDatasetsRequest=NS, ApiGetDatasetRequest=NS, ApiCreateDatasetRequest=NS,
            DatasetSelectionGroup=NS(DATASET_SELECTION_GROUP_MY='authenticated-my')),
        'kagglesdk.blobs.types.blob_api_service': NS(ApiBlobType=NS(DATASET='dataset')),
        'kagglehub.config': NS(set_kaggle_api_token=state.tokens.append),
        'kagglehub.gcs_upload': NS(upload_files_and_directories=lambda *a, **kw:
                                 NS(to_proto=lambda: NS(files=['recursive-file'], directories=['nested']))),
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
    assert sdk.creates[0].is_private is True
    assert sdk.creates[0].files == ['recursive-file']
    assert sdk.creates[0].directories == ['nested']
    assert sdk.tokens == ['fixture-token-not-real']
