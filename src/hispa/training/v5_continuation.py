"""Sealed epoch-boundary state for exact continuation, never a new attempt."""
from __future__ import annotations

import json
import os
import random
import re
import tempfile
from pathlib import Path

import numpy as np

from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file


class ContinuationError(RuntimeError):
    """Continuation state does not bind the original computation."""


def _loader_state(loaders):
    import torch
    result = {}
    for name, loader in sorted(loaders.items()):
        if not isinstance(loader, torch.utils.data.DataLoader) or loader.num_workers != 0:
            raise ContinuationError('Only the locked single-process DataLoaders can continue')
        if type(loader.sampler) not in {torch.utils.data.RandomSampler, torch.utils.data.SequentialSampler}:
            raise ContinuationError('Loader sampler is outside the reviewed continuation contract')
        if type(loader.batch_sampler) is not torch.utils.data.BatchSampler:
            raise ContinuationError('Custom batch ordering cannot be continued')
        if isinstance(loader.sampler, torch.utils.data.RandomSampler) and loader.sampler.generator is not loader.generator:
            raise ContinuationError('Loader sampler has a separate unrecorded generator')
        result[name] = {
            'batches': len(loader), 'samples': len(loader.dataset),
            'batch_size': loader.batch_size, 'drop_last': loader.drop_last,
            'trajectory_ids': sorted(getattr(loader.dataset, 'trajectory_ids', ())),
            'sampler': type(loader.sampler).__name__,
            'collate': loader.collate_fn.__module__+'.'+loader.collate_fn.__qualname__,
            'generator': None if loader.generator is None else loader.generator.get_state(),
        }
    return result


def _numeric_flags():
    import torch
    return {'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'default_dtype': str(torch.get_default_dtype()),
            'num_threads': torch.get_num_threads(), 'num_interop_threads': torch.get_num_interop_threads()}


def _durable_json(path, value):
    atomic_json_write(path, value)
    with path.open('r+b') as stream: os.fsync(stream.fileno())
    if hasattr(os, 'O_DIRECTORY'):
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(descriptor)
        finally: os.close(descriptor)


class EpochContinuation:
    """Retain two durable generations; caller must separately approve same-run resume."""

    def __init__(self, repository: Path, directory: Path, binding: dict, *, _read_completed: bool = False):
        repository = repository.resolve(strict=True)
        directory = directory.resolve()
        if directory == repository or directory.is_relative_to(repository):
            raise ContinuationError('Private continuation state must stay outside Git')
        required = {'stage', 'run_id', 'repository_commit', 'runtime_payload_hash',
                    'protocol_hash', 'input_hashes', 'seed', 'device', 'training_contract'}
        if set(binding) != required:
            raise ContinuationError('Incomplete original-run continuation binding')
        allowed = {'collector_training': {3988000416, 2833462640}, 'g2': {17, 29}}
        if binding['seed'] not in allowed.get(binding['stage'], set()):
            raise ContinuationError('Continuation cannot open another training seed')
        if re.fullmatch(r'[0-9]{8}T[0-9]{6}Z(?:-[a-z0-9-]+)?', binding['run_id']) is None:
            raise ContinuationError('Invalid original run identity')
        if re.fullmatch(r'[0-9a-f]{40}', binding['repository_commit']) is None:
            raise ContinuationError('Invalid original source identity')
        hashes = [binding['runtime_payload_hash'], binding['protocol_hash'], *binding['input_hashes'].values()]
        if not binding['input_hashes'] or any(not isinstance(x, str) or re.fullmatch(r'[0-9a-f]{64}', x) is None for x in hashes):
            raise ContinuationError('Invalid original input/runtime/protocol fingerprints')
        self.directory, self.binding = directory, json.loads(json.dumps(binding))
        self.binding_hash = canonical_json_hash(self.binding)
        if _read_completed and not directory.is_dir():
            raise ContinuationError('Completed continuation packet is absent')
        directory.mkdir(parents=True, exist_ok=True)
        if not _read_completed and (directory/'terminal.json').exists():
            raise ContinuationError('A completed scientific outcome cannot be continued')

    @classmethod
    def completed_selection(cls, repository: Path, directory: Path, binding: dict):
        """Verify and read finished training; do not restore or recompute it."""
        import torch
        packet = cls(repository,directory,binding,_read_completed=True)
        terminal_path = packet.directory/'terminal.json'
        if not terminal_path.is_file() or terminal_path.is_symlink():
            raise ContinuationError('Completed attempt lacks its original terminal seal')
        terminal = json.loads(terminal_path.read_text(encoding='utf-8'))
        if terminal.get('decision') != 'PASS' or terminal.get('binding_hash') != packet.binding_hash:
            raise ContinuationError('Completed attempt outcome/binding changed')
        head = packet._head()
        if head is None:
            raise ContinuationError('Completed attempt lacks its final sealed checkpoint')
        value = torch.load(packet.directory/head['checkpoint'],map_location='cpu',weights_only=True)
        if value['binding'] != packet.binding or value['epoch'] != head['epoch']:
            raise ContinuationError('Completed selection differs from its original seal')
        return {'epoch':value['epoch'],'selection':value['selection']}

    def preflight(self, *, stage: str, seed: int, device: str, resume: bool):
        if any(self.binding[key] != value for key,value in {'stage':stage,'seed':seed,'device':device}.items()):
            raise ContinuationError('Original continuation stage/seed/device differs from computation')
        if (self.directory/'terminal.json').exists():
            raise ContinuationError('A terminal computation cannot continue')
        head=self._head()
        if resume and head is None:
            raise ContinuationError('Continuation requires a sealed initial or completed epoch')
        if not resume and head is not None:
            raise ContinuationError('A fresh attempt cannot reuse existing continuation state')

    def _head(self):
        path = self.directory/'head.json'
        if not path.exists():
            return None
        value = json.loads(path.read_text(encoding='utf-8'))
        if value.get('binding_hash') != self.binding_hash or value.get('binding') != self.binding:
            raise ContinuationError('Continuation belongs to different source/runtime/inputs/run')
        epoch = value.get('epoch')
        if type(epoch) is not int or epoch < 0 or value.get('checkpoint') != f'epoch-{epoch:06d}.pt':
            raise ContinuationError('Malformed continuation generation')
        checkpoint = self.directory/value['checkpoint']
        if checkpoint.is_symlink() or not checkpoint.is_file() or sha256_file(checkpoint) != value.get('sha256'):
            raise ContinuationError('Latest continuation checkpoint is incomplete or corrupt')
        return value

    def save(self, epoch: int, model, optimizer, loaders: dict, selection: dict):
        import torch
        if (self.directory/'terminal.json').exists():
            raise ContinuationError('Refusing continuation after a terminal outcome')
        head = self._head()
        if type(epoch) is not int or epoch < 0 or (head and epoch <= head['epoch']):
            raise ContinuationError('Completed epochs cannot be overwritten or replayed')
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        numpy_state = np.random.get_state()
        value = {'binding': self.binding, 'epoch': epoch, 'model': model.state_dict(),
                 'optimizer': optimizer.state_dict(), 'model_training': model.training,
                 'optimizer_class': type(optimizer).__module__+'.'+type(optimizer).__qualname__,
                 'model_class': type(model).__module__+'.'+type(model).__qualname__,
                 'selection': selection, 'loaders': _loader_state(loaders), 'numeric_flags': _numeric_flags(),
                 'torch_version': str(torch.__version__), 'numpy_version': np.__version__,
                 'python_rng': random.getstate(), 'numpy_rng': (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
                 'torch_rng': torch.get_rng_state(),
                 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        json.dumps(selection, allow_nan=False)
        target = self.directory/f'epoch-{epoch:06d}.pt'
        if target.exists():
            raise ContinuationError('Unsealed checkpoint exists; preserve it for review before continuation')
        descriptor, name = tempfile.mkstemp(prefix='.checkpoint-', dir=self.directory)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, 'wb') as stream:
                torch.save(value, stream)
                stream.flush(); os.fsync(stream.fileno())
            os.replace(temporary, target)
            seal = {'binding': self.binding, 'binding_hash': self.binding_hash,
                    'epoch': epoch, 'checkpoint': target.name, 'sha256': sha256_file(target),
                    'scientific_evidence': False, 'new_attempt': False}
            _durable_json(self.directory/f'epoch-{epoch:06d}.json', seal)
            _durable_json(self.directory/'head.json', seal)
            # Selected scientific checkpoints are separate and never pruned here.
            for old in self.directory.glob('epoch-*.pt'):
                if old.name not in {target.name, head['checkpoint'] if head else ''}:
                    old.unlink()
        finally:
            if temporary.exists(): temporary.unlink()
        return seal

    def restore(self, model, optimizer, loaders: dict):
        import torch
        if (self.directory/'terminal.json').exists():
            raise ContinuationError('A terminal scientific outcome cannot be resumed')
        head = self._head()
        if head is None:
            raise ContinuationError('No sealed initial or completed epoch is available')
        value = torch.load(self.directory/head['checkpoint'], map_location='cpu', weights_only=True)
        if value['binding'] != self.binding or value['epoch'] != head['epoch']:
            raise ContinuationError('Checkpoint contents disagree with the original-run seal')
        if value['torch_version'] != str(torch.__version__) or value['numpy_version'] != np.__version__:
            raise ContinuationError('Numerical package versions changed since interruption')
        if value.get('numeric_flags') != _numeric_flags():
            raise ContinuationError('Determinism/precision settings changed since interruption')
        if value['optimizer_class'] != type(optimizer).__module__+'.'+type(optimizer).__qualname__ or value['model_class'] != type(model).__module__+'.'+type(model).__qualname__:
            raise ContinuationError('Model/optimizer implementation changed since interruption')
        if value['optimizer']['param_groups'] != optimizer.state_dict()['param_groups']:
            raise ContinuationError('Optimizer configuration changed since interruption')
        current = _loader_state(loaders)
        if set(current) != set(value['loaders']):
            raise ContinuationError('Loader roles changed since interruption')
        for name, actual in current.items():
            saved = value['loaders'][name]
            if {k: v for k, v in actual.items() if k != 'generator'} != {k: v for k, v in saved.items() if k != 'generator'}:
                raise ContinuationError('Loader ordering/shape changed since interruption')
            if (actual['generator'] is None) != (saved['generator'] is None):
                raise ContinuationError('Loader generator ownership changed since interruption')
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if len(value['cuda_rng']) != count:
            raise ContinuationError('CUDA device inventory changed since interruption')
        model.load_state_dict(value['model'], strict=True)
        optimizer.load_state_dict(value['optimizer'])
        model.train(value['model_training'])
        for name, state in value['loaders'].items():
            if state['generator'] is not None: loaders[name].generator.set_state(state['generator'])
        random.setstate(value['python_rng'])
        state = value['numpy_rng']
        np.random.set_state((state[0], np.asarray(state[1], dtype=np.uint32), *state[2:]))
        torch.set_rng_state(value['torch_rng'])
        if count: torch.cuda.set_rng_state_all(value['cuda_rng'])
        return {'epoch': value['epoch'], 'selection': value['selection']}

    def finish(self, decision: str):
        if decision not in {'PASS', 'FAIL'}:
            raise ContinuationError('Only final scientific outcomes close continuation')
        if (self.directory/'terminal.json').exists():
            raise ContinuationError('Terminal continuation record already exists')
        _durable_json(self.directory/'terminal.json', {
            'decision': decision, 'binding_hash': self.binding_hash,
            'scientific_evidence': False, 'resume_authorized': False})
