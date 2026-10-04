import copy
import random

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from hispa.training.v5_continuation import ContinuationError, EpochContinuation


def binding():
    return {'stage': 'g2', 'run_id': '20261004T120000Z',
            'repository_commit': 'a'*40, 'runtime_payload_hash': 'b'*64,
            'protocol_hash': 'c'*64, 'input_hashes': {'training': 'd'*64},
            'seed': 17, 'device': 'cpu', 'training_contract': {'fixture': True}}


def build():
    random.seed(17); np.random.seed(17); torch.manual_seed(17)
    model = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Dropout(.25), torch.nn.Linear(5, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    data = torch.utils.data.TensorDataset(torch.arange(33, dtype=torch.float32).reshape(11, 3)/33)
    loader = torch.utils.data.DataLoader(data, batch_size=4, shuffle=True,
                                       generator=torch.Generator().manual_seed(17), num_workers=0)
    return model, optimizer, {'train': loader}


def epoch(model, optimizer, loaders):
    losses = []
    model.train()
    for (values,) in loaders['train']:
        optimizer.zero_grad(set_to_none=True)
        # Exercise Python, NumPy, Torch dropout and shuffled-loader RNG independently.
        scale = .5 + random.random() + float(np.random.random())
        loss = (model(values)*scale).square().mean()
        loss.backward(); optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def exact(first, second):
    if isinstance(first, torch.Tensor): assert torch.equal(first, second)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first: exact(first[key], second[key])
    elif isinstance(first, (list, tuple)):
        assert len(first) == len(second)
        for a, b in zip(first, second, strict=True): exact(a, b)
    else: assert first == second


def test_interrupted_continuation_equals_uninterrupted_model_optimizer_losses_and_rng(tmp_path):
    repository = tmp_path/'repo'; repository.mkdir()
    model, optimizer, loaders = build()
    reference_losses = [epoch(model, optimizer, loaders) for _ in range(4)]
    reference_model = copy.deepcopy(model.state_dict())
    reference_optimizer = copy.deepcopy(optimizer.state_dict())
    reference_next = (random.random(), float(np.random.random()), torch.rand(3))
    model, optimizer, loaders = build()
    continuation = EpochContinuation(repository, tmp_path/'private', binding())
    observed = []
    for i in range(1, 3):
        observed.append(epoch(model, optimizer, loaders))
        continuation.save(i, model, optimizer, loaders, {'losses': observed})
    # A new process/model/optimizer/loader consumes RNG and initializes different state.
    model, optimizer, loaders = build()
    random.random(); np.random.random(); torch.rand(20)
    restored = EpochContinuation(repository, tmp_path/'private', binding()).restore(model, optimizer, loaders)
    assert restored['epoch'] == 2
    observed = restored['selection']['losses']
    for _ in range(2): observed.append(epoch(model, optimizer, loaders))
    assert observed == reference_losses
    exact(model.state_dict(), reference_model)
    exact(optimizer.state_dict(), reference_optimizer)
    exact((random.random(), float(np.random.random()), torch.rand(3)), reference_next)


@pytest.mark.parametrize('field,value', [
    ('repository_commit', 'e'*40), ('runtime_payload_hash', 'e'*64),
    ('protocol_hash', 'e'*64), ('input_hashes', {'training': 'e'*64}),
    ('run_id', '20261004T130000Z'), ('seed', 29), ('training_contract', {'changed': True}),
])
def test_changed_original_binding_is_rejected_before_model_state_changes(tmp_path, field, value):
    repository=tmp_path/'repo';repository.mkdir();model,optimizer,loaders=build()
    progress=EpochContinuation(repository,tmp_path/'private',binding())
    epoch(model,optimizer,loaders);progress.save(1,model,optimizer,loaders,{})
    before=copy.deepcopy(model.state_dict());changed=binding();changed[field]=value
    with pytest.raises(ContinuationError,match='different source/runtime/inputs/run'):
        EpochContinuation(repository,tmp_path/'private',changed).restore(model,optimizer,loaders)
    exact(model.state_dict(),before)


def test_corrupt_latest_generation_is_rejected_without_silent_rollback(tmp_path):
    repository=tmp_path/'repo';repository.mkdir();model,optimizer,loaders=build()
    progress=EpochContinuation(repository,tmp_path/'private',binding())
    for i in (1,2): epoch(model,optimizer,loaders);progress.save(i,model,optimizer,loaders,{})
    (progress.directory/'epoch-000002.pt').write_bytes(b'corrupt')
    with pytest.raises(ContinuationError,match='incomplete or corrupt'):progress.restore(model,optimizer,loaders)


def test_completed_fail_cannot_be_resumed_and_only_two_training_generations_remain(tmp_path):
    repository=tmp_path/'repo';repository.mkdir();model,optimizer,loaders=build()
    progress=EpochContinuation(repository,tmp_path/'private',binding())
    for i in (1,2,3): epoch(model,optimizer,loaders);progress.save(i,model,optimizer,loaders,{})
    assert len(list(progress.directory.glob('epoch-*.pt'))) == 2
    assert len(list(progress.directory.glob('epoch-*.json'))) == 3
    progress.finish('FAIL')
    with pytest.raises(ContinuationError,match='terminal'):progress.restore(model,optimizer,loaders)
    with pytest.raises(ContinuationError,match='completed scientific'):EpochContinuation(repository,tmp_path/'private',binding())


def test_confirmatory_seed_and_inside_repository_private_state_are_rejected(tmp_path):
    repository=tmp_path/'repo';repository.mkdir();changed=binding();changed['seed']=43
    with pytest.raises(ContinuationError,match='another training seed'):EpochContinuation(repository,tmp_path/'private',changed)
    with pytest.raises(ContinuationError,match='outside Git'):EpochContinuation(repository,repository/'private',binding())


def test_failed_head_write_preserves_prior_sealed_generation(tmp_path,monkeypatch):
    import hispa.training.v5_continuation as module
    repository=tmp_path/'repo';repository.mkdir();model,optimizer,loaders=build()
    progress=EpochContinuation(repository,tmp_path/'private',binding())
    epoch(model,optimizer,loaders);progress.save(1,model,optimizer,loaders,{})
    atomic=module.atomic_json_write
    def fail_head(path,value):
        if path.name=='head.json':raise OSError('fixture disk full')
        return atomic(path,value)
    monkeypatch.setattr(module,'atomic_json_write',fail_head)
    epoch(model,optimizer,loaders)
    with pytest.raises(OSError):progress.save(2,model,optimizer,loaders,{})
    restored=progress.restore(model,optimizer,loaders)
    assert restored['epoch']==1
    assert (progress.directory/'epoch-000002.pt').exists() # Unsealed bytes retained for review.


def test_actual_collector_loop_resumes_without_repeating_completed_epochs(tmp_path,monkeypatch):
    from hispa.training import prospective_collector as collector
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__();self.layer=torch.nn.Linear(55,8);self.drop=torch.nn.Dropout(.2)
        def forward(self,values):
            raw=self.layer(self.drop(values));arm=torch.tanh(raw[...,:6]);logits=raw[...,6:]
            return {'arm':arm,'arm_logits':raw[...,:6],'gripper_logits':logits,'action':torch.cat((arm,torch.ones_like(arm[...,:1])),dim=-1)}
    class Data(torch.utils.data.Dataset):
        def __init__(self,role):self.trajectory_ids=(role,)
        def __len__(self):return 1
        def __getitem__(self,i):
            return {'observations':np.ones((10,55),dtype=np.float32)*.1,
                    'actions':np.concatenate((np.zeros((10,6),dtype=np.float32),np.ones((10,1),dtype=np.float32)),axis=1)}
    monkeypatch.setattr(collector,'build_bounded_heterogeneous_bc_rnn',Tiny)
    threads=torch.get_num_threads();torch.set_num_threads(1)
    repository=tmp_path/'repo';repository.mkdir();seed=3988000416
    scope=binding();scope.update(stage='collector_training',seed=seed)
    def inputs():
        train=torch.utils.data.DataLoader(Data('train'),batch_size=1,shuffle=True,generator=torch.Generator().manual_seed(seed))
        val={'validation':torch.utils.data.DataLoader(Data('validation'),batch_size=1)}
        return dict(train_loader=train,validation_loaders=val,seed=seed,training_authorized=True,
                    training_ids=['train'],validation_ids=['validation'],locked_test_ids=['test'],device='cpu')
    try:
        reference=collector.train_bounded_collector(output_directory=tmp_path/'reference',**inputs())
        progress=EpochContinuation(repository,tmp_path/'progress',scope)
        original_save=progress.save;observed_epochs=[]
        def interrupted(epoch,*args):
            observed_epochs.append(epoch);value=original_save(epoch,*args)
            if epoch==50:raise KeyboardInterrupt('fixture session interruption')
            return value
        monkeypatch.setattr(progress,'save',interrupted)
        with pytest.raises(KeyboardInterrupt):
            collector.train_bounded_collector(output_directory=tmp_path/'interrupted',continuation=progress,**inputs())
        resumed_epochs=[]
        def resumed(epoch,*args):resumed_epochs.append(epoch);return original_save(epoch,*args)
        monkeypatch.setattr(progress,'save',resumed)
        result=collector.train_bounded_collector(output_directory=tmp_path/'interrupted',continuation=progress,resume=True,**inputs())
        assert observed_epochs==list(range(0,51))
        assert resumed_epochs==list(range(51,501))
        assert result==reference # Includes every validation-selected checkpoint hash.
        assert len(list((tmp_path/'progress').glob('epoch-*.pt')))==2
    finally:torch.set_num_threads(threads)


def test_changed_precision_flags_are_rejected_before_loading_parameters(tmp_path):
    repository=tmp_path/'repo';repository.mkdir();model,optimizer,loaders=build()
    progress=EpochContinuation(repository,tmp_path/'private',binding())
    epoch(model,optimizer,loaders);progress.save(1,model,optimizer,loaders,{})
    original=torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('medium' if original!='medium' else 'highest')
        with pytest.raises(ContinuationError,match='Determinism/precision'):progress.restore(model,optimizer,loaders)
    finally:torch.set_float32_matmul_precision(original)


@pytest.mark.parametrize('flat_validation',[False,True])
def test_actual_g2_loop_continuation_preserves_curve_selection_and_early_stop(tmp_path,monkeypatch,flat_validation):
    from hispa.training import mamba as training
    class Tiny(torch.nn.Module):
        def __init__(self,contract):
            super().__init__();self.layer=torch.nn.Linear(55,8);self.drop=torch.nn.Dropout(.15)
        def forward(self,values):
            raw=self.layer(self.drop(values))
            if flat_validation:raw=raw*0
            arm=torch.tanh(raw[...,:6]);logits=raw[...,6:]
            return {'arm':arm,'gripper_logits':logits,'action':torch.cat((arm,torch.ones_like(arm[...,:1])),dim=-1)}
    class Data(torch.utils.data.Dataset):
        def __init__(self,role):self.trajectory_ids=(role,);self.role=role
        def __len__(self):return 3 if self.role=='train' else 1
        def __getitem__(self,i):
            return {'observations':np.ones((41,55),dtype=np.float32)*(.1+i*.05),
                    'actions':np.concatenate((np.zeros((41,6),dtype=np.float32),np.ones((41,1),dtype=np.float32)),axis=1)}
    monkeypatch.setattr(training,'G2MambaPolicy',Tiny)
    repository=tmp_path/'repo';repository.mkdir()
    previous_threads=torch.get_num_threads();torch.set_num_threads(1)
    def inputs():
        return dict(train_loader=torch.utils.data.DataLoader(Data('train'),batch_size=2,shuffle=True,generator=torch.Generator().manual_seed(17)),
                    validation_loaders={'validation':torch.utils.data.DataLoader(Data('validation'),batch_size=1)},
                    seed=17,training_authorized=True,training_ids=['train'],validation_ids=['validation'],locked_test_ids=['test'],device='cpu')
    try:
        reference=training.train_mamba_seed(output_directory=tmp_path/'reference',**inputs())
        progress=EpochContinuation(repository,tmp_path/'progress',binding());save=progress.save
        observed=[]
        interruption_epoch=11 if flat_validation else 3
        def interrupt(epoch,*args):
            observed.append(epoch);value=save(epoch,*args)
            if epoch==interruption_epoch:raise KeyboardInterrupt('fixture stopped')
            return value
        monkeypatch.setattr(progress,'save',interrupt)
        with pytest.raises(KeyboardInterrupt):training.train_mamba_seed(output_directory=tmp_path/'interrupted',continuation=progress,**inputs())
        continued=[]
        def record(epoch,*args):continued.append(epoch);return save(epoch,*args)
        monkeypatch.setattr(progress,'save',record)
        result=training.train_mamba_seed(output_directory=tmp_path/'interrupted',continuation=progress,resume=True,**inputs())
        assert result==reference
        assert observed+continued==list(range(0,len(reference['curve'])+1))
        if flat_validation:assert continued==[] and len(reference['curve'])==11
    finally:torch.set_num_threads(previous_threads)


def test_g2_nonfinite_validation_cannot_be_recorded_as_training_pass(tmp_path,monkeypatch):
    from hispa.training import mamba as training
    class NonfiniteValidation(torch.nn.Module):
        def __init__(self,contract):super().__init__();self.layer=torch.nn.Linear(55,8)
        def forward(self,values):
            raw=self.layer(values)
            if not self.training:raw=raw*float('nan')
            arm=torch.tanh(raw[...,:6]);logits=raw[...,6:]
            return {'arm':arm,'gripper_logits':logits,'action':torch.cat((arm,torch.ones_like(arm[...,:1])),dim=-1)}
    class Data(torch.utils.data.Dataset):
        def __init__(self,role):self.trajectory_ids=(role,)
        def __len__(self):return 1
        def __getitem__(self,i):
            return {'observations':np.zeros((41,55),dtype=np.float32),
                    'actions':np.concatenate((np.zeros((41,6),dtype=np.float32),np.ones((41,1),dtype=np.float32)),axis=1)}
    monkeypatch.setattr(training,'G2MambaPolicy',NonfiniteValidation)
    output=tmp_path/'private'
    with pytest.raises(RuntimeError,match='validation loss is non-finite'):
        training.train_mamba_seed(train_loader=torch.utils.data.DataLoader(Data('train'),batch_size=1),
            validation_loaders={'validation':torch.utils.data.DataLoader(Data('validation'),batch_size=1)},
            seed=17,output_directory=output,training_authorized=True,training_ids=['train'],validation_ids=['validation'],locked_test_ids=['test'],device='cpu')
    assert not (output/'training_manifest.json').exists()
    assert not (output/'best.pth').exists()


def test_initial_seal_recovers_interruption_inside_first_epoch(tmp_path):
    repository = tmp_path / 'repo'
    repository.mkdir()
    model, optimizer, loaders = build()
    reference_losses = epoch(model, optimizer, loaders)
    reference_model = copy.deepcopy(model.state_dict())
    reference_optimizer = copy.deepcopy(optimizer.state_dict())
    reference_next = (random.random(), float(np.random.random()), torch.rand(3))

    model, optimizer, loaders = build()
    packet = EpochContinuation(repository, tmp_path / 'private', binding())
    packet.save(0, model, optimizer, loaders, {'losses': []})
    # Simulate a process dying after one optimizer update and RNG consumption.
    values, = next(iter(loaders['train']))
    optimizer.zero_grad(set_to_none=True)
    scale = .5 + random.random() + float(np.random.random())
    loss = (model(values) * scale).square().mean()
    loss.backward()
    optimizer.step()

    model, optimizer, loaders = build()
    restored = packet.restore(model, optimizer, loaders)
    assert restored == {'epoch': 0, 'selection': {'losses': []}}
    assert epoch(model, optimizer, loaders) == reference_losses
    exact(model.state_dict(), reference_model)
    exact(optimizer.state_dict(), reference_optimizer)
    exact((random.random(), float(np.random.random()), torch.rand(3)), reference_next)