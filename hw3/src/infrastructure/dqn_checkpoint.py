"""Complete CPU Atari DQN snapshots, with streamed initialized replay data only.

Checkpoints are trusted artifacts produced by this program (torch/pickle payload).
ALE clone_state(include_rng=True) captures emulator RNG; Python-side wrappers,
frame stacks, spaces, optimizer, scheduler and all process RNGs are separate state.
"""
import copy
import copyreg
import io
import os
import pickle
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
from gym.utils.seeding import RandomNumberGenerator

_ENV_REFERENCES = {'env', 'ale', 'viewer', '_viewer', 'window', '_window'}
_TRANSITION_ARRAYS = {'observations', 'next_observations', 'actions', 'rewards',
                      'dones', 'observation_framebuffer_idcs', 'next_observation_framebuffer_idcs'}


def _restore_generator(generator_type, bit_generator_type, state):
    bit_generator = bit_generator_type(0)
    bit_generator.state = state
    return generator_type(bit_generator)


def _reduce_generator(generator):
    # Gym 0.25 overrides NumPy's reducer with an old constructor signature that
    # breaks with NumPy 1.26. Serialize the explicit bit-generator state instead,
    # retaining the Gym subclass and its legacy methods without consuming RNG.
    return _restore_generator, (type(generator), type(generator.bit_generator),
                                generator.bit_generator.state)


copyreg.pickle(RandomNumberGenerator, _reduce_generator)


def _class_name(value):
    return type(value).__module__ + '.' + type(value).__qualname__


def _environment_chain(env):
    chain = []
    while True:
        chain.append(env)
        if 'env' not in vars(env):
            return chain
        env = vars(env)['env']


def snapshot_environment(env):
    chain = _environment_chain(env)
    base = chain[-1]
    # Serialize ALEState using its official pickle implementation; this includes
    # emulator/system RNG, unlike the default clone_state(include_rng=False).
    ale = pickle.dumps(base.clone_state(include_rng=True), protocol=5)
    wrappers = []
    for layer in chain:
        fields = {key: value for key, value in vars(layer).items() if key not in _ENV_REFERENCES}
        wrappers.append({'class': _class_name(layer), 'fields': copy.deepcopy(fields)})
    return {'ale_state_pickle': ale, 'layers': wrappers}


def restore_environment(env, state):
    chain = _environment_chain(env)
    assert [_class_name(layer) for layer in chain] == [layer['class'] for layer in state['layers']], 'Environment wrapper chain differs'
    for layer, saved in zip(chain, state['layers']):
        vars(layer).update(copy.deepcopy(saved['fields']))
    chain[-1].restore_state(pickle.loads(state['ale_state_pickle']))


def _process_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch_cpu': torch.get_rng_state()}


def _restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])


def _replay_metadata(buffer):
    scalars, arrays = {}, {}
    for name, value in vars(buffer).items():
        if isinstance(value, np.ndarray):
            assert not value.dtype.hasobject
            if name == 'framebuffer':
                used = min(buffer.framebuffer_idx, buffer.max_framebuffer_size)
                initialized = value[:used]
            elif name in _TRANSITION_ARRAYS:
                initialized = value[:min(buffer.size, buffer.max_size)]
            else:
                initialized = value
            assert initialized.flags.c_contiguous
            arrays[name] = {'full_shape': value.shape, 'saved_shape': initialized.shape,
                            'dtype': value.dtype.str}
        else:
            scalars[name] = copy.deepcopy(value)
    return {'class': _class_name(buffer), 'scalars': scalars, 'arrays': arrays}


def _write_replay(archive, buffer, metadata):
    for name, info in metadata['arrays'].items():
        value = vars(buffer)[name]
        if tuple(info['saved_shape']) != value.shape:
            value = value[:info['saved_shape'][0]]
        # numpy streams non-file handles in bounded chunks. No copy of the full
        # multi-GB framebuffer, and no serialization of np.empty unused capacity.
        with archive.open('replay/'+name+'.npy', 'w', force_zip64=True) as stream:
            np.lib.format.write_array(stream, value, allow_pickle=False)


def _read_replay(archive, buffer, metadata):
    assert _class_name(buffer) == metadata['class']
    vars(buffer).clear()
    vars(buffer).update(copy.deepcopy(metadata['scalars']))
    for name, info in metadata['arrays'].items():
        array = np.empty(tuple(info['full_shape']), dtype=np.dtype(info['dtype']))
        initialized = array if array.shape == tuple(info['saved_shape']) else array[:info['saved_shape'][0]]
        with archive.open('replay/'+name+'.npy') as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError(f'Unsupported NPY version {version}')
            assert not fortran and not dtype.hasobject
            assert shape == tuple(info['saved_shape']) and dtype == array.dtype
            view = memoryview(initialized).cast('B') if initialized.size else memoryview(b'')
            for start in range(0, len(view), 8*1024*1024):
                chunk = view[start:start+8*1024*1024]
                offset = 0
                while offset < len(chunk):
                    count = stream.readinto(chunk[offset:])
                    if not count:
                        raise EOFError('Truncated replay array')
                    offset += count
            assert stream.read(1) == b''
        vars(buffer)[name] = array


def save_checkpoint(path, *, agent, replay_buffer, environments, observation,
                    next_step, identity, logger_state=None, status='running'):
    assert all(parameter.device.type == 'cpu' for parameter in agent.parameters()), 'This exact-resume format is CPU-only'
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    replay = _replay_metadata(replay_buffer)
    state = {'format_version': 1, 'identity': identity, 'next_step': next_step,
             'status': status, 'agent': agent.state_dict(),
             'optimizer': agent.critic_optimizer.state_dict(),
             'lr_scheduler': agent.lr_scheduler.state_dict(), 'replay': replay,
             'environments': [snapshot_environment(env) for env in environments],
             'observation': np.asarray(observation).copy(),
             'logger': copy.deepcopy(logger_state), 'rng': _process_rng()}
    payload = io.BytesIO()
    torch.save(state, payload)
    temporary = path.with_name(path.name+'.tmp')
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED,
                             compresslevel=1, allowZip64=True) as archive:
            archive.writestr('state.pt', payload.getbuffer())
            _write_replay(archive, replay_buffer, replay)
        # Closing the ZIP completes the central directory before atomic replace.
        with temporary.open('rb') as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(path, *, agent, replay_buffer, environments, identity):
    with zipfile.ZipFile(path) as archive:
        state = torch.load(io.BytesIO(archive.read('state.pt')), map_location='cpu', weights_only=False)
        assert state['format_version'] == 1
        assert state['identity'] == identity, 'Training identity/configuration differs'
        assert len(state['environments']) == len(environments)
        _read_replay(archive, replay_buffer, state['replay'])
        agent.load_state_dict(state['agent'])
        agent.critic_optimizer.load_state_dict(state['optimizer'])
        agent.lr_scheduler.load_state_dict(state['lr_scheduler'])
        for env, saved in zip(environments, state['environments']):
            restore_environment(env, saved)
    # Construction, imports and wrapper restoration happen before restoring RNG.
    _restore_rng(state['rng'])
    return {'next_step': state['next_step'], 'status': state['status'],
            'observation': state['observation'], 'logger': state['logger']}
