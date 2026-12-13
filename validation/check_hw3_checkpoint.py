"""Independent exact-resume checks on actual Atari and original DQN updates.

Small replay/update counts here test checkpoint fidelity only, not the HW3 budget.
"""
import copy
import hashlib
import json
import random
import tempfile
import argparse
import io
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from agents.dqn_agent import DQNAgent
from infrastructure import dqn_checkpoint as checkpoint
from infrastructure import pytorch_util as ptu
from infrastructure.replay_buffer import MemoryEfficientReplayBuffer
from scripts.run_dqn import make_config
from scripts.run_dqn import run_training_loop
from infrastructure.log_utils import Logger

torch.set_num_threads(1)
ptu.init_gpu(use_gpu=False)
config = make_config('experiments/dqn/mspacman.yaml')
identity = {'config_sha256': hashlib.sha256(Path('experiments/dqn/mspacman.yaml').read_bytes()).hexdigest(),
            'seed': 1, 'total_steps': 1000000, 'fixture_scope': 'roundtrip only'}


def build():
    environments = [config['make_env'](eval=i != 0) for i in range(3)]
    for i, env in enumerate(environments):
        env.seed(1+i)
        env.action_space.seed(1+i)
        env.reset()
    agent = DQNAgent(environments[0].observation_space.shape, environments[0].action_space.n,
                     **config['agent_kwargs'])
    buffer = MemoryEfficientReplayBuffer(4, capacity=128)
    obs = np.asarray(environments[0].reset())
    buffer.on_reset(observation=obs[-1])
    return agent, buffer, environments, obs


def advance(agent, buffer, environments, obs, start, count):
    trace = []
    for step in range(start, start+count):
        action = agent.get_action(obs, epsilon=.35)
        following, reward, done, info = environments[0].step(action)
        following = np.asarray(following)
        buffer.insert(action=action, reward=reward, done=done and not info.get('TimeLimit.truncated', False),
                      next_observation=following[-1])
        if done:
            obs = np.asarray(environments[0].reset())
            buffer.on_reset(observation=obs[-1])
        else:
            obs = following
        batch = ptu.from_numpy(buffer.sample(4))
        metrics = agent.update(batch['observations'],batch['actions'],batch['rewards'],
                               batch['next_observations'],batch['dones'],step)
        trace.append({'action':action,'reward':reward,'done':done,'observation':obs.copy(),
                      'metrics':metrics,'python_rng_sample':random.random(),
                      'space_rng_sample':environments[0].action_space.sample()})
    return obs, trace


def assert_nested_equal(test, left, right):
    if isinstance(left, torch.Tensor):
        test.assertTrue(torch.equal(left, right))
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        test.assertEqual(left.keys(), right.keys())
        for key in left:assert_nested_equal(test,left[key],right[key])
    elif isinstance(left, (list,tuple)):
        test.assertEqual(len(left),len(right))
        for a,b in zip(left,right):assert_nested_equal(test,a,b)
    else:
        test.assertEqual(left,right)


class CheckpointChecks(unittest.TestCase):
    def setUp(self):
        random.seed(1);np.random.seed(1);torch.manual_seed(1)
        self.temporary=tempfile.TemporaryDirectory()
        self.path=Path(self.temporary.name)/'checkpoint.zip'
        self.agent,self.buffer,self.environments,self.obs=build()

    def tearDown(self):
        for env in self.environments:env.close()
        self.temporary.cleanup()

    def save(self,next_step=0):
        checkpoint.save_checkpoint(self.path,agent=self.agent,replay_buffer=self.buffer,
                                   environments=self.environments,observation=self.obs,
                                   next_step=next_step,identity=identity,
                                   logger_state={'header':['step','metric'],'rows':[{'step':0,'metric':2.5}]})

    def test_empty_transition_buffer_roundtrip(self):
        self.save()
        agent,buffer,environments,_=build()
        try:
            restored=checkpoint.load_checkpoint(self.path,agent=agent,replay_buffer=buffer,
                                                 environments=environments,identity=identity)
            self.assertEqual(buffer.size,0);self.assertEqual(buffer.framebuffer_idx,1)
            np.testing.assert_array_equal(buffer.framebuffer[0],self.buffer.framebuffer[0])
            np.testing.assert_array_equal(restored['observation'],self.obs)
            self.assertEqual(restored['logger']['rows'],[{'step':0,'metric':2.5}])
        finally:
            for env in environments:env.close()

    def test_uninterrupted_vs_restored_real_atari_updates_and_terminal_reset(self):
        self.obs,_=advance(self.agent,self.buffer,self.environments,self.obs,0,8)
        layer=self.environments[0]
        while 'env' in vars(layer):
            if '_elapsed_steps' in vars(layer):
                layer._elapsed_steps=layer._max_episode_steps-1
            layer=vars(layer)['env']
        self.save(next_step=8)
        _,expected=advance(self.agent,self.buffer,self.environments,self.obs,8,6)
        self.assertTrue(expected[0]['done'], 'Fixture must exercise terminal reset after restoration')
        expected_agent=copy.deepcopy(self.agent.state_dict())
        expected_optimizer=copy.deepcopy(self.agent.critic_optimizer.state_dict())
        expected_schedule=copy.deepcopy(self.agent.lr_scheduler.state_dict())
        agent,buffer,environments,_=build()
        try:
            restored=checkpoint.load_checkpoint(self.path,agent=agent,replay_buffer=buffer,
                                                 environments=environments,identity=identity)
            self.assertEqual(restored['next_step'],8)
            _,actual=advance(agent,buffer,environments,restored['observation'],8,6)
            assert_nested_equal(self,expected,actual)
            assert_nested_equal(self,expected_agent,agent.state_dict())
            assert_nested_equal(self,expected_optimizer,agent.critic_optimizer.state_dict())
            assert_nested_equal(self,expected_schedule,agent.lr_scheduler.state_dict())
            self.assertEqual(buffer.size,self.buffer.size)
            for name,metadata in checkpoint._replay_metadata(self.buffer)['arrays'].items():
                a=vars(self.buffer)[name];b=vars(buffer)[name]
                if tuple(metadata['saved_shape'])!=a.shape:
                    a=a[:metadata['saved_shape'][0]];b=b[:metadata['saved_shape'][0]]
                np.testing.assert_array_equal(a,b)
        finally:
            for env in environments:env.close()

    def test_failed_write_preserves_previous_checkpoint(self):
        self.save()
        original=self.path.read_bytes()
        with patch.object(checkpoint,'_write_replay',side_effect=RuntimeError('simulated write interruption')):
            with self.assertRaisesRegex(RuntimeError,'simulated'):
                self.save(next_step=4)
        self.assertEqual(self.path.read_bytes(),original)
        self.assertFalse(self.path.with_name(self.path.name+'.tmp').exists())

    def test_identity_mismatch_is_rejected(self):
        self.save()
        with self.assertRaisesRegex(AssertionError,'identity'):
            checkpoint.load_checkpoint(self.path,agent=self.agent,replay_buffer=self.buffer,
                                       environments=self.environments,identity={'wrong_config':True})

    def test_actual_training_loop_split_matches_uninterrupted(self):
        fixture=dict(config,total_steps=16,learning_starts=2,batch_size=2)
        original_make_env=fixture['make_env']
        def short_environment(**kwargs):
            env=original_make_env(**kwargs)
            layer=env
            while 'env' in vars(layer):
                if '_max_episode_steps' in vars(layer):layer._max_episode_steps=64
                layer=vars(layer)['env']
            return env
        fixture['make_env']=short_environment
        def execute(directory,segment=None,resume=False):
            directory.mkdir(exist_ok=True)
            args=argparse.Namespace(seed=1,no_gpu=True,which_gpu=0,log_interval=2,eval_interval=5,
                 num_eval_trajectories=1,num_render_trajectories=0,
                 config_file='experiments/dqn/mspacman.yaml',
                 checkpoint_file=str(directory/'checkpoint.zip'),checkpoint_interval=100,
                 resume=resume,segment_steps=segment,max_runtime_seconds=None)
            logger=Logger(str(directory/'log.csv'))
            try:
                with patch('infrastructure.log_utils.wandb.log'):
                    run_training_loop(fixture,logger,args)
            finally:
                logger.close()
            with zipfile.ZipFile(args.checkpoint_file) as archive:
                return torch.load(io.BytesIO(archive.read('state.pt')),weights_only=False)
        root=Path(self.temporary.name)
        expected=execute(root/'uninterrupted')
        partial=execute(root/'split',segment=8)
        self.assertEqual(partial['next_step'],8)
        self.assertEqual(partial['status'],'running')
        actual=execute(root/'split',resume=True)
        self.assertEqual(actual['next_step'],16)
        self.assertEqual(actual['status'],'completed')
        for name in ['agent','optimizer','lr_scheduler','rng','observation','logger','replay']:
            assert_nested_equal(self,expected[name],actual[name])


if __name__=='__main__':
    unittest.main(verbosity=2)
