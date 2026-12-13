"""Independent algorithm checks; not OGBench training acceptance."""
import unittest,math,tempfile
import argparse,csv
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from infrastructure import pytorch_util as ptu
from configs.sacbc_config import sacbc_config
from configs.iql_config import iql_config
from configs.fql_config import fql_config
from agents.sacbc_agent import SACBCAgent
from agents.iql_agent import IQLAgent
from agents.fql_agent import FQLAgent
from infrastructure.log_utils import Logger
from scripts.run import run_training_loop
ptu.init_gpu(False)
def agent(kind):
    config={'sacbc':sacbc_config,'iql':iql_config,'fql':fql_config}[kind]('cube-single-play-singletask-task1-v0',hidden_size=8,num_layers=1,learning_rate=0.,alpha=2.)
    return {'sacbc':SACBCAgent,'iql':IQLAgent,'fql':FQLAgent}[kind]((3,),2,**config['agent_kwargs'])
def data():return torch.zeros(2,3),torch.zeros(2,2),torch.tensor([1.,2.]),torch.zeros(2,3),torch.tensor([False,True])
class Checks(unittest.TestCase):
    def setUp(self):torch.manual_seed(3)
    def test_real_offline_loop_segment_resume_matches_uninterrupted_updates(self):
        class Dataset:
            def sample(self,count):
                observations=np.random.normal(size=(count,3)).astype(np.float32)
                actions=np.random.uniform(-1,1,size=(count,2)).astype(np.float32)
                return dict(observations=observations,actions=actions,rewards=np.ones(count,dtype=np.float32),
                            next_observations=observations*.5,dones=np.zeros(count,dtype=np.float32))
        config=fql_config('cube-single-play-singletask-task1-v0',hidden_size=8,num_layers=1,learning_rate=.001,alpha=2.)
        config.update(training_steps=16,batch_size=2,
                      make_env_and_dataset=lambda:(SimpleNamespace(spec=SimpleNamespace(max_episode_steps=1)),Dataset()))
        def execute(directory,segment_steps):
            args=argparse.Namespace(seed=0,no_gpu=True,which_gpu=0,save_dir=str(directory),
                num_eval_trajectories=2,log_interval=4,eval_interval=8,segment_steps=segment_steps,max_runtime_seconds=0)
            train_logger=Logger(str(directory/'train.csv'));eval_logger=Logger(str(directory/'eval.csv'))
            with patch('infrastructure.log_utils.wandb.log'),patch('scripts.run.utils.sample_n_trajectories',
                    return_value=[{'episode_statistics':{'s':1.0}},{'episode_statistics':{'s':0.0}}]):
                run_training_loop(config,train_logger,eval_logger,args)
            train_logger.close();eval_logger.close()
            return torch.load(directory/'checkpoint.pt',map_location='cpu',weights_only=False)
        with tempfile.TemporaryDirectory() as temporary:
            full=Path(temporary)/'full';split=Path(temporary)/'split';full.mkdir();split.mkdir()
            uninterrupted=execute(full,0)
            partial=execute(split,7)
            self.assertEqual((partial['status'],partial['next_step']),('running',7))
            self.assertFalse((split/'flags.json').exists())
            resumed=execute(split,0)
            self.assertEqual((resumed['status'],resumed['next_step']),('completed',17))
            def compare(before,after):
                if torch.is_tensor(before):torch.testing.assert_close(before,after,rtol=0,atol=0)
                elif isinstance(before,np.ndarray):np.testing.assert_array_equal(before,after)
                elif isinstance(before,dict):
                    self.assertEqual(before.keys(),after.keys())
                    for key in before:compare(before[key],after[key])
                elif isinstance(before,(tuple,list)):
                    self.assertEqual(len(before),len(after))
                    for original,restored in zip(before,after):compare(original,restored)
                else:self.assertEqual(before,after)
            compare(uninterrupted,resumed)
            for name in ['train.csv','eval.csv']:
                full_rows=list(csv.DictReader((full/name).open()))
                split_rows=list(csv.DictReader((split/name).open()))
                self.assertEqual(full_rows,split_rows)
    def test_resume_discards_metrics_beyond_checkpoint_and_preserves_raw_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'train.csv'
            original=b'value,step\n1,0\n2,10\n30,20\n40,30\n'
            path.write_bytes(original)
            logger=Logger(str(path))
            logger.restore_checkpoint_prefix(21)
            self.assertEqual(Path(str(path)+'.before-checkpoint-21.csv').read_bytes(),original)
            with patch('infrastructure.log_utils.wandb.log'):
                logger.log({'value':300},step=30)
            logger.close()
            restored=Logger(str(path))
            self.assertEqual([row['step'] for row in restored.rows],[0,10,20,30])
            self.assertEqual([row['value'] for row in restored.rows],[1,2,30,300])
            unchanged=path.read_bytes()
            restored.restore_checkpoint_prefix(31)
            self.assertEqual(path.read_bytes(),unchanged)
    def test_expectile_exact(self):
        torch.testing.assert_close(IQLAgent.iql_expectile_loss(torch.tensor([-2.,2.]),.9),torch.tensor([.4,3.6]))
    def test_all_bellman_targets_and_terminal_mask(self):
        for kind in ['sacbc','iql','fql']:
            a=agent(kind)
            with torch.no_grad():
                for p in a.critic.parameters():p.zero_()
                for p in a.target_critic.parameters():p.zero_()
                for i,m in enumerate(a.target_critic.net.mlps):m[-2].bias.fill_(2+2*i)
                if kind=='iql':
                    for p in a.value.parameters():p.zero_()
                    a.value.net[-2].bias.fill_(3)
            result=a.update_q(*data());expected=(1+.99*3)**2+4
            self.assertAlmostEqual(result['q_loss'].item(),expected,places=4)
            self.assertTrue(all(p.grad is None for p in a.target_critic.parameters()))
    def test_polyak_all_algorithms(self):
        for kind in ['sacbc','iql','fql']:
            a=agent(kind);before=[p.clone() for p in a.target_critic.parameters()]
            with torch.no_grad():
                for p in a.critic.parameters():p.add_(2)
            a.update_target_critic()
            for b,p in zip(before,a.target_critic.parameters()):torch.testing.assert_close(p,b+2*a.target_update_rate)
    def test_flow_euler_time_and_noise(self):
        a=agent('fql');times=[]
        class Constant(nn.Module):
            def forward(self,obs,action,time):times.append(time[0,0].item());return torch.ones_like(action)*.2
        a.bc_actor=Constant();noise=torch.zeros(2,2)
        torch.testing.assert_close(a.get_bc_action(torch.zeros(2,3),noise),torch.full((2,2),.2))
        self.assertEqual(len(times),10);self.assertAlmostEqual(times[-1],.9,places=6)
    def test_flow_matching_exact(self):
        a=agent('fql')
        with torch.no_grad():
            for p in a.bc_actor.parameters():p.zero_()
        with patch('torch.randn_like',side_effect=lambda x:torch.zeros_like(x)),patch('torch.rand',side_effect=lambda shape,**kw:torch.full(shape,.5,**kw)):
            self.assertAlmostEqual(a.update_bc_actor(torch.zeros(2,3),torch.ones(2,2))['loss'].item(),1.)
    def test_iql_weight_clipping(self):
        a=agent('iql')
        with torch.no_grad():
            for p in a.critic.parameters():p.zero_()
            for m in a.critic.net.mlps:m[-2].bias.fill_(1000)
            for p in a.value.parameters():p.zero_()
        obs=torch.zeros(2,3);actions=torch.zeros(2,2);expected=-(100*a.actor(obs).log_prob(actions)).mean()
        torch.testing.assert_close(a.update_actor(obs,actions)['actor_loss'],expected,atol=.001,rtol=1e-5)
    def test_fql_distillation_unclipped_and_teacher_frozen(self):
        a=agent('fql')
        with torch.no_grad():
            for p in a.onestep_actor.parameters():p.zero_()
            a.onestep_actor.net[-2].bias.fill_(2)
            for p in a.critic.parameters():p.zero_()
        with patch.object(a,'get_bc_action',return_value=torch.zeros(2,2)):
            stats=a.update_onestep_actor(torch.zeros(2,3),torch.zeros(2,2))
        self.assertAlmostEqual(stats['distill_loss'].item(),8)
        self.assertTrue(all(p.grad is None for p in a.bc_actor.parameters()))
    def test_all_updates_and_evaluation_bounds(self):
        for kind in ['sacbc','iql','fql']:
            a=agent(kind);stats=a.update(*data(),step=1)
            self.assertTrue(all(math.isfinite(v) for v in stats.values()))
            action=a.get_action(np.zeros(3,dtype=np.float32));self.assertEqual(action.shape,(2,));self.assertTrue((abs(action)<=1).all())
if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    raise SystemExit(0 if result.wasSuccessful() else 1)
