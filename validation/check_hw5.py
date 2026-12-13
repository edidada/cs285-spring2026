"""Independent algorithm checks; not OGBench training acceptance."""
import unittest,math,tempfile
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
ptu.init_gpu(False)
def agent(kind):
    config={'sacbc':sacbc_config,'iql':iql_config,'fql':fql_config}[kind]('cube-single-play-singletask-task1-v0',hidden_size=8,num_layers=1,learning_rate=0.,alpha=2.)
    return {'sacbc':SACBCAgent,'iql':IQLAgent,'fql':FQLAgent}[kind]((3,),2,**config['agent_kwargs'])
def data():return torch.zeros(2,3),torch.zeros(2,2),torch.tensor([1.,2.]),torch.zeros(2,3),torch.tensor([False,True])
class Checks(unittest.TestCase):
    def setUp(self):torch.manual_seed(3)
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
