"""Independent numerical/integration checks, not an official grader or reward evidence."""
import unittest, tempfile, argparse, math
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from agents.dqn_agent import DQNAgent
from agents.sac_agent import SoftActorCritic
from configs.sac_config import sac_config
from infrastructure import pytorch_util as ptu
ptu.init_gpu(False)

def dqn(double=False,lr=0.):
    return DQNAgent((2,),2,lambda shape,n:nn.Linear(2,n),lambda p:torch.optim.SGD(p,lr=lr),lambda o:torch.optim.lr_scheduler.ConstantLR(o,factor=1.),.9,3,use_double_q=double)
def sac(**kwargs):
    cfg=sac_config('InvertedPendulum-v4',hidden_size=8,num_layers=1,use_soft_target_update=True,soft_target_update_rate=.25,**kwargs)
    return SoftActorCritic((4,),1,**cfg['agent_kwargs'])
def batch():
    return torch.zeros(2,4),torch.zeros(2,1),torch.tensor([1.,2.]),torch.zeros(2,4),torch.tensor([False,True])
class Checks(unittest.TestCase):
    def setUp(self):torch.manual_seed(42);np.random.seed(42)
    def test_double_target_and_terminal(self):
        for double,expected in [(False,7.3),(True,3.7)]:
            a=dqn(double)
            with torch.no_grad():
                a.critic.weight.zero_();a.critic.bias.copy_(torch.tensor([5.,1.]));a.target_critic.weight.zero_();a.target_critic.bias.copy_(torch.tensor([3.,7.]))
            stats=a.update_critic(torch.zeros(2,2),torch.tensor([0,1]),torch.tensor([1.,2.]),torch.zeros(2,2),torch.tensor([False,True]))
            self.assertAlmostEqual(stats['target_values'],(expected+2)/2,places=5)
            self.assertTrue(all(p.grad is None for p in a.target_critic.parameters()))
    def test_epsilon_greedy(self):
        a=dqn()
        with torch.no_grad():a.critic.weight.zero_();a.critic.bias.copy_(torch.tensor([0.,2.]))
        self.assertEqual(a.get_action(np.zeros(2,dtype=np.float32)),1)
        samples=[a.get_action(np.zeros(2,dtype=np.float32),1.) for _ in range(100)]
        self.assertEqual(set(samples),{0,1})
    def test_dqn_target_period_and_fit(self):
        a=dqn(lr=.1);target=[p.clone() for p in a.target_critic.parameters()]
        data=(torch.ones(2,2),torch.zeros(2,dtype=torch.long),torch.ones(2)*10,torch.zeros(2,2),torch.ones(2,dtype=torch.bool))
        a.update(*data,step=1)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(target,a.target_critic.parameters())))
        a.update(*data,step=3)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a.critic.parameters(),a.target_critic.parameters())))
    def test_sac_target_mask(self):
        a=sac(use_entropy_bonus=False)
        with torch.no_grad():
            for p in a.critics.parameters():p.zero_()
            for p in a.target_critics.parameters():p.zero_()
            a.target_critics[0].net[-2].bias.fill_(3.)
        stats=a.update_critic(*batch())
        self.assertAlmostEqual(stats['target_values'],(1+.99*3+2)/2,places=5)
        self.assertAlmostEqual(stats['critic_loss'],((1+.99*3)**2+4)/2,places=5)
        self.assertTrue(all(p.grad is None for p in a.target_critics.parameters()))
    def test_clipped_backup_and_polyak(self):
        a=sac(num_critic_networks=2,target_critic_backup_type='min')
        torch.testing.assert_close(a.q_backup_strategy(torch.tensor([[2.,5.],[4.,1.]])),torch.tensor([[2.,1.],[2.,1.]]))
        before=[p.clone() for p in a.target_critics.parameters()]
        with torch.no_grad():
            for p in a.critics.parameters():p.add_(4.)
        a.soft_update_target_critic(.25)
        for old,new in zip(before,a.target_critics.parameters()):torch.testing.assert_close(new,old+1.)
    def test_entropy_and_reparam_gradient(self):
        a=sac();obs=torch.ones(8,4)
        dist=a.actor(obs);entropy=a.entropy(dist);self.assertEqual(entropy.shape,(8,));self.assertTrue(torch.isfinite(entropy).all())
        class ActionCritic(nn.Module):
            def forward(self,obs,action):return action.sum(-1)
        a.critics=nn.ModuleList([ActionCritic()]);loss,_,_=a.actor_loss_reparametrize(obs);loss.backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in a.actor.parameters() if p.grad is not None),0)
    def test_temperature_dual_direction(self):
        a=sac(auto_tune_temperature=True,temperature=.1)
        before=a.get_temperature();lp=torch.ones(8)*2;lp.requires_grad_();a.update_alpha(lp)
        self.assertGreater(a.get_temperature(),before);self.assertIsNone(lp.grad)
        b=sac(auto_tune_temperature=True,temperature=.1);before=b.get_temperature();b.update_alpha(torch.ones(8)*-2)
        self.assertLess(b.get_temperature(),before)
    def test_multiple_updates_and_finite_metrics(self):
        a=sac(auto_tune_temperature=True,num_critic_updates=3)
        with patch.object(a,'update_critic',wraps=a.update_critic) as fn:
            stats=a.update(*batch(),step=2);self.assertEqual(fn.call_count,3)
        self.assertTrue(all(math.isfinite(v) for v in stats.values()));self.assertNotIn('log_prob',stats)
    def test_real_training_loops_and_logger(self):
        import wandb
        from scripts import run_dqn,run_sac
        from infrastructure.log_utils import setup_wandb,Logger
        from configs.dqn_config import basic_dqn_config
        args=argparse.Namespace(seed=1,no_gpu=True,which_gpu=0,log_interval=2,eval_interval=5,num_eval_trajectories=1,num_render_trajectories=0)
        with tempfile.TemporaryDirectory() as temp:
            for name,module,cfg in [('dqn',run_dqn,basic_dqn_config('CartPole-v1',total_steps=12,learning_starts=2,batch_size=2)),('sac',run_sac,sac_config('InvertedPendulum-v4',hidden_size=8,num_layers=1,total_steps=12,random_steps=2,training_starts=2,batch_size=2,use_soft_target_update=True,soft_target_update_rate=.1))]:
                setup_wandb(project='hw3-independent-checks',mode='offline');folder=Path(temp)/name;folder.mkdir();log=Logger(str(folder/'log.csv'))
                module.run_training_loop(cfg,log,args);log.close();wandb.finish()
                self.assertTrue((folder/'agent.pt').is_file());self.assertIn('Eval_AverageReturn',(folder/'log.csv').read_text())
if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    raise SystemExit(0 if result.wasSuccessful() else 1)
