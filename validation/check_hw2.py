"""Independent HW2 numerical/runtime checks, not an official grader."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import gym
from agents.pg_agent import PGAgent
from networks.policies import MLPPolicyPG
from networks.critics import ValueCritic
from infrastructure import pytorch_util as ptu,utils

def agent(**overrides):
    args=dict(ob_dim=1,ac_dim=2,discrete=True,n_layers=1,layer_size=8,gamma=.5,learning_rate=.01,use_baseline=False,use_reward_to_go=True,baseline_learning_rate=.01,baseline_gradient_steps=3,gae_lambda=None,normalize_advantages=False)
    args.update(overrides);return PGAgent(**args)
class Values(nn.Module):
    def forward(self,obs):return obs[:,0]
class PolicyGradients(unittest.TestCase):
    def setUp(self):ptu.init_gpu(False);torch.manual_seed(8);np.random.seed(8)
    def test_return_estimators(self):
        a=agent()
        np.testing.assert_allclose(a._discounted_return([1,2,3]),[2.75]*3)
        np.testing.assert_allclose(a._discounted_reward_to_go([1,2,3]),[2.75,3.5,3])
        for gamma in [0.,.99,1.]:
            a.gamma=gamma;r=np.arange(1,8)
            expected=[sum(gamma**(j-i)*r[j] for j in range(i,len(r))) for i in range(len(r))]
            np.testing.assert_allclose(a._discounted_reward_to_go(r),expected)
        self.assertEqual([len(x) for x in a._calculate_q_vals([np.ones(2),np.ones(3)])],[2,3])
    def test_gae_and_episode_boundaries(self):
        a=agent(use_baseline=True,gamma=.9);a.critic=Values()
        obs=np.arange(1,5,dtype=np.float32)[:,None];rewards=np.array([2,3,4,5]);terminals=np.array([0,1,0,1]);q=np.array([4.7,3,8.5,5])
        for lam,expected in [(0,[2.8,1,4.6,1]),(.5,[3.25,1,5.05,1]),(1,[3.7,1,5.5,1])]:
            a.gae_lambda=lam
            np.testing.assert_allclose(a._estimate_advantage(obs,rewards,q,terminals),expected)
        a.gae_lambda=None
        np.testing.assert_allclose(a._estimate_advantage(obs,rewards,q,terminals),q-obs[:,0])
    def test_normalization(self):
        a=agent(normalize_advantages=True)
        out=a._estimate_advantage(np.ones((3,1)),np.zeros(3),np.array([1.,2.,3.]),np.ones(3))
        self.assertAlmostEqual(out.mean(),0.);self.assertAlmostEqual(out.std(),1.,places=6)
        np.testing.assert_array_equal(a._estimate_advantage(np.ones((3,1)),np.zeros(3),np.ones(3),np.ones(3)),0.)
    def test_discrete_actor_improves_selected_action(self):
        policy=MLPPolicyPG(2,1,True,1,8,.01);obs=np.zeros((8,1),np.float32)
        before=policy(ptu.from_numpy(obs)).probs[:,1].mean().item()
        info=policy.update(obs,np.ones(8),np.ones(8))
        self.assertTrue(np.isfinite(info['Actor Loss']))
        self.assertGreater(policy(ptu.from_numpy(obs)).probs[:,1].mean().item(),before)
        self.assertEqual(np.asarray(policy.get_action(obs[0])).shape,())
    def test_continuous_joint_probability_and_gradients(self):
        policy=MLPPolicyPG(3,2,False,1,8,.01);obs=torch.randn(4,2);actions=torch.randn(4,3)
        expected=torch.distributions.Normal(policy.mean_net(obs),policy.logstd.exp()).log_prob(actions).sum(-1)
        torch.testing.assert_close(policy(obs).log_prob(actions),expected)
        info=policy.update(obs.numpy(),actions.numpy(),np.arange(4,dtype=np.float32))
        self.assertTrue(np.isfinite(info['Actor Loss']));self.assertTrue(torch.isfinite(policy.logstd.grad).all())
        self.assertEqual(policy.get_action(np.zeros(2,dtype=np.float32)).shape,(3,))
    def test_critic_shape_and_fitting(self):
        critic=ValueCritic(1,1,16,.02);obs=np.linspace(-1,1,20,dtype=np.float32)[:,None];targets=obs[:,0]*2
        before=((ptu.to_numpy(critic(ptu.from_numpy(obs)))-targets)**2).mean()
        for _ in range(150):info=critic.update(obs,targets)
        self.assertLess(info['Baseline Loss'],before*.02)
        self.assertEqual(critic(torch.zeros(1,1)).shape,(1,))
    def test_flatten_and_baseline_steps(self):
        a=agent(use_baseline=True,gae_lambda=.95,normalize_advantages=True)
        obs=[np.ones((2,1),np.float32),np.zeros((3,1),np.float32)]
        with patch.object(a.critic,'update',wraps=a.critic.update) as update:
            info=a.update(obs,[np.zeros(2),np.ones(3)],[np.ones(2),np.ones(3)],[np.array([0,1]),np.array([0,0,1])])
        self.assertEqual(update.call_count,3);self.assertTrue(all(np.isfinite(v) for v in info.values()))
    def test_rollout_stops_and_records_latest_observation(self):
        class Env:
            def reset(self):self.t=0;return np.array([0.],dtype=np.float32)
            def step(self,action):
                self.t+=1;return np.array([self.t],dtype=np.float32),float(action[0]),self.t==5,{}
        class Policy:
            def get_action(self,obs):return obs.copy()
        for length,expected in [(3,3),(10,5)]:
            path=utils.sample_trajectory(Env(),Policy(),length)
            self.assertEqual(len(path['reward']),expected)
            np.testing.assert_array_equal(path['action'][:,0],np.arange(expected))
            np.testing.assert_array_equal(path['terminal'],[0]*(expected-1)+[1])
        paths,steps=utils.sample_trajectories(Env(),Policy(),8,3)
        self.assertEqual(steps,9);self.assertEqual(len(paths),3)
    def test_offline_logging_startup(self):
        import tempfile
        from pathlib import Path
        import wandb
        from infrastructure.log_utils import setup_wandb,Logger
        setup_wandb(project='cs285-hw2-independent-check',name='offline-startup',mode='offline')
        with tempfile.TemporaryDirectory() as directory:
            logger=Logger(str(Path(directory)/'log.csv'))
            logger.log({'test_metric':1.},0);logger.close()
            self.assertIn('test_metric',(Path(directory)/'log.csv').read_text())
        wandb.finish()
    def test_cartpole_environment_integration(self):
        env=gym.make('CartPole-v0');policy=MLPPolicyPG(2,4,True,1,8,.01)
        path=utils.sample_trajectory(env,policy,10);env.close()
        self.assertEqual(path['observation'].shape[1],4)
        self.assertEqual(path['terminal'][-1],1.)
        self.assertTrue(np.isfinite(path['reward']).all())

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PolicyGradients))
    raise SystemExit(0 if result.wasSuccessful() else 1)
