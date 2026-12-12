"""Independent checks, not an official course grader. Execute remotely via uv."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from hw1_imitation.model import MSEPolicy, FlowMatchingPolicy, build_policy
from hw1_imitation.data import Normalizer, build_valid_indices, PushtChunkDataset
from hw1_imitation import train

class ConstantField(nn.Module):
    def __init__(self, action_dim, value):
        super().__init__(); self.action_dim=action_dim; self.value=value; self.inputs=[]
    def forward(self, x):
        self.inputs.append(x.detach().clone())
        return x.new_full((x.shape[0],self.action_dim),self.value)

class Policies(unittest.TestCase):
    def setUp(self): torch.manual_seed(7)
    def test_shapes_and_gradients(self):
        for kind in ['mse','flow']:
            for chunk in [1,4]:
                model=build_policy(kind,state_dim=5,action_dim=2,chunk_size=chunk,hidden_dims=(16,12))
                state=torch.randn(3,5); target=torch.randn(3,chunk,2)
                loss=model.compute_loss(state,target)
                self.assertEqual(loss.ndim,0);self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for p in model.parameters(): self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all())
                self.assertEqual(tuple(model.sample_actions(state).shape),(3,chunk,2))
    def test_mse_loss_exact_sum_then_batch_mean(self):
        model=MSEPolicy(5,2,3,hidden_dims=());model.network=ConstantField(6,2.)
        target=torch.arange(12,dtype=torch.float32).reshape(2,3,2)
        expected=((target.numpy()-2)**2).reshape(2,-1).sum(1).mean()
        self.assertAlmostEqual(model.compute_loss(torch.zeros(2,5),target).item(),float(expected))
    def test_flow_interpolation_target_and_conditioning(self):
        model=FlowMatchingPolicy(5,2,3,hidden_dims=());field=ConstantField(6,0.);model.network=field
        states=torch.arange(10,dtype=torch.float32).reshape(2,5)
        target=torch.arange(12,dtype=torch.float32).reshape(2,3,2)
        noise=torch.full((2,6),-1.);time=torch.tensor([[.25],[.75]])
        with patch('torch.randn_like',return_value=noise),patch('torch.rand',return_value=time):loss=model.compute_loss(states,target)
        torch.testing.assert_close(field.inputs[0][:,:5],states)
        torch.testing.assert_close(field.inputs[0][:,5:11],time*target.flatten(1)+(1-time)*noise)
        torch.testing.assert_close(field.inputs[0][:,-1:],time)
        self.assertAlmostEqual(loss.item(),float(((target.numpy().reshape(2,-1)+1)**2).sum(1).mean()))
    def test_euler_integration(self):
        for steps in [1,2,10,25]:
            model=FlowMatchingPolicy(5,2,3,hidden_dims=());field=ConstantField(6,3.);model.network=field
            with patch('torch.randn',return_value=torch.full((2,6),-1.)):result=model.sample_actions(torch.zeros(2,5),num_steps=steps)
            torch.testing.assert_close(result,torch.full((2,3,2),2.))
            np.testing.assert_allclose([x[0,-1].item() for x in field.inputs],np.arange(steps)/steps,atol=1e-7)
        with self.assertRaises(ValueError):model.sample_actions(torch.zeros(2,5),num_steps=0)
    def test_small_batch_overfit(self):
        state=torch.randn(24,5);target=(state[:,:2]*.5).unsqueeze(1).expand(-1,3,-1)
        model=MSEPolicy(5,2,3,hidden_dims=(32,32));optimizer=torch.optim.Adam(model.parameters(),lr=.01)
        before=model.compute_loss(state,target).item()
        for _ in range(250):
            optimizer.zero_grad();loss=model.compute_loss(state,target);loss.backward();optimizer.step()
        self.assertLess(model.compute_loss(state,target).item(),before*.01)
    def test_episode_boundaries_and_normalization(self):
        np.testing.assert_array_equal(build_valid_indices(np.array([3,8]),3),[0,3,4,5])
        states=np.arange(40,dtype=np.float32).reshape(8,5);actions=np.arange(16,dtype=np.float32).reshape(8,2)
        normalizer=Normalizer.from_data(states,actions)
        np.testing.assert_allclose(normalizer.denormalize_action(normalizer.normalize_action(actions)),actions,atol=1e-6)
        dataset=PushtChunkDataset(states,actions,np.array([3,8]),3,normalizer)
        _,chunk=dataset[1]
        np.testing.assert_allclose(chunk.numpy(),normalizer.normalize_action(actions[3:6]))
        self.assertTrue(np.isfinite(Normalizer.from_data(np.ones((3,5)),np.ones((3,2))).state_std).all())
    def test_real_training_loop_control_flow(self):
        states=np.random.default_rng(5).normal(size=(32,5)).astype(np.float32)
        actions=states[:,:2].copy();evaluations=[];logs=[]
        class FakeLogger:
            def __init__(self,path):self.dumped=False
            def log(self,row,step):logs.append((step,row))
            def dump_for_grading(self):self.dumped=True
        logger=FakeLogger(None)
        def evaluate(model,*args):
            evaluations.append(args[-2]);model.eval()
        with patch.object(train,'download_pusht',return_value=Path('fixture')),patch.object(train,'load_pusht_zarr',return_value=(states,actions,np.array([16,32]))),patch.object(train.wandb,'init'),patch.object(train,'Logger',return_value=logger),patch.object(train,'evaluate_policy',side_effect=evaluate):
            train.run_training(train.TrainConfig(chunk_size=4,batch_size=4,num_epochs=2,eval_interval=5,log_interval=2,hidden_dims=(8,)))
        self.assertEqual(evaluations,[5,10,12]);self.assertTrue(logger.dumped)
        self.assertIn('eval/mean_reward',logs[0][1])

if __name__=='__main__':unittest.main(verbosity=2)
