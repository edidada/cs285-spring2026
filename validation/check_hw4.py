"""Independent CPU checks. Synthetic/tiny-LM integration is not required 1.5B training."""
import unittest,math
from types import SimpleNamespace
import torch
from torch import nn
from hw4.models.logprobs import compute_per_token_logprobs,build_completion_mask,approx_kl_from_logprobs
from hw4.rollout.rollout_buffer import RolloutBatch,iter_minibatches
from hw4.rl.base import AlgoConfig
from hw4.rl.reinforce import Reinforce
from hw4.rl.grpo import GRPO
from hw4.train import compute_group_advantages,maybe_normalize_advantages
class TinyLM(nn.Module):
    def __init__(self):
        super().__init__();self.logits=nn.Parameter(torch.zeros(4));self.config=SimpleNamespace(use_cache=True)
    def forward(self,input_ids,attention_mask,use_cache=False):return SimpleNamespace(logits=self.logits.expand(*input_ids.shape,4))
def rollout(model):
    ids=torch.tensor([[0,1,1],[0,2,2]]);attention=torch.ones_like(ids);logp=compute_per_token_logprobs(model,ids,attention,enable_grad=False)
    return RolloutBatch(ids,attention,torch.ones(2,2),logp.clone(),logp.clone(),torch.tensor([1.,0.]),torch.tensor([1.,-1.]),['a','b'],['one','two'])
class Checks(unittest.TestCase):
    def setUp(self):torch.manual_seed(7)
    def test_next_token_alignment_and_grad_mode(self):
        class PositionLM(nn.Module):
            def __init__(self):super().__init__();self.values=nn.Parameter(torch.arange(24.).reshape(1,3,8)/7)
            def forward(self,**kw):return SimpleNamespace(logits=self.values)
        m=PositionLM();ids=torch.tensor([[1,5,2]]);mask=torch.ones_like(ids);value=compute_per_token_logprobs(m,ids,mask)
        expected=m.values.log_softmax(-1)[:,:-1].gather(-1,ids[:,1:,None]).squeeze(-1)
        torch.testing.assert_close(value,expected);(-value.mean()).backward();self.assertGreater(m.values.grad.abs().sum(),0)
        self.assertFalse(compute_per_token_logprobs(m,ids,mask,enable_grad=False).requires_grad)
    def test_completion_mask_includes_attended_eos(self):
        ids=torch.tensor([[0,1,2,3,0],[1,2,0,0,0]]);att=torch.tensor([[0,1,1,1,0],[1,1,1,0,0]])
        expected=torch.tensor([[0.,0.,1.,0.],[0.,0.,0.,0.]])
        torch.testing.assert_close(build_completion_mask(ids,att,3,0),expected)
        # EOS may equal PAD: attention, not token identity, selects real completion tokens.
        self.assertEqual(build_completion_mask(ids,att,2,0)[1,1],1)
    def test_sampled_kl_mask_and_stability(self):
        new=torch.tensor([[0.,0.,1e5]],requires_grad=True);ref=torch.tensor([[0.,math.log(2),-1e5]]);mask=torch.tensor([[1.,1.,0.]])
        kl=approx_kl_from_logprobs(new,ref,mask);self.assertAlmostEqual(kl.item(),(1-math.log(2))/2,places=6);kl.backward();self.assertEqual(new.grad[0,2],0)
        self.assertEqual(approx_kl_from_logprobs(new.detach(),ref,torch.zeros_like(mask)).item(),0)
    def test_minibatch_all_fields_and_shuffle(self):
        b=rollout(TinyLM());parts=list(iter_minibatches(b,1,False));self.assertEqual([p.task_names[0] for p in parts],['a','b']);self.assertEqual(parts[1].completion_texts,['two'])
        for i,p in enumerate(parts):
            for key,value in vars(b).items():
                if torch.is_tensor(value):torch.testing.assert_close(getattr(p,key),value[i:i+1])
        a=list(iter_minibatches(b,1,True,torch.Generator().manual_seed(8)));c=list(iter_minibatches(b,1,True,torch.Generator().manual_seed(8)));self.assertEqual([p.task_names for p in a],[p.task_names for p in c])
        self.assertEqual(len(list(iter_minibatches(b,3,False))),1)
    def test_group_population_normalization(self):
        r=torch.tensor([1.,3.,10.,10.,2.,6.]);a=compute_group_advantages(r,2);torch.testing.assert_close(a,torch.tensor([-1.,1.,0.,0.,-1.,1.]),atol=2e-6,rtol=0)
        torch.testing.assert_close(compute_group_advantages(r,1),torch.zeros_like(r))
        with self.assertRaises(ValueError):compute_group_advantages(r,4)
        self.assertIs(maybe_normalize_advantages(r,False),r)
        z=maybe_normalize_advantages(r,True);self.assertAlmostEqual(z.mean().item(),0,places=6);self.assertAlmostEqual(z.std(unbiased=False).item(),1,places=5)
    def test_reinforce_direction_and_accumulation(self):
        a=TinyLM();b=TinyLM();batch=rollout(a);batch.old_logprobs.fill_(999)
        for model,mb,accum in [(a,2,1),(b,1,2)]:
            stats=Reinforce(AlgoConfig(minibatch_size=mb,kl_coef=0,max_grad_norm=100)).update(model,torch.optim.SGD(model.parameters(),lr=.1),batch,accum)
            self.assertEqual(stats['train/count_optimizer_steps_per_training_iteration'],1)
        torch.testing.assert_close(a.logits,b.logits);self.assertGreater(a.logits[1],a.logits[2])
    def test_grpo_signed_clipping_and_epochs(self):
        m=TinyLM();b=rollout(m);b.old_logprobs=b.old_logprobs-torch.tensor([[math.log(1.5)],[math.log(.5)]])
        cfg=AlgoConfig(minibatch_size=2,clip_eps=.2,kl_coef=0,ppo_epochs=2);s=GRPO(cfg).update(m,torch.optim.SGD(m.parameters(),lr=0),b)
        self.assertAlmostEqual(s['train/policy_loss_with_kl_penalty_mean_over_minibatches'],-.2,places=6)
        self.assertEqual(s['train/fraction_of_completion_tokens_where_ppo_ratio_was_clipped_mean_over_minibatches'],1)
        self.assertEqual(s['train/count_optimizer_steps_per_training_iteration'],2)
    def test_empty_mask_and_nonfinite_skip(self):
        for cls in [Reinforce,GRPO]:
            m=TinyLM();b=rollout(m);b.completion_mask.zero_();s=cls(AlgoConfig()).update(m,torch.optim.SGD(m.parameters(),lr=.1),b)
            self.assertEqual(s['train/count_optimizer_steps_per_training_iteration'],0);self.assertGreater(s['train/count_minibatches_skipped_because_completion_mask_had_no_tokens'],0)
            b.completion_mask.fill_(1)
            with torch.no_grad():m.logits.fill_(float('nan'))
            s=cls(AlgoConfig()).update(m,torch.optim.SGD(m.parameters(),lr=.1),b);self.assertGreater(s['train/count_update_attempts_skipped_due_to_nonfinite_loss_or_gradients'],0)
    def test_real_hf_lora_sampler_and_updates(self):
        from transformers import GPT2Config,GPT2LMHeadModel
        from peft import get_peft_model,LoraConfig,TaskType
        from hw4.rollout.hf_sampler import HFSampler,SamplingConfig
        model=get_peft_model(GPT2LMHeadModel(GPT2Config(vocab_size=16,n_positions=16,n_embd=16,n_layer=1,n_head=2,bos_token_id=1,eos_token_id=15,pad_token_id=0,resid_pdrop=0,embd_pdrop=0,attn_pdrop=0)),LoraConfig(task_type=TaskType.CAUSAL_LM,r=2,lora_alpha=4,target_modules=['c_attn']))
        class FixtureTokenizer:
            pad_token_id=0;eos_token_id=15
            def apply_chat_template(self,messages,**kw):return torch.tensor([[1,2,3]])
            def decode(self,row,**kw):return ' '.join(str(x) for x in row.tolist())
        original={n:p.clone() for n,p in model.named_parameters() if not p.requires_grad}
        sampled=HFSampler(FixtureTokenizer(),torch.device('cpu')).rollout(model,[[{'role':'user','content':'fixture'}]],['fixture'],[{}],2,SamplingConfig(min_new_tokens=2,max_new_tokens=2,top_k=4))
        self.assertEqual(sampled.input_ids.shape,(2,5));self.assertFalse(sampled.old_logprobs.requires_grad)
        batch=RolloutBatch(sampled.input_ids,sampled.attention_mask,sampled.completion_mask,sampled.old_logprobs,sampled.ref_logprobs,torch.tensor([1.,0.]),torch.tensor([1.,-1.]))
        for cls in [Reinforce,GRPO]:
            stats=cls(AlgoConfig(minibatch_size=2,ppo_epochs=2)).update(model,torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001),batch)
            self.assertTrue(all(math.isfinite(v) for v in stats.values()));self.assertGreater(stats['train/count_optimizer_steps_per_training_iteration'],0)
        for n,p in model.named_parameters():
            if n in original:torch.testing.assert_close(p,original[n],rtol=0,atol=0)
    def test_original_format_reward(self):
        from hw4.tasks.format_copy import FormatCopyTask
        from hw4.tasks.base import TaskExample
        task=FormatCopyTask();e=TaskExample(meta={'target':42},messages=[],task_name='format_copy')
        self.assertAlmostEqual(task.reward(e,'<answer>42</answer>')[0],1.3)
        self.assertLess(task.reward(e,'<answer>41</answer>')[0],1.)
if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    raise SystemExit(0 if result.wasSuccessful() else 1)
