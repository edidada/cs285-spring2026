"""Verify the actual complete checkpoint and original Pacman budget/configuration."""
import argparse,csv,hashlib,io,json,zipfile
from pathlib import Path
import torch
import yaml

parser=argparse.ArgumentParser()
parser.add_argument('--segment',required=True)
parser.add_argument('--require_completed',action='store_true')
parser.add_argument('--expected_next_step',type=int)
args=parser.parse_args()

def file_sha256(path):
    """Bounded-memory hashing supported by the original Python 3.10 runtime."""
    digest=hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()

root=Path('pacman-state');path=root/'training-checkpoint.zip'
with zipfile.ZipFile(path) as archive:
    assert archive.testzip() is None
    state=torch.load(io.BytesIO(archive.read('state.pt')),map_location='cpu',weights_only=False)
    assert 'replay/framebuffer.npy' in archive.namelist()
    assert state['replay']['scalars']['max_size']==1000000
    assert len(state['environments'])==3
config_path=Path('experiments/dqn/mspacman.yaml')
config=yaml.safe_load(config_path.read_text())
assert config['total_steps']==1000000 and config['batch_size']==32
assert config['use_double_q'] and config['target_update_period']==2000
assert state['identity']['config_sha256']==hashlib.sha256(config_path.read_bytes()).hexdigest()
assert state['identity']['total_steps']==1000000
assert state['identity']['seed']==1 and state['identity']['num_eval_trajectories']==10
assert 0 < state['next_step'] <= 1000000
if args.expected_next_step is not None:
    assert state['next_step']==args.expected_next_step,state['next_step']
assert (state['status']=='completed')==(state['next_step']==1000000)
exported=torch.load(root/'experiment/agent.pt',map_location='cpu',weights_only=True)
assert all(torch.equal(value,exported[key]) for key,value in state['agent'].items())
rows=list(csv.DictReader((root/'experiment/log.csv').open()))
evaluation=[row for row in rows if row.get('Eval_AverageReturn')]
assert evaluation and max(int(row['step']) for row in rows)<state['next_step']
summary=dict(segment=args.segment,next_step=state['next_step'],checkpoint_status=state['status'],
             original_total_steps=1000000,replay_capacity=1000000,
             checkpoint_sha256=file_sha256(path),
             checkpoint_bytes=path.stat().st_size,all_checkpoint_crc_pass=True,
             complete_state_fields=sorted(state.keys()),
             maximum_eval_return=max(float(row['Eval_AverageReturn']) for row in evaluation),
             final_eval_return=float(evaluation[-1]['Eval_AverageReturn']),
             evaluation_episodes=10,reward_threshold=1500,formal_submission=False)
(root/('segment-'+args.segment+'-audit.json')).write_text(json.dumps(summary,indent=2)+'\n')
print('HW3_ORIGINAL_PACMAN_SEGMENT_AUDIT',json.dumps(summary),flush=True)
if args.require_completed:
    assert state['status']=='completed' and state['next_step']==1000000,summary
    assert summary['maximum_eval_return']>=1500,summary
    print('HW3_FULL_ORIGINAL_PACMAN_BUDGET_AND_RETURN_TARGET_VERIFIED',flush=True)
