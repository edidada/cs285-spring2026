"""Run and audit one segment while preserving the original million-step HW5 budget."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import torch
from configs import configs

parser=argparse.ArgumentParser()
parser.add_argument('--experiment',required=True)
parser.add_argument('--agent',choices=['sacbc','iql','fql'],required=True)
parser.add_argument('--task',choices=['cube-single-play','antsoccer-arena-navigate'],required=True)
parser.add_argument('--alpha',type=float,required=True)
parser.add_argument('--segment',type=int,required=True)
parser.add_argument('--require_completed',action='store_true')
args=parser.parse_args()
configuration=configs[args.agent](args.task+'-singletask-task1-v0')
assert configuration['batch_size']==256 and configuration['hidden_size']==256 and configuration['num_layers']==4
if args.agent=='fql':
    assert configuration['agent_kwargs']['flow_steps']==10
state=Path('sweep-state');state.mkdir(exist_ok=True)
source_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
files=sorted(Path('src').rglob('*.py'))+[Path('pyproject.toml'),Path('uv.lock')]
identity=dict(experiment=args.experiment,agent=args.agent,task=args.task,alpha=args.alpha,
              seed=0,training_steps=1000000,batch_size=256,hidden_size=256,num_layers=4,
              num_eval_trajectories=25,eval_interval=100000,expectile=.9 if args.agent=='iql' else None,
              code_and_dependency_sha256={path.as_posix():hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
              runtime_versions={name:importlib.metadata.version(name) for name in ['torch','numpy','ogbench','mujoco']})
identity_path=state/'identity.json'
if identity_path.exists():
    assert json.loads(identity_path.read_text())==identity,'Checkpoint experiment/source/runtime identity changed'
else:
    assert not list((Path('exp')/'sweep-state'/args.experiment).rglob('checkpoint.pt')),'Unidentified checkpoint is not accepted'
    identity_path.write_text(json.dumps(identity,indent=2)+'\n')
command=[sys.executable,'src/scripts/run.py','--base_config',args.agent,'--env_name',args.task+'-singletask-task1-v0',
         '--alpha',str(args.alpha),'--training_steps','1000000','--num_eval_trajectories','25','--eval_interval','100000',
         '--run_group','sweep-state/'+args.experiment,'--seed','0','--no_gpu',
         '--segment_steps','350000','--max_runtime_seconds','16200']
if args.agent=='iql':
    command+=['--expectile','.9']
(state/f'segment-{args.segment}-command.json').write_text(json.dumps(dict(source_sha=source_sha,command=command),indent=2)+'\n')
subprocess.run(command,check=True)
paths=list((Path('exp')/'sweep-state'/args.experiment).rglob('checkpoint.pt'))
assert len(paths)==1,paths
path=paths[0];checkpoint=torch.load(path,map_location='cpu',weights_only=False)
assert checkpoint['status'] in ['running','completed']
assert 0<checkpoint['next_step']<=1000001
assert (checkpoint['status']=='completed')==(checkpoint['next_step']==1000001)
assert checkpoint['optimizer_states'] and 'numpy_rng_state' in checkpoint and 'torch_rng_state' in checkpoint
rows=list(csv.DictReader((path.parent/'eval.csv').open()))
assert rows and max(int(row['step']) for row in rows)<checkpoint['next_step']
train_rows=list(csv.DictReader((path.parent/'train.csv').open()))
steps=[int(row['step']) for row in train_rows]
assert steps==sorted(set(steps)) and max(steps)<checkpoint['next_step']
result=dict(source_sha=source_sha,experiment=args.experiment,segment=args.segment,checkpoint_status=checkpoint['status'],
            next_step=checkpoint['next_step'],checkpoint_sha256=hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),
            checkpoint_bytes=path.stat().st_size,original_training_steps=1000000,eval_trajectories=25,
            last_evaluation_step=int(rows[-1]['step']),last_success_rate=float(rows[-1]['eval/success_rate']),
            maximum_success_rate=max(float(row['eval/success_rate']) for row in rows),
            final_criterion=(.75 if args.agent=='sacbc' else .6 if args.agent=='iql' else .8) if args.task=='cube-single-play' else None,
            best_criterion=.3 if args.agent=='fql' and args.task=='antsoccer-arena-navigate' else None,
            formal_submission=False,
            limitation='Uses original offline checkpoint semantics; no bitwise equivalence of independently constructed OGBench evaluation environments is claimed.')
if checkpoint['status']=='completed':
    flags=json.loads((path.parent/'flags.json').read_text())
    assert flags['training_steps']==1000000 and flags['num_eval_trajectories']==25
    assert flags['batch_size']==256 and flags['hidden_size']==256 and flags['num_layers']==4
    assert int(rows[-1]['step'])==1000000
(state/f'segment-{args.segment}-summary.json').write_text(json.dumps(result,indent=2)+'\n')
print('HW5_ORIGINAL_BUDGET_SWEEP_SEGMENT_AUDIT',json.dumps(result),flush=True)
if args.require_completed:
    assert checkpoint['status']=='completed' and checkpoint['next_step']==1000001,result
    print('HW5_SWEEP_FULL_MILLION_STEP_BUDGET_VERIFIED',flush=True)
