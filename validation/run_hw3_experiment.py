"""Run full official configurations; retain exact arguments, dependencies and actual logs."""
from pathlib import Path
import sys,json,shutil,importlib.metadata,csv,math
import yaml,wandb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
name=sys.argv[1]
configs={'cartpole':('dqn','cartpole'),'lunar':('dqn','lunarlander'),'pacman':('dqn','mspacman'),'pendulum':('sac','sanity_invertedpendulum'),'pendulum-auto':('sac','sanity_invertedpendulum_autotune'),'cheetah':('sac','halfcheetah'),'cheetah-auto':('sac','halfcheetah_autotune'),'hopper':('sac','hopper_singleq'),'hopper-clip':('sac','hopper_clipq')}
if name.startswith('lunar-target-'):
    kind,config='dqn','lunarlander'
else:kind,config=configs[name]
path=Path(f'experiments/{kind}/{config}.yaml');resolved=yaml.safe_load(path.read_text())
if name.startswith('lunar-target-'):
    resolved['target_update_period']=int(name.rsplit('-',1)[1]);resolved['exp_name']='dqn_target_'+name.rsplit('-',1)[1]
    path=Path('resolved-config.yaml');path.write_text(yaml.safe_dump(resolved))
args=['src/scripts/run_'+kind+'.py','-cfg',str(path),'--no_gpu']
if name=='cartpole':args+=['--eval_interval','2500']
Path('command.json').write_text(json.dumps({'python_args':args,'resolved_yaml':resolved,'environment':{'WANDB_MODE':'offline','OMP_NUM_THREADS':'1'},'full_official_step_budget':True},indent=2)+'\n')
Path('dependencies.txt').write_text('\n'.join(sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()))+'\n')
sys.argv=args
if kind=='dqn':from scripts import run_dqn as module
else:from scripts import run_sac as module
module.main()
wandb_dir=Path(wandb.run.dir).parent if wandb.run else None
wandb.finish()
folders=list(Path('exp').iterdir());assert len(folders)==1,folders
folder=folders[0]
if wandb_dir:shutil.copytree(wandb_dir,folder/'wandb',dirs_exist_ok=True)
rows=list(csv.DictReader((folder/'log.csv').open()));evaluation=[r for r in rows if r.get('Eval_AverageReturn')]
assert evaluation and max(int(r['step']) for r in rows)>=resolved['total_steps']-5000
steps=[int(r['step']) for r in evaluation];rewards=[float(r['Eval_AverageReturn']) for r in evaluation];assert all(math.isfinite(r) for r in rewards)
for f in ['log.pkl','agent.pt','flags.json']:assert (folder/f).is_file()
threshold={'cartpole':500,'lunar':200,'pacman':1500,'pendulum':950,'pendulum-auto':950,'cheetah':6000,'hopper-clip':1500}.get(name)
summary={'experiment':name,'iterations_requested':resolved['total_steps'],'maximum_eval_return':max(rewards),'final_eval_return':rewards[-1],'threshold':threshold,'criterion_met':threshold is None or max(rewards)>=threshold,'formal_submission':False}
(folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
fig,ax=plt.subplots(figsize=(10,5));ax.plot(steps,rewards,label='Mean evaluation return')
training=[r for r in rows if r.get('Train_EpisodeReturn')]
if training:ax.plot([int(r['step']) for r in training],[float(r['Train_EpisodeReturn']) for r in training],alpha=.25,label='Training episode return')
ax.set(xlabel='Environment steps',ylabel='Return',title=name+' - actual full training');ax.legend();fig.tight_layout();fig.savefig(folder/'returns.png',dpi=150);plt.close(fig)
print('HW3_ACTUAL_EXPERIMENT',json.dumps(summary),flush=True)
assert summary['criterion_met'],summary
