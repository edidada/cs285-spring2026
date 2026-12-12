"""Verify actual experiment coverage and assignment metrics; never substitute smoke tests."""
from pathlib import Path
import csv,json,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('downloaded')
experiments={}
for flags in root.rglob('flags.json'):
    config=json.loads(flags.read_text());name=config['exp_name']
    assert name not in experiments,name
    rows=list(csv.DictReader((flags.parent/'log.csv').open()))
    assert len(rows)==config['n_iter'],(name,len(rows),config['n_iter'])
    assert int(rows[-1]['step'])==config['n_iter']-1
    steps=[int(r['Train_EnvstepsSoFar']) for r in rows]
    assert all(b>a for a,b in zip([0]+steps,steps)),name
    assert steps[-1]>=config['n_iter']*config['batch_size']
    rewards=[float(r['Eval_AverageReturn']) for r in rows]
    assert all(math.isfinite(r) for r in rewards)
    for file in ['agent.pt','log.pkl']:assert (flags.parent/file).is_file(),(name,file)
    experiments[name]={'config':config,'rows':rows,'steps':steps,'reward':rewards}
expected={'cartpole','cartpole_rtg','cartpole_na','cartpole_rtg_na','cartpole_lb','cartpole_lb_rtg','cartpole_lb_na','cartpole_lb_rtg_na','cheetah','cheetah_baseline','cheetah_baseline_bgs1','lunar_lander_lambda0','lunar_lander_lambda0.95','lunar_lander_lambda0.98','lunar_lander_lambda0.99','lunar_lander_lambda1','pendulum','pendulum_tuned'}
assert set(experiments)==expected,set(experiments)^expected
output=Path('output');output.mkdir(exist_ok=True)
for tag,names in [('cartpole_small',sorted(n for n in expected if n.startswith('cartpole') and '_lb' not in n)),('cartpole_large',sorted(n for n in expected if n.startswith('cartpole_lb'))),('cheetah',sorted(n for n in expected if n.startswith('cheetah'))),('lunar',sorted(n for n in expected if n.startswith('lunar'))),('pendulum',sorted(n for n in expected if n.startswith('pendulum')))]:
    fig,ax=plt.subplots(figsize=(11,6))
    for name in names:
        item=experiments[name];ax.plot(item['steps'],item['reward'],label=name)
    ax.set(xlabel='Training environment steps',ylabel='Average evaluation return',title=f'CS285 HW2: {tag} actual training')
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(output/f'{tag}-returns.png',dpi=150);plt.close(fig)
fig,ax=plt.subplots(figsize=(11,6))
for name in ['cheetah_baseline','cheetah_baseline_bgs1']:
    item=experiments[name];ax.plot(item['steps'],[float(r['Baseline Loss']) for r in item['rows']],label=name)
ax.set(xlabel='Training environment steps',ylabel='Value baseline MSE',title='CS285 HW2: actual baseline training loss',yscale='log');ax.legend();fig.tight_layout();fig.savefig(output/'cheetah-baseline-loss.png',dpi=150);plt.close(fig)
criteria={
 'cartpole_small_reaches_200':max(max(experiments[n]['reward']) for n in expected if n.startswith('cartpole') and '_lb' not in n)>=200,
 'cartpole_large_reaches_200':max(max(experiments[n]['reward']) for n in expected if n.startswith('cartpole_lb'))>=200,
 'cheetah_baseline_final_above_300':experiments['cheetah_baseline']['reward'][-1]>300,
 'lunar_best_above_150':max(max(experiments[n]['reward']) for n in expected if n.startswith('lunar'))>150,
 'pendulum_1000_within_100k':any(step<=100000 and reward>=1000 for step,reward in zip(experiments['pendulum_tuned']['steps'],experiments['pendulum_tuned']['reward']))}
summary={'criteria':criteria,'formal_submission':False,'experiments':{name:{'iterations':len(item['rows']),'steps':item['steps'][-1],'max_eval_return':max(item['reward']),'final_eval_return':item['reward'][-1],'config':item['config']} for name,item in experiments.items()}}
(output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('HW2_ACTUAL_EXPERIMENT_CRITERIA',json.dumps(criteria),flush=True)
assert all(criteria.values()),criteria
print('HW2_ALL_EXPERIMENTS_AND_REWARD_CRITERIA_PASSED; report/visual review and formal submission still require separate verification')
