"""Summarize actual training artifacts; fail if the assignment reward is unmet."""
from pathlib import Path
import csv,json,sys,math
import importlib.metadata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
policy=sys.argv[1]
paths=list(Path('exp').glob('*/log.csv'))
assert len(paths)==1,paths
path=paths[0]
rows=list(csv.DictReader(path.open()))
def series(key):
    return [(int(row['step']),float(row[key])) for row in rows if row.get(key) and math.isfinite(float(row[key]))]
loss=series('train/loss');reward=series('eval/mean_reward')
assert loss and reward
threshold={'mse':.5,'flow':.7}[policy]
best=max(reward,key=lambda item:item[1])
summary={'policy':policy,'reward_threshold':threshold,'best_evaluation_step':best[0],'best_mean_reward_100_episodes':best[1],'reward_threshold_met':best[1]>=threshold,'evaluations':reward,'training_loss_records':len(loss),'requested_epochs':400,'wandb_mode':'offline','formal_submission':False}
(path.parent/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(path.parent/'dependencies.txt').write_text('\n'.join(sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()))+'\n')
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
axes[0].plot(*zip(*loss),linewidth=.8);axes[0].set(xlabel='Training step',ylabel='Batch loss',title=f'{policy.upper()}: training loss',yscale='log')
axes[1].plot(*zip(*reward),marker='o');axes[1].axhline(threshold,linestyle=':',color='black',label=f'Assignment threshold {threshold}')
axes[1].set(xlabel='Training step',ylabel='Mean maximum reward (100 episodes)',title=f'{policy.upper()}: actual Push-T evaluation',ylim=(0,1));axes[1].legend()
fig.tight_layout();fig.savefig(path.parent/'training-curves.png',dpi=160)
print('CS285_HW1_ACTUAL_TRAINING_SUMMARY',json.dumps(summary),flush=True)
assert summary['reward_threshold_met'], 'Actual reward below assignment threshold; implementation/training not fully accepted'
