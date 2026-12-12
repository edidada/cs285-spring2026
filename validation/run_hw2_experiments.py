"""Run the full prescribed experiment groups, recording exact executed commands."""
import json,subprocess,sys
from pathlib import Path
from scripts.run import setup_arguments,main
import wandb

def experiments(group):
    if group=='cartpole':
        for batch in [1000,4000]:
            for rtg,na in [(False,False),(True,False),(False,True),(True,True)]:
                name='cartpole'+('_lb' if batch==4000 else '')+('_rtg' if rtg else '')+('_na' if na else '')
                yield ['--env_name','CartPole-v0','-n','100','-b',str(batch),'--exp_name',name]+(['-rtg'] if rtg else [])+(['-na'] if na else [])
    elif group=='cheetah':
        base=['--env_name','HalfCheetah-v4','-n','100','-b','5000','-eb','3000','-rtg','--discount','.95','-lr','.01']
        yield base+['--exp_name','cheetah']
        yield base+['--use_baseline','-blr','.01','-bgs','5','--exp_name','cheetah_baseline']
        yield base+['--use_baseline','-blr','.01','-bgs','1','--exp_name','cheetah_baseline_bgs1']
    elif group=='lunar':
        for lam in ['0','.95','.98','.99','1']:
            yield ['--env_name','LunarLander-v2','--ep_len','1000','--discount','.99','-n','200','-b','2000','-eb','2000','-l','3','-s','128','-lr','.001','--use_reward_to_go','--use_baseline','--gae_lambda',lam,'--exp_name','lunar_lander_lambda'+('0'+lam if lam.startswith('.') else lam)]
    elif group=='pendulum':
        yield ['--env_name','InvertedPendulum-v4','-n','100','-b','5000','-eb','1000','--exp_name','pendulum']
        yield ['--env_name','InvertedPendulum-v4','-n','100','-b','1000','-eb','1000','-rtg','-na','--discount','.99','-lr','.01','--use_baseline','--gae_lambda','.95','--exp_name','pendulum_tuned']
    else:raise ValueError(group)

if __name__=='__main__':
    group=sys.argv[1];commands=list(experiments(group))
    Path('commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    for command in commands:
        print('HW2_EXACT_COMMAND',json.dumps(command),flush=True)
        main(setup_arguments(command+['--no_gpu']))
        wandb.finish()
    print('HW2_ALL_GROUP_EXPERIMENTS_FINISHED',group,len(commands),flush=True)
