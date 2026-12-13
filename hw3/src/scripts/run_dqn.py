import time
import argparse
import yaml
import os
import hashlib
import importlib.metadata
import json
import random
from pathlib import Path

from agents.dqn_agent import DQNAgent
from configs import dqn_config

import gym
import numpy as np
import torch
from infrastructure import pytorch_util as ptu
import tqdm

from infrastructure import utils
from infrastructure.log_utils import Logger, setup_wandb, dump_log
from infrastructure.replay_buffer import MemoryEfficientReplayBuffer, ReplayBuffer
from infrastructure.dqn_checkpoint import save_checkpoint, load_checkpoint

MAX_NVIDEO = 2


def run_training_loop(config: dict, logger: Logger, args: argparse.Namespace):
    # set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    ptu.init_gpu(use_gpu=not args.no_gpu, gpu_id=args.which_gpu)

    # make the gym environment
    env = config["make_env"](eval=False)
    eval_env = config["make_env"](eval=True)
    render_env = config["make_env"](eval=True, render=True)
    for index, environment in enumerate((env, eval_env, render_env)):
        environment.seed(args.seed + index)
        environment.action_space.seed(args.seed + index)

    exploration_schedule = config["exploration_schedule"]
    discrete = isinstance(env.action_space, gym.spaces.Discrete)

    assert discrete, "DQN only supports discrete action spaces"

    agent = DQNAgent(
        env.observation_space.shape,
        env.action_space.n,
        **config["agent_kwargs"],
    )

    # simulation timestep, will be used for video saving
    if "model" in dir(env):
        fps = 1 / env.model.opt.timestep
    elif "render_fps" in env.env.metadata:
        fps = env.env.metadata["render_fps"]
    else:
        fps = 4

    ep_len = env.spec.max_episode_steps

    observation = None

    # Replay buffer
    if len(env.observation_space.shape) == 3:
        stacked_frames = True
        frame_history_len = env.observation_space.shape[0]
        assert frame_history_len == 4, "only support 4 stacked frames"
        replay_buffer = MemoryEfficientReplayBuffer(
            frame_history_len=frame_history_len
        )
    elif len(env.observation_space.shape) == 1:
        stacked_frames = False
        replay_buffer = ReplayBuffer()
    else:
        raise ValueError(
            f"Unsupported observation space shape: {env.observation_space.shape}"
        )

    def reset_env_training():
        nonlocal observation

        observation = env.reset()

        assert not isinstance(
            observation, tuple
        ), "env.reset() must return np.ndarray - make sure your Gym version uses the old step API"
        observation = np.asarray(observation)

        if isinstance(replay_buffer, MemoryEfficientReplayBuffer):
            replay_buffer.on_reset(observation=observation[-1, ...])

    checkpoint_file = getattr(args, 'checkpoint_file', None)
    start_step = 0
    started = time.monotonic()
    identity = None
    if checkpoint_file:
        assert args.no_gpu, 'Full Atari checkpoint resume is validated for CPU only'
        identity = {
            'config_sha256': hashlib.sha256(Path(args.config_file).read_bytes()).hexdigest(),
            'total_steps': config['total_steps'], 'seed': args.seed,
            'eval_interval': args.eval_interval, 'num_eval_trajectories': args.num_eval_trajectories,
            'num_render_trajectories': args.num_render_trajectories,
            'log_interval': args.log_interval,
            'runtime': {name: importlib.metadata.version(name) for name in ['torch','numpy','gym','ale-py']},
            'source_files': {name: hashlib.sha256((Path(__file__).resolve().parents[1]/name).read_bytes()).hexdigest()
                             for name in ['scripts/run_dqn.py','agents/dqn_agent.py','configs/dqn_config.py',
                                          'infrastructure/replay_buffer.py','infrastructure/atari_wrappers.py']},
        }
        if getattr(args, 'resume', False):
            state = load_checkpoint(checkpoint_file, agent=agent, replay_buffer=replay_buffer,
                                    environments=[env,eval_env,render_env], identity=identity)
            start_step = state['next_step']
            assert 0 <= start_step <= config['total_steps']
            assert (state['status']=='completed') == (start_step==config['total_steps'])
            observation = state['observation']
            if state['logger']:
                logger.header = state['logger']['header']
                logger.rows = state['logger']['rows']
                if logger.file is not None:
                    logger.file.close()
                logger.file = open(logger.path, 'w')
                if logger.header:
                    logger.file.write(','.join(logger.header)+'\n')
                    for row in logger.rows:
                        logger.file.write(','.join(str(row.get(key,'')) for key in logger.header)+'\n')
                logger.file.flush()
            print('DQN_FULL_STATE_RESTORED', start_step, flush=True)
        else:
            if Path(checkpoint_file).exists():
                raise FileExistsError('Refusing to overwrite existing checkpoint without --resume')
            reset_env_training()
    else:
        assert not getattr(args, 'resume', False), '--resume requires --checkpoint_file'
        reset_env_training()

    last_checkpoint_step = start_step if checkpoint_file and getattr(args,'resume',False) else None

    def save_progress(next_step):
        nonlocal last_checkpoint_step
        status = 'completed' if next_step == config['total_steps'] else 'running'
        save_checkpoint(checkpoint_file, agent=agent, replay_buffer=replay_buffer,
                        environments=[env,eval_env,render_env], observation=observation,
                        next_step=next_step, identity=identity, status=status,
                        logger_state={'header':logger.header,'rows':logger.rows})
        summary = {'status':status,'next_step':next_step,'total_steps':config['total_steps'],
                   'segment_started_at_step':start_step,'identity':identity}
        Path(str(checkpoint_file)+'.json').write_text(json.dumps(summary,indent=2)+'\n')
        last_checkpoint_step = next_step
        print('DQN_COMPLETE_CHECKPOINT_SAVED', next_step, status, flush=True)

    end_step = config['total_steps']
    if checkpoint_file and getattr(args,'segment_steps',None):
        end_step = min(end_step,start_step+args.segment_steps)
    next_step = start_step
    for step in tqdm.trange(start_step,end_step,dynamic_ncols=True):
        epsilon = exploration_schedule.value(step)

        # TODO(Section 2.4): Compute action
        action = agent.get_action(observation, epsilon)
        # ENDTODO

        next_observation, reward, done, info = env.step(action)
        next_observation = np.asarray(next_observation)

        truncated = info.get("TimeLimit.truncated", False)

        if isinstance(replay_buffer, MemoryEfficientReplayBuffer):
            # We're using the memory-efficient replay buffer,
            # so we only insert next_observation (not observation)
            replay_buffer.insert(
                action=action,
                reward=reward,
                done=done and not truncated,
                next_observation=next_observation[-1, ...],
            )
        else:
            # We're using the regular replay buffer
            replay_buffer.insert(
                observation=observation,
                action=action,
                reward=reward,
                done=done and not truncated,
                next_observation=next_observation,
            )

        # Handle episode termination
        if done:
            reset_env_training()

            logger.log({
                "Train_EpisodeReturn": info["episode"]["r"],
                "Train_EpisodeLen": info["episode"]["l"],
            }, step)
        else:
            observation = next_observation

        # Main DQN training loop
        if step >= config["learning_starts"]:
            # TODO(Section 2.4): Sample config["batch_size"] samples from the replay buffer
            batch = ptu.from_numpy(replay_buffer.sample(config["batch_size"]))
            # ENDTODO


            # TODO(Section 2.4): Train the agent.
            update_info = agent.update(batch["observations"], batch["actions"], batch["rewards"], batch["next_observations"], batch["dones"], step)
            # ENDTODO

            # Logging code
            update_info["epsilon"] = epsilon
            update_info["lr"] = agent.lr_scheduler.get_last_lr()[0]

            if step % args.log_interval == 0:
                if step % args.eval_interval != 0:
                    logger.log(update_info, step)

        if step % args.eval_interval == 0:
            # Evaluate
            trajectories = utils.sample_n_trajectories(
                eval_env,
                agent,
                args.num_eval_trajectories,
                ep_len,
            )
            returns = [t["episode_statistics"]["r"] for t in trajectories]
            ep_lens = [t["episode_statistics"]["l"] for t in trajectories]

            eval_metrics = {
                "Eval_AverageReturn": np.mean(returns),
                "Eval_StdReturn": np.std(returns),
                "Eval_MaxReturn": np.max(returns),
                "Eval_MinReturn": np.min(returns),
                "Eval_AverageEpLen": np.mean(ep_lens),
            }

            # Merge training metrics if available
            if step >= config["learning_starts"]:
                eval_metrics.update(update_info)
            logger.log(eval_metrics, step)

            if args.num_render_trajectories > 0:
                video_trajectories = utils.sample_n_trajectories(
                    render_env,
                    agent,
                    args.num_render_trajectories,
                    ep_len,
                    render=True,
                )

                logger.log_paths_as_videos(
                    video_trajectories,
                    step,
                    fps=fps,
                    max_videos_to_save=args.num_render_trajectories,
                    video_title="eval_rollouts",
                )

            # Save checkpoint periodically
            dump_log(agent, logger, args, os.path.dirname(logger.path))

        next_step = step + 1
        if checkpoint_file:
            if next_step % args.checkpoint_interval == 0:
                logger.flush()
                save_progress(next_step)
            if args.max_runtime_seconds and time.monotonic()-started >= args.max_runtime_seconds:
                break

    dump_log(agent, logger, args, os.path.dirname(logger.path))
    if checkpoint_file and last_checkpoint_step != next_step:
        logger.flush()
        save_progress(next_step)


def make_config(config_file: str) -> dict:
    with open(config_file, "r") as f:
        config_kwargs = yaml.safe_load(f)

    base_config_name = config_kwargs.pop("base_config")
    return dqn_config.configs[base_config_name](**config_kwargs)


def make_logger(config: dict, args: argparse.Namespace) -> Logger:
    logdir = "{}_sd{}_{}".format(
        config["log_name"], args.seed, time.strftime("%Y%m%d_%H%M%S")
    )
    logdir = getattr(args,'run_dir',None) or os.path.join("exp", logdir)
    os.makedirs(logdir, exist_ok=True)

    # Setup WandB
    wandb_config = {**config, **vars(args)}
    setup_wandb(
        entity=args.wandb_entity,
        project=args.wandb_project,
        group=config["log_name"],
        name=logdir.split("/")[-1],
        mode=os.environ.get("WANDB_MODE", "online"),
        config=wandb_config,
    )

    return Logger(os.path.join(logdir, "log.csv"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", "-cfg", type=str, required=True)

    parser.add_argument("--eval_interval", "-ei", type=int, default=10000)
    parser.add_argument("--num_eval_trajectories", "-neval", type=int, default=10)
    parser.add_argument("--num_render_trajectories", "-nvid", type=int, default=0)

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no_gpu", "-ngpu", action="store_true")
    parser.add_argument("--which_gpu", "-gpu_id", default=0)
    parser.add_argument("--log_interval", type=int, default=1000)
    parser.add_argument('--checkpoint_file', type=str, default=None)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--run_dir', type=str, default=None)
    parser.add_argument('--checkpoint_interval', type=int, default=100000)
    parser.add_argument('--segment_steps', type=int, default=None)
    parser.add_argument('--max_runtime_seconds', type=float, default=None)

    # WandB arguments
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default="hw3")

    args = parser.parse_args()

    config = make_config(args.config_file)
    logger = make_logger(config, args)

    run_training_loop(config, logger, args)


if __name__ == "__main__":
    main()
