"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Play a checkpoint of an RL agent.")
parser.add_argument("--seed", type=int, default=None, help="Seed of RL environment")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=500, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--disable_fabric", type=bool, default=False, help="Disable fabric and use USD I/O operations.")
parser.add_argument("--num_envs", type=int, default=4096, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="G1-safe", help="Name of the task.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--predictor_checkpoint", type=str, default="logs/g1_loco/01_cooperative_mappo/Predictor/01_no_lin_vel/2026-12-17_15-09-20/predictor.pt", help="Path to safety value network checkpoint.")
parser.add_argument("--initial_dataset", type=str, default="logs/g1_loco/01_cooperative_mappo/Predictor/01_no_lin_vel/2026-12-17_15-09-20/collected/risk_init_dataset.pt", help="Path to Risk Initial dataset.")

parser.add_argument("--algorithm",
                    type=str,
                    default="MAPPO",
                    choices=["PPO", "SAC", "TD3", "MAPPO"],
                    help="The RL algorithm used for training the agent.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
args_cli.headless = True                    # Headless mode
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import collections
import os
import time
import torch
import numpy as np
import copy

from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

import lib
import tasks

from lib.utils.parse_utils import parse_env_cfg, load_cfg_from_registry

from tasks.p02_safety_value.wrappers.safety_wrapper import SafetyEnvWrapper, SafetyEnvRecordVideo

# config shortcuts
algorithm = args_cli.algorithm.lower()

def main():
    # ============================= Config Parsing ===============================
    # parse configuration
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric)
    try:
        cfg = load_cfg_from_registry(args_cli.task, f"ra_{algorithm}_cfg_entry_point")
        pred_cfg = load_cfg_from_registry(args_cli.task, "predictor_cfg_entry_point")
    except ValueError as e:
        print(e)
        return

    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
        cfg["agent"]["seed"] = args_cli.seed
        pred_cfg["agent"]["seed"] = args_cli.seed
    else:
        env_cfg.seed = cfg.get("seed", 42)
        cfg["agent"]["seed"] = cfg.get("seed", 42) # 42 is a default seed (equal to env)
        pred_cfg["agent"]["seed"] = cfg.get("seed", 42)

    if args_cli.predictor_checkpoint is not None:
        predictor_checkpoint = os.path.abspath(args_cli.predictor_checkpoint)
        log_dir = os.path.join(os.path.dirname(predictor_checkpoint), "safe_policy")
        log_dir = os.path.join(log_dir, datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{algorithm}")
        os.makedirs(log_dir, exist_ok=True)
    else:
        log_dir = None

    # ============================ Env & Wrapper Spawn ================================
    env_cfg.total_timesteps = cfg["train"]["timesteps"]
    env_cfg.events.reset_base.params["dataset_path"] = args_cli.initial_dataset
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if (args_cli.video) and log_dir is not None:
        args_cli.video_interval = int(cfg["train"]["timesteps"] / 5)
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: (step % args_cli.video_interval == 0 and 0 < step < cfg["train"]["timesteps"]),
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        env = SafetyEnvRecordVideo(env, **video_kwargs)

    # Wrap around environment
    env = SafetyEnvWrapper(env)  

    # Interval
    if cfg["agent"]["experiment"]["write_interval"] == "auto":
        write_interval = int(cfg["train"]["timesteps"] / 100)
    if cfg["agent"]["experiment"]["checkpoint_interval"] == "auto":
        checkpoint_interval = int(cfg["train"]["timesteps"] / 5)

    # ============================= Safety Predictor ============================= #
    from tasks.p02_safety_value.agent.safety import Safety
    from tasks.p02_safety_value.model.safety import SafetyCritic

    num_safety_states = env._unwrapped.num_safety_states
    pred_model = {"critic_1": SafetyCritic(num_states=num_safety_states, device=env.device),
                  "critic_2": SafetyCritic(num_states=num_safety_states, device=env.device)}
    pred_agent = Safety(model=pred_model, device=env.device, cfg=pred_cfg["agent"])

    # ======================= Model Factory (Model & Buffer) =========================
    from tasks.p03_safe_policy.models.model_factory import ReachAvoidModelFactory
    multi_agent = algorithm == "mappo"
    is_shared = (cfg["models"]["model_type"] == "shared")
    cfg["models"]["multi_agent"] = multi_agent
    if cfg["buffer"]["buffer_size"] == -1:
        cfg["buffer"]["buffer_size"] = cfg["agent"]["rollouts"]
    else:
        raise RuntimeError("Replaybuffer for Off-policy algorithm is not implemented yet.")

    model_factory = ReachAvoidModelFactory(agent_cfg=cfg["agent"],
                                           buffer_cfg=cfg["buffer"],
                                           model_cfg=cfg["models"],
                                           device=env.device)
    buffer = model_factory.generate_buffers(env=env)
    models = model_factory.generate_models()

    # ====================== Agent Spawn  ==========================
    if multi_agent:
        if is_shared:
            from tasks.p03_safe_policy.agents.reach_avoid_cooperative_mappo import ReachAvoidCooperativeMAPPO
            agent = ReachAvoidCooperativeMAPPO(observation_space=env.observation_space,
                                               state_space=env.state_space,
                                               action_space=env.action_space,
                                               possible_agents=model_factory.possible_agents,
                                               model=models,
                                               buffer=buffer,
                                               device=env.device,
                                               cfg=cfg["agent"])
        else:
            from tasks.p03_safe_policy.agents.reach_avoid_mappo import ReachAvoidMAPPO
            agent = ReachAvoidMAPPO(observation_space=env.observation_space,
                                    state_space=env.state_space,
                                    action_space=env.action_space,
                                    possible_agents=model_factory.possible_agents,
                                    model=models,
                                    buffer=buffer,
                                    device=env.device,
                                    cfg=cfg["agent"])
    else:
        from tasks.p03_safe_policy.agents.reach_avoid_ppo import ReachAvoidPPO
        agent = ReachAvoidPPO(model=models,
                              buffer=buffer, 
                              device=env.device,
                              cfg=cfg["agent"])

    # ============================= Checkpoints ============================= #
    if args_cli.checkpoint is not None:
        resume_path = os.path.abspath(args_cli.checkpoint)
        agent.load(resume_path)
        print(f"[INFO] Get checkpoint of policy from {resume_path}")
    else:
        print("[INFO] Unfortunately a pre-trained policy is not found for this task.")

    if args_cli.predictor_checkpoint is not None:
        pred_resume_path = os.path.abspath(args_cli.predictor_checkpoint)
        pred_agent.load(predictor_checkpoint)
        print(f"[INFO] Get checkpoint of value network from {pred_resume_path}")
    else:
        print("[INFO] Unfortunately a pre-trained value network is not found for this task.")

    # Tensorboard Wrtier
    writer = SummaryWriter(log_dir=log_dir)
    cumulative_rewards = None
    cumulative_timesteps = None
    tracking_data = collections.defaultdict(list)
    track_rewards = collections.deque(maxlen=env.num_envs)
    track_timesteps = collections.deque(maxlen=env.num_envs)
    CLI_track_rewards = collections.deque(maxlen=env.num_envs)
    CLI_track_timesteps = collections.deque(maxlen=env.num_envs)
    CLI_step_reward_means = collections.deque(maxlen=env.num_envs)
    t1_rollout = time.time()
    t2_rollout = 0
    t1_update = 0
    t2_update = 0

    # Reset environment
    obs, states, safety_states, safety_values, infos = env.reset()
    timestep = 0
    elapsed_time = 0
    CLI_logging_step = 0
    CLI_logging_interval = min(512, max(256, cfg["buffer"]["buffer_size"]))
    
    M = cfg["models"]["ra_value"]["M"]
    target_value_thr = cfg["models"]["ra_value"]["value_thr"]
    target_fidelity_thr = cfg["models"]["ra_value"]["fidelity_thr"]
    continuing_target_thr = cfg["models"]["ra_value"]["continuing_target_thr"]
    anchor_safety_value = pred_agent.predict(safety_states)
    next_pred_safety_value = torch.empty_like(anchor_safety_value, dtype=torch.float32, device=env.device)
    g_values = torch.empty_like(anchor_safety_value, dtype=torch.float32, device=env.device)
    l_values = torch.empty_like(anchor_safety_value, dtype=torch.float32, device=env.device)
    comp_values = torch.empty_like(anchor_safety_value, dtype=torch.float32, device=env.device)

    target_reached = torch.zeros_like(anchor_safety_value, dtype=torch.bool, device=env.device)
    next_target_reached = torch.zeros_like(anchor_safety_value, dtype=torch.bool, device=env.device)
    target_reached_mask = torch.zeros_like(anchor_safety_value, dtype=torch.bool, device=env.device)
    continuous_target_reach = torch.zeros_like(anchor_safety_value, dtype=torch.long, device=env.device)

    # Simulate environment
    while simulation_app.is_running() and timestep <= cfg["train"]["timesteps"]:

        # ================== Interaction Phase =====================
        with torch.no_grad():
            # agent stepping
            actions, action_log_probs, _ = agent.act(obs, infos, timestep=timestep, deterministic=False)
            # env stepping
            (
                next_obs,
                next_states,
                next_safety_states,
                next_safety_values,
                final_states,
                final_safety_states,
                final_safety_values,
                rewards,
                terminated,
                truncated,
                final_push_events,
                next_infos,
            ) = env.step(actions)
            # ========================= Additional Reward & Reach-Avoid Analysis ============================ #
            # safety value-based reward
            next_pred_safety_value = pred_agent.predict(final_safety_states)
            delta_anchor_safety_reward =  (anchor_safety_value - next_pred_safety_value).clamp(min=-2, max=2)
            pred_error_penalty = -torch.abs(next_pred_safety_value - final_safety_values)

            # add safety value-based reward
            if multi_agent:
                rewards = (rewards.reshape(-1, model_factory.num_agents)
                           + env._unwrapped.cfg.r_anchor_delta_safety * delta_anchor_safety_reward
                           + env._unwrapped.cfg.p_pred_error * pred_error_penalty).reshape(-1, 1)
            else:
                rewards += (env._unwrapped.cfg.r_anchor_delta_safety * delta_anchor_safety_reward
                            + env._unwrapped.cfg.p_pred_error * pred_error_penalty)
            # add safety reward information to dict for tensorboard logging
            next_infos["reward"]["Task Reward / Common_Anchor_Delta_Safety_Reward"] = delta_anchor_safety_reward
            next_infos["reward"]["Task Penalty / Common_Prediction_Error"] = pred_error_penalty

            # continuous reach-avoid value
            # prediction_error = torch.abs(next_pred_safety_value - final_safety_values)
            # l_safety = next_pred_safety_value - target_value_thr
            # l_fidelity = prediction_error - target_fidelity_thr
            # l_values = torch.maximum(l_safety, l_fidelity)

            # reach-avoid value
            next_target_reached = (next_pred_safety_value < target_value_thr) & (torch.abs(next_pred_safety_value - final_safety_values) < target_fidelity_thr)
            continuous_target_reach = torch.where(target_reached & next_target_reached, continuous_target_reach + 1, 0)
            target_reached_mask |= continuous_target_reach >= continuing_target_thr
            l_values = torch.where(target_reached_mask, -M,  M) # target set
            g_values = torch.where(terminated, M, -M) # failure set

            # time compensation values
            comp_values.fill_(-1.0)
            comp_values.masked_fill_(target_reached_mask.reshape(-1, 1), 1.0)
            comp_values.masked_fill_(terminated.reshape(-1, 1), 0.0)

            # ========================================================================================== #
            
            # update rollout number
            timestep += 1
        
            # Insert data to the buffer
            agent.insert_data(observations=obs,
                              states=states,
                              actions=actions,
                              action_log_probs=action_log_probs.reshape(-1, 1),
                              rewards=rewards,
                              g_values=g_values,
                              l_values=l_values,
                              comp_values=comp_values,
                              next_observations=next_obs,
                              next_states=final_states, # for truncation bootstrapping in Reach-Avoid PPO algorithm
                              truncated=truncated,
                              terminated=terminated,
                              infos=infos)
        
        # Parameter update
        if timestep % cfg["buffer"]["buffer_size"] == 0:
            t2_rollout = time.time()
            t1_update = time.time()
            # Update
            train_info = agent.update()
            t2_update = time.time()
            
        # =============== Logging Phase ================

        # Data setting for logging
        if multi_agent:
            logged_reward = rewards.view(-1, model_factory.num_agents)
            logged_reward = torch.mean(logged_reward, dim=-1).unsqueeze(-1) # Mean value of agent axis
        else:
            logged_reward = rewards

        if cumulative_rewards is None:
            cumulative_rewards = torch.zeros_like(logged_reward, dtype=torch.float32)
            cumulative_timesteps = torch.zeros_like(logged_reward, dtype=torch.int32)
        
        # Accumulates per-step rewards
        cumulative_rewards.add_(logged_reward)
        cumulative_timesteps.add_(1)
        # Mean of per-step rewards (Mean value of env axis)
        CLI_step_reward_means.append(torch.mean(logged_reward, dim=0).item())

        done = (terminated | truncated).squeeze(-1)
        finished_episodes = done.nonzero(as_tuple=False).squeeze(-1)
        if finished_episodes.numel():
            # Storage cumulative rewards and timesteps
            track_rewards.extend(cumulative_rewards[finished_episodes][:, 0].reshape(-1).tolist())
            track_timesteps.extend(cumulative_timesteps[finished_episodes][:, 0].reshape(-1).tolist())
            CLI_track_rewards.extend(cumulative_rewards[finished_episodes][:, 0].detach().cpu().tolist())
            CLI_track_timesteps.extend(cumulative_timesteps[finished_episodes][:, 0].detach().cpu().tolist())
            # reset the cumulative rewards and timesteps
            cumulative_rewards[finished_episodes] = 0
            cumulative_timesteps[finished_episodes] = 0
            # reset target set checker
            continuous_target_reach[finished_episodes] = 0
            target_reached_mask[finished_episodes] = False

        # record data
        tracking_data["Reward / Instantaneous reward (max)"].append(torch.max(logged_reward).item())
        tracking_data["Reward / Instantaneous reward (min)"].append(torch.min(logged_reward).item())
        tracking_data["Reward / Instantaneous reward (mean)"].append(torch.mean(logged_reward).item())

        if timestep % cfg["buffer"]["buffer_size"] == 0:
            tracking_data["Loss / Reward Policy Loss"].append(train_info["reward_policy_loss"])
            tracking_data["Loss / RA Policy Loss"].append(train_info["ra_policy_loss"])
            tracking_data["Loss / Value Loss"].append(train_info["value_loss"])
            tracking_data["Loss / RA Value Loss"].append(train_info["ra_loss"])
            tracking_data["Loss / Comp Loss"].append(train_info["comp_loss"])

            tracking_data["Grad / Gradient Cosine (max)"].append(train_info["max_grad_cosine"])
            tracking_data["Grad / Gradient Cosine (min)"].append(train_info["min_grad_cosine"])
            tracking_data["Grad / Gradient Cosine (mean)"].append(train_info["grad_cosine"])
            tracking_data["Grad / Gradient Conflict Rate"].append(train_info["grad_conflict_rate"])

        task_reward = next_infos.get("reward", None)
        if task_reward is not None:
            for k, v in task_reward.items():
                # Mean value of env axis
                tracking_data[k].append(torch.mean(v).item())

        if len(track_rewards):
            track_reward_np = np.array(track_rewards)
            track_timestep_np = np.array(track_timesteps)

            tracking_data["Reward / Total reward (max)"].append(np.max(track_reward_np))
            tracking_data["Reward / Total reward (min)"].append(np.min(track_reward_np))
            tracking_data["Reward / Total reward (mean)"].append(np.mean(track_reward_np))

            tracking_data["Episode / Total timesteps (max)"].append(np.max(track_timestep_np))
            tracking_data["Episode / Total timesteps (min)"].append(np.min(track_timestep_np))
            tracking_data["Episode / Total timesteps (mean)"].append(np.mean(track_timestep_np))

            # reset data containers for next iteration
            track_rewards.clear()
            track_timesteps.clear()
        
        # Tensorboard logging
        if timestep % write_interval == 0: 
            for k, v in tracking_data.items():
                if k.endswith("(min)"):
                    writer.add_scalar(k, np.min(v), timestep)
                elif k.endswith("(max)"):
                    writer.add_scalar(k, np.max(v), timestep)
                else:
                    writer.add_scalar(k, np.mean(v), timestep)
            # reset data containers for next iteration
            tracking_data.clear()

        # CLI Logging about the training process at each parameter update
        if timestep % CLI_logging_interval == 0:
            CLI_logging_step += 1
            per_step_reward = float(np.mean(CLI_step_reward_means)) if len(CLI_step_reward_means) else float("nan")
            avg_ep_step = float(np.mean(CLI_track_timesteps)) if len(CLI_track_timesteps) else float("nan")
            avg_ep_reward = float(np.mean(CLI_track_rewards)) if len(CLI_track_rewards) else float("nan")

            ep_step = "-" if np.isnan(avg_ep_step) else f"{avg_ep_step:6.3f} steps"
            per_r = "-" if np.isnan(per_step_reward) else f"{per_step_reward:6.3f}"
            ep_r = "-" if np.isnan(avg_ep_reward) else f"{avg_ep_reward:6.3f}"

            elapsed_time += (t2_rollout + t2_update - t1_rollout - t1_update)
            e_h = int(elapsed_time // 3600)
            e_m = int((elapsed_time % 3600) // 60)
            e_s = int(elapsed_time % 60)
            total_rollout = int(cfg["train"]["timesteps"] // CLI_logging_interval)
            complete_time = (t2_rollout + t2_update - t1_rollout - t1_update) * (total_rollout - CLI_logging_step)
            c_h = int(complete_time // 3600)
            c_m = int((complete_time % 3600) // 60)
            c_s = int(complete_time % 60)

            content_width = 64
            line_header = f"Step Progress {timestep} / {cfg['train']['timesteps']}"
            line_time_header = f"Time Progress  {e_h:02d}:{e_m:02d}:{e_s:02d}/{c_h:02d}:{c_m:02d}:{c_s:02d}"
            line_rollout_time = f"Rollout Time       : {t2_rollout - t1_rollout:6.3f} sec"
            line_train_time = f"Training Time      : {t2_update - t1_update:6.3f} sec"
            line_value_loss = f"Value Loss         : {train_info['value_loss']:6.3f}"
            line_comp_loss = f"Comp Loss          : {train_info['comp_loss']:6.3f}"
            line_ra_loss = f"RA Loss            : {train_info['ra_loss']:6.3f}"   
            line_reward_policy_loss = f"Reward Policy Loss : {train_info['reward_policy_loss']:6.3f}"
            line_ra_policy_loss = f"RA Policy Loss     : {train_info['ra_policy_loss']:6.3f}"
            line_entropy_loss = f"Entropy Loss       : {train_info['entropy_loss']:6.3f}"
            line_approx_kl = f"Approximate KL     : {train_info['approx_kl']:6.3f}"
            line_grad_cosine = f"Grad Cosine        : {train_info['grad_cosine']:6.3f}"
            line_grad_conflict = f"Grad Conflict      : {100 * train_info['grad_conflict_rate']:6.3f} %"
            line_episode_step = f"Avg Episode Step   : {ep_step}"
            line_per_step_reward = f"Per-Step Rewards   : {per_r}"
            line_episode_reward = f"Epiode Rewards     : {ep_r}"

            print(f" ________________________________________________________________")
            print(f"|                                                                |")
            print(f"|{line_header.center(content_width)}|")
            print(f"|{line_time_header.center(content_width)}|")
            print(f"|________________________________________________________________|")
            print(f"|                                                                |")
            print(f"| {line_rollout_time:<{content_width-1}}|")
            print(f"| {line_train_time:<{content_width-1}}|")
            print(f"| {line_value_loss:<{content_width-1}}|")
            print(f"| {line_comp_loss:<{content_width-1}}|")
            print(f"| {line_ra_loss:<{content_width-1}}|")
            print(f"| {line_reward_policy_loss:<{content_width-1}}|")
            print(f"| {line_ra_policy_loss:<{content_width-1}}|")
            print(f"| {line_entropy_loss:<{content_width-1}}|")
            print(f"| {line_approx_kl:<{content_width-1}}|")
            print(f"| {line_grad_cosine:<{content_width-1}}|")
            print(f"| {line_grad_conflict:<{content_width-1}}|")
            print(f"| {line_episode_step:<{content_width-1}}|")
            print(f"| {line_per_step_reward:<{content_width-1}}|")
            print(f"| {line_episode_reward:<{content_width-1}}|")
            print(f"|________________________________________________________________|")

            # update rollout time
            t1_rollout = time.time()

        # Checkpoint save
        if (timestep % checkpoint_interval == 0):
            checkpoint_path = os.path.join(log_dir, f"agent_{timestep}.pt")
            checkpoint_path_onnx = os.path.join(log_dir, f"agent_{timestep}.onnx") if not multi_agent else None
            agent.save(checkpoint_path, path_onnx=checkpoint_path_onnx)

        # update (env state)
        obs = next_obs
        states = next_states
        safety_states = next_safety_states
        safety_values = next_safety_values
        infos = next_infos

        # update (ra related)
        target_reached = next_target_reached
        
        # update anchor value
        if finished_episodes.numel():
            anchor_safety_value[finished_episodes] = pred_agent.predict(next_safety_states[finished_episodes])
            

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()