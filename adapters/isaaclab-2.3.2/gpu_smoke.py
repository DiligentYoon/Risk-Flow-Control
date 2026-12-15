"""Minimal Isaac Lab 2.3.2 GPU smoke test for the harness (Phase 4). Not training.

Headless; builds the G1-loco env with a few envs, steps a fresh (untrained) PPO
policy for a bounded number of steps, saves a checkpoint, reloads it into a
second agent, and checks the state_dicts and deterministic actions match.
Writes report.json (versions, import paths, shapes, timings) to --out.
Never calls agent.update(); no optimizer step is taken.
"""
import argparse, json, os, sys, time

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="G1-loco")
p.add_argument("--num_envs", type=int, default=2)
p.add_argument("--steps", type=int, default=64)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
assert 1 <= args.num_envs <= 4 and 1 <= args.steps <= 200, "smoke limits: 1-4 envs, <=200 steps"
os.makedirs(args.out, exist_ok=False)
args.headless = True
t0 = time.time()
app = AppLauncher(args).app

import importlib.metadata as md
import gymnasium as gym
import torch
import isaaclab, lib, tasks, wrapper  # noqa: F401  (tasks registers the envs)
from wrapper.isaaclab_wrapper import IsaacLabWrapper
from lib.utils.parse_utils import parse_env_cfg, load_cfg_from_registry
from lib.buffer.rolloutbuffer import RolloutBuffer
from lib.model.model_factory import ModelFactory
from lib.agent.ppo import PPO

rep = {"schema": "gpu-smoke/1", "task": args.task, "num_envs": args.num_envs, "steps": args.steps, "seed": args.seed}
ver = lambda d: (md.version(d) if d else None)
rep["versions"] = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
                   "isaaclab": ver("isaaclab"), "isaaclab_tasks": ver("isaaclab_tasks"), "aisl_rl": ver("aisl_rl"),
                   "isaacsim": next((ver(d) for d in ("isaacsim",) if d in {x.metadata["Name"] for x in md.distributions()}), None)}
rep["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
rep["import_paths"] = {m.__name__: os.path.dirname(os.path.abspath(m.__file__)) for m in (isaaclab, lib, tasks, wrapper)}

def build(env):
    cfg = load_cfg_from_registry(args.task, "rl_ppo_cfg_entry_point")
    cfg["agent"]["seed"] = args.seed
    cfg["buffer"]["buffer_size"] = cfg["agent"]["rollouts"]
    cfg["agent"]["async_actor_critic"] = bool(env.state_space)
    buf = RolloutBuffer(cfg["buffer"]["buffer_size"], env.num_envs, device=env.device)
    buf.init_buffer(env.observation_space, env.state_space or None, env.action_space)
    o = buf.tensors["observations"].shape[-1]; a = buf.tensors["actions"].shape[-1]
    s = buf.tensors["states"].shape[-1] if env.state_space else o
    cfg["models"]["model_type"] = "mlp"
    cfg["models"]["multi_agent"] = False  # as train.py: multi_agent = (algorithm == "mappo"); PPO here
    models = ModelFactory(cfg=cfg["models"], device=env.device).generate_mlp_models(
        observation_size=o, state_size=s, action_size=a, possible_agents=None)
    return PPO(model=models, buffer=buf, device=env.device, cfg=cfg["agent"]), (o, s, a)

try:
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs, use_fabric=True)
    env_cfg.seed = args.seed
    env_cfg.total_timesteps = load_cfg_from_registry(args.task, "rl_ppo_cfg_entry_point")["train"]["timesteps"]  # as train.py
    genv = gym.make(args.task, cfg=env_cfg)
    u = genv.unwrapped
    rep["timing"] = {"physics_dt": float(u.cfg.sim.dt), "decimation": int(u.cfg.decimation),
                     "step_dt": float(getattr(u, "step_dt", u.cfg.sim.dt * u.cfg.decimation))}
    env = IsaacLabWrapper(genv)
    agent, (o, s, a) = build(env)
    agent.set_running_mode("eval")
    obs, states, _ = env.reset()
    rep["shapes"] = {"obs": list(obs.shape), "obs_dim": o, "state_dim": s, "act_dim": a}
    t1 = time.time(); nterm = ntrunc = 0; finite = True
    with torch.no_grad():
        for k in range(args.steps):
            act, _, _ = agent.act(obs, {}, timestep=10**9, deterministic=True)
            obs, states, rew, term, trunc, _ = env.step(act)
            finite &= bool(torch.isfinite(obs).all() and torch.isfinite(rew).all())
            nterm += int(term.sum()); ntrunc += int(trunc.sum())
    rep["rollout"] = {"seconds": round(time.time() - t1, 3), "all_finite": finite, "terminated": nterm, "truncated": ntrunc,
                      "reward_shape": list(rew.shape), "action_shape": list(act.shape)}
    ck = os.path.join(args.out, "smoke_ckpt.pt")
    agent.save(ck)
    agent2, _ = build(env); agent2.load(ck); agent2.set_running_mode("eval")
    sd1 = {n: m.state_dict() for n, m in agent.checkpoint_modules.items() if n != "optimizer"}
    sd2 = {n: m.state_dict() for n, m in agent2.checkpoint_modules.items() if n != "optimizer"}
    same_sd = all(sd1[n].keys() == sd2[n].keys() and all(torch.equal(sd1[n][k], sd2[n][k]) for k in sd1[n]) for n in sd1)
    with torch.no_grad():
        a1, _, _ = agent.act(obs, {}, timestep=10**9, deterministic=True)
        a2, _, _ = agent2.act(obs, {}, timestep=10**9, deterministic=True)
    rep["reload"] = {"checkpoint_bytes": os.path.getsize(ck), "state_dict_equal": same_sd,
                     "action_max_abs_diff": float((a1 - a2).abs().max())}
    rep["pass"] = finite and same_sd and rep["reload"]["action_max_abs_diff"] == 0.0
    env.close()
except Exception as e:  # record, never hide, the failure
    rep["pass"] = False; rep["error"] = f"{type(e).__name__}: {e}"
rep["wall_seconds"] = round(time.time() - t0, 1)
with open(os.path.join(args.out, "report.json"), "w") as f:
    json.dump(rep, f, indent=2)
print("GPU-SMOKE", "PASS" if rep["pass"] else "FAIL", os.path.join(args.out, "report.json"))
app.close()
