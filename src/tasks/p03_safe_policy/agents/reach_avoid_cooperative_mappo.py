from typing import Any, Dict, Sequence, Union
import math
import os

import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F

from lib.agent.multi_agent import MultiAgent
from lib.utils.Running_mean_std import RunningMeanStd
from lib.utils.Learning_rate_scheduler import KLAdaptiveLR
from lib.utils.wrapper_utils import unflatten_tensorized_space
from ..buffer.reach_avoid_buffer import ReachAvoidBuffer


class ReachAvoidCooperativeMAPPO(MultiAgent):
    """Shared cooperative actor, independent reward critics and shared RA models.

    Both agent buffers must contain the same global states and RA transitions,
    in the same time/environment order. Only the reward targets are independent.
    """

    def __init__(self,
                 observation_space: gym.Space,
                 state_space: gym.Space,
                 action_space: gym.Space,
                 possible_agents: Sequence[str],
                 model: Dict[str, Union[nn.Module, Dict[str, nn.Module]]],
                 buffer: Dict[str, ReachAvoidBuffer] | None,
                 device: Union[str, torch.device],
                 cfg: Dict) -> None:
        super().__init__(possible_agents, observation_space, state_space,
                         action_space, cfg, model, device)

        self.shared_actor = self.model['shared']['actor'].to(self.device)
        self.ra_critic = self.model['shared']['ra_critic'].to(self.device)
        self.time_compensator = self.model['shared']['time_compensator'].to(self.device)
        self.value_critics = {
            uid: self.model[uid]['value_critic'].to(self.device)
            for uid in self.possible_agents
        }
        self.value_standardizers = {
            uid: RunningMeanStd(shape=1, device=device)
            for uid in self.possible_agents
        }
        self.ra_standardizer = RunningMeanStd(shape=1, device=device)

        self.buffer = ({uid: buffer[uid] for uid in self.possible_agents} if buffer is not None else None)
        self.reference_uid = self.possible_agents[0]

        # Hyperparameters
        self.rollouts = self.cfg['rollouts']
        self.learning_epochs = self.cfg['learning_epochs']
        self.mini_batches = self.cfg['mini_batches']
        self.learning_rate = self.cfg['learning_rate']
        self.learning_rate_scheduler = self.cfg['learning_rate_scheduler']
        self.kl_threshold = self.cfg['kl_threshold']
        self.discount_factor = self.cfg['discount_factor']
        self.gae_lambda = self.cfg['lambda']
        self.grad_norm_clip = self.cfg['grad_norm_clip']
        self.ratio_clip = self.cfg['ratio_clip']
        self.value_clip = self.cfg['value_clip'] 
        self.entropy_loss_scale = self.cfg['entropy_loss_scale']
        self.value_discount_factor = self.cfg['value_discount_factor']
        self.time_limit_bootstrap = self.cfg['time_limit_bootstrap']

        self.value_loss_scale = self.cfg['value_loss_scale']
        self.compensator_use = self.cfg['compensator_use']
        self.normalize_compensator = self.cfg['normalize_compensator']
        self.ra_discount_factor = self.cfg['ra_discount_factor']
        self.ra_loss_scale = self.cfg['ra_loss_scale']

        # Optional guard: check identical global states once per rollout.
        self.check_shared_states = self.cfg.get('check_shared_states', True)

        self.optimizers = {
            'actor': torch.optim.Adam(self.shared_actor.parameters(), lr=self.learning_rate),
            'value_critic': {
                uid: torch.optim.Adam(self.value_critics[uid].parameters(), lr=self.learning_rate) for uid in self.possible_agents
            },
            'ra_critic': torch.optim.Adam(self.ra_critic.parameters(), lr=self.learning_rate),
            'time_compensator': torch.optim.Adam(self.time_compensator.parameters(), lr=self.learning_rate),
        }

        # Learning rate scheduler
        self.optimizer_schedulers = {}
        if self.learning_rate_scheduler is not None:
            self.optimizer_schedulers = {
                'actor': KLAdaptiveLR(self.optimizers['actor'], self.kl_threshold),
                'value_critic': {
                    uid: KLAdaptiveLR(self.optimizers['value_critic'][uid], self.kl_threshold)
                    for uid in self.possible_agents
                },
                'ra_critic': KLAdaptiveLR(self.optimizers['ra_critic'], self.kl_threshold),
                'time_compensator': KLAdaptiveLR(self.optimizers['time_compensator'], self.kl_threshold),
            }

        # Save shared models and optimizers exactly once.
        self.checkpoint_modules = {
            'shared': {
                'actor': self.shared_actor,
                'ra_critic': self.ra_critic,
                'time_compensator': self.time_compensator,
                'ra_standardizer': self.ra_standardizer,
                'actor_optimizer': self.optimizers['actor'],
                'ra_critic_optimizer': self.optimizers['ra_critic'],
                'time_compensator_optimizer': self.optimizers['time_compensator'],
            }
        }
        for uid in self.possible_agents:
            self.checkpoint_modules[uid] = {
                'value_critic': self.value_critics[uid],
                'value_standardizer': self.value_standardizers[uid],
                'value_critic_optimizer': self.optimizers['value_critic'][uid],
            }

        self.tensors_names = [
            'observations', 'next_observations', 'states', 'next_states',
            'actions', 'action_log_probs', 'value_preds', 'rewards',
            'g_values', 'l_values', 'value_returns', 'ra_returns', 'comp_returns',
            'value_advantages', 'ra_advantages', 'terminated', 'truncated',
        ]

        self.tensors_names_for_updates = [
            'observations', 'states', 'next_states', 'actions', 'action_log_probs',
            'g_values', 'l_values', 'value_returns', 'ra_returns', 'comp_returns',
            'value_advantages', 'ra_advantages',
        ]

        self.set_running_mode('eval')

    def set_running_mode(self, mode: str, uid: str | None = None) -> None:
        if mode not in ('train', 'eval'):
            raise ValueError("mode must be 'train' or 'eval'")
        training = mode == 'train'
        for model in (self.shared_actor, self.ra_critic, self.time_compensator):
            model.train(training)
        for agent in self.possible_agents if uid is None else (uid,):
            self.value_critics[agent].train(training)

    def save(self, path: str, path_onnx: str | None = None) -> None:
        modules = {
            group: {name: module.state_dict() for name, module in group_modules.items()}
            for group, group_modules in self.checkpoint_modules.items()
        }
        modules['actor_optimizer_layout'] = 'reach_avoid_cooperative_v2'
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save(modules, path)

    def load(self, path: str, load_optimizers: bool = True) -> None:
        modules = torch.load(path, map_location=self.device)
        if not isinstance(modules, dict):
            raise RuntimeError(f'Invalid checkpoint: {path}')
        if modules.get('actor_optimizer_layout') != 'reach_avoid_cooperative_v2':
            raise RuntimeError('Expected a ReachAvoidCooperativeMAPPO V2 checkpoint.')
        
        for group, group_modules in self.checkpoint_modules.items():
            for name, module in group_modules.items():
                if not load_optimizers and name.endswith('_optimizer'):
                    continue
                module.load_state_dict(modules[group][name])

    def act(self, observations: torch.Tensor, infos: dict[str, torch.Tensor], timestep: int, deterministic: bool = False, update_rms: bool = False):
        observations = unflatten_tensorized_space(self.observation_space, observations)
        actions, log_probs, entropies = self.shared_actor(observations=observations, shared_infos=infos, taken_actions=None, deterministic=deterministic, update_rms=update_rms)

        return (
            torch.cat([actions[uid] for uid in self.possible_agents], dim=-1),
            torch.stack([log_probs[uid] for uid in self.possible_agents], dim=-1),
            torch.stack([entropies[uid] for uid in self.possible_agents], dim=-1),
        )

    @torch.no_grad()
    def insert_data(self,
                    observations: torch.Tensor,
                    states: Union[torch.Tensor, None],
                    actions: torch.Tensor,
                    action_log_probs: torch.Tensor,
                    rewards: torch.Tensor,
                    g_values: torch.Tensor,
                    l_values: torch.Tensor,
                    comp_values: torch.Tensor,
                    next_observations: torch.Tensor,
                    next_states: Union[torch.Tensor, None],
                    truncated: torch.Tensor,
                    terminated: torch.Tensor,
                    infos: Any) -> None:
        if states is None or next_states is None:
            raise ValueError('V2 requires global states and next_states.')
        observations = unflatten_tensorized_space(self.observation_space, observations)
        next_observations = unflatten_tensorized_space(self.observation_space, next_observations)
        actions = unflatten_tensorized_space(self.action_space, actions)
        states = unflatten_tensorized_space(self.state_space, states)
        next_states = unflatten_tensorized_space(self.state_space, next_states)
        buffer_log_probs = action_log_probs.reshape(-1, self.num_agents)
        buffer_rewards = rewards.reshape(-1, self.num_agents).clone()

        # Common RA prediction and one-step compensator target (once per transition).
        global_state = states[self.reference_uid]
        global_next_state = next_states[self.reference_uid]

        ra_preds, _, _ = self.ra_critic(global_state, update_rms=False)
        ra_preds = self.ra_standardizer.destandardize(ra_preds)

        comp_preds, _, _ = self.time_compensator(global_next_state, update_rms=False)
        comp_preds = comp_preds * comp_preds.new_tensor([self.ra_discount_factor, math.sqrt(self.ra_discount_factor)])
        comp_returns = torch.where(comp_values < 0, comp_preds, comp_values)

        for i, uid in enumerate(self.possible_agents):
            value_preds, _, _ = self.value_critics[uid](states[uid], update_rms=False)
            value_preds = self.value_standardizers[uid].destandardize(value_preds)
            if self.time_limit_bootstrap:
                buffer_rewards[:, i:i+1] += self.discount_factor * value_preds * truncated

            self.buffer[uid].add_samples(
                observations=observations[uid], 
                states=states[uid], 
                actions=actions[uid],
                rewards=buffer_rewards[:, i:i+1], 
                g_values=g_values, 
                l_values=l_values,
                comp_returns=comp_returns, 
                next_observations=next_observations[uid],
                next_states=next_states[uid], 
                truncated=truncated, 
                terminated=terminated,
                action_log_probs=buffer_log_probs[:, i:i+1],
                value_preds=value_preds, 
                ra_preds=ra_preds,
            )

    @torch.no_grad()
    def _prepare_targets(self) -> None:
        """Compute reward targets per agent, and common RA targets only once."""
        ref = self.buffer[self.reference_uid]
        if self.check_shared_states:
            for uid in self.possible_agents:
                if uid == self.reference_uid:
                    continue
                other = self.buffer[uid]
                for name in ('states', 'next_states', 'g_values', 'l_values',
                             'terminated', 'truncated', 'ra_preds', 'comp_returns'):
                    if not torch.equal(ref.get_tensor_by_name(name), other.get_tensor_by_name(name)):
                        raise RuntimeError(f'Common rollout tensor differs: {name} ({uid}).')

        # STEP 2-1: agent-specific reward GAE and output standardization.
        for uid in self.possible_agents:
            buf = self.buffer[uid]
            last_values, _, _ = self.value_critics[uid](
                buf.get_tensor_by_name('next_states')[-1], update_rms=False)
            rms = self.value_standardizers[uid]
            last_values = rms.destandardize(last_values)
            buf.compute_value_gae(last_values, self.discount_factor, self.gae_lambda)
            self._standardize_targets(buf, rms, 'value_preds', 'value_returns')

        # STEP 2-2: evaluate every actual next state, not just the final step.
        next_states = ref.get_tensor_by_name('next_states')
        next_ra_preds, _, _ = self.ra_critic(
            next_states.reshape(-1, next_states.shape[-1]), update_rms=False)
        next_ra_preds = self.ra_standardizer.destandardize(next_ra_preds)
        next_ra_preds = next_ra_preds.reshape(ref.buffer_size, -1, 1)
        ref.compute_ra_gae(next_ra_preds, self.ra_discount_factor, self.gae_lambda)
        self._standardize_targets(ref, self.ra_standardizer, 'ra_preds', 'ra_returns')

        # The factor is evaluated once, detached, and held fixed across PPO epochs.
        if self.compensator_use:
            states = ref.get_tensor_by_name('states')
            comp_preds, _, _ = self.time_compensator(
                states.reshape(-1, states.shape[-1]), update_rms=False)
            q_gamma = comp_preds[:, 0:1]
            q_sqrt_gamma = comp_preds[:, 1:2]
            factors = (q_sqrt_gamma / (q_gamma + 1e-6)).square().clamp_max(3.0)
            if self.normalize_compensator:
                factors = factors / (factors.mean() + 1e-6)
            advantages = ref.get_tensor_by_name('ra_advantages')
            ref.set_tensor_by_name('ra_advantages', factors.reshape_as(advantages) * advantages)

        # Preserve the existing per-agent buffer interface, without duplicate GAE.
        for uid in self.possible_agents:
            if uid != self.reference_uid:
                for name in ('ra_preds', 'ra_returns', 'ra_advantages'):
                    self.buffer[uid].set_tensor_by_name(name, ref.get_tensor_by_name(name).clone())

    @staticmethod
    def _standardize_targets(buffer, standardizer, pred_name, return_name) -> None:
        # Preserve the original output-RMS update sequence for migration parity.
        preds = buffer.get_tensor_by_name(pred_name)
        returns = buffer.get_tensor_by_name(return_name)
        normalized_preds = standardizer.standardize(preds.reshape(-1, 1), update=True)
        normalized_returns = standardizer.standardize(returns.reshape(-1, 1), update=True)
        buffer.set_tensor_by_name(pred_name, normalized_preds.reshape_as(preds))
        buffer.set_tensor_by_name(return_name, normalized_returns.reshape_as(returns))

    def _ppo_loss(self, ratio, advantages):
        clipped_ratio = ratio.clamp(1.0 - self.ratio_clip, 1.0 + self.ratio_clip)
        return -torch.minimum(advantages * ratio, advantages * clipped_ratio).mean()

    def _gradient_conflict(self, reward_loss, ra_loss):
        # Objective-level alignment over the full shared actor, before weighting.
        params = [p for p in self.shared_actor.parameters() if p.requires_grad]
        grad_reward = torch.autograd.grad(reward_loss, params, retain_graph=True, allow_unused=True)
        grad_ra = torch.autograd.grad(ra_loss, params, retain_graph=True, allow_unused=True)
        dot = torch.zeros((), device=self.device)
        norm_reward = torch.zeros_like(dot)
        norm_ra = torch.zeros_like(dot)
        for gr, ga in zip(grad_reward, grad_ra):
            if gr is not None:
                norm_reward += gr.detach().square().sum()
            if ga is not None:
                norm_ra += ga.detach().square().sum()
            if gr is not None and ga is not None:
                dot += (gr.detach() * ga.detach()).sum()
        cosine = dot / (norm_reward.sqrt() * norm_ra.sqrt() + 1e-12)
        return cosine.item(), (dot < 0).float().item()

    def update(self) -> dict:
        # STEP 1-2: prepare all fixed rollout targets before optimizing any model.
        self._prepare_targets()
        self.set_running_mode('train')

        cumulative = dict.fromkeys((
            'reward_policy_loss', 
            'ra_policy_loss', 
            'value_loss', 
            'comp_loss',
            'ra_loss', 
            'entropy_loss', 
            'approx_kl', 
            'grad_cosine', 
            'grad_conflict_rate'
        ), 0.0)
        min_grad_cosine = float('inf')
        max_grad_cosine = -float('inf')
        update_count = 0

        # STEP 3: shared sample indices across buffers, as in CooperativeMAPPO.
        size = len(self.buffer[self.reference_uid])
        indexes = torch.randperm(size, dtype=torch.long)
        mini_batches = {
            uid: self.buffer[uid].sample_by_index(names=self.tensors_names_for_updates, indexes=indexes, mini_batches=self.mini_batches) 
            for uid in self.possible_agents
        }

        for epoch in range(self.learning_epochs):
            epoch_kl = {uid: [] for uid in self.possible_agents}
            for batches in zip(*(mini_batches[uid] for uid in self.possible_agents), strict=True):
                sampled = {
                    uid: dict(zip(self.tensors_names_for_updates, batch, strict=True))
                    for uid, batch in zip(self.possible_agents, batches, strict=True)
                }
                common = sampled[self.reference_uid]
                actor_input = {uid: sampled[uid]['observations'] for uid in self.possible_agents}
                taken_actions = {uid: sampled[uid]['actions'] for uid in self.possible_agents}

                # STEP 4: shared actor forward exactly once per minibatch.
                _, new_log_probs, entropies = self.shared_actor(observations=actor_input, shared_infos={}, taken_actions=taken_actions, deterministic=False, update_rms=not epoch)

                reward_policy_losses = {}
                ra_policy_losses = {}
                entropy_losses = {}
                value_losses = {}

                # STEP 5-1: agent-wise clipped surrogates; common compensated RA advantage.
                for uid in self.possible_agents:
                    data = sampled[uid]
                    old_log_probs = data['action_log_probs']
                    new_log_prob = new_log_probs[uid].reshape_as(old_log_probs)
                    log_ratio = new_log_prob - old_log_probs
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        kl = ((ratio - 1.0) - log_ratio).mean()
                        epoch_kl[uid].append(kl)
                        cumulative['approx_kl'] += kl.item()

                    reward_policy_losses[uid] = self._ppo_loss(ratio, data['value_advantages'])
                    ra_policy_losses[uid] = self._ppo_loss(ratio, common['ra_advantages'])
                    entropy_losses[uid] = -self.entropy_loss_scale * entropies[uid]

                    # STEP 5-2: independent reward critic losses (original RA-MAPPO MSE).
                    predicted_values, _, _ = self.value_critics[uid](
                        data['states'], update_rms=not epoch)
                    value_losses[uid] = F.mse_loss(predicted_values, data['value_returns'])

                # Common critic and compensator losses, each evaluated only once.
                predicted_ra, _, _ = self.ra_critic(common['states'], update_rms=not epoch)
                ra_loss = F.mse_loss(predicted_ra, common['ra_returns'])
                predicted_comp, _, _ = self.time_compensator(common['states'], update_rms=not epoch)
                comp_loss = F.mse_loss(predicted_comp, common['comp_returns'])

                reward_policy_total = sum(reward_policy_losses.values())
                ra_policy_total = sum(ra_policy_losses.values())
                entropy_total = sum(entropy_losses.values())
                value_total = sum(value_losses.values())
                actor_loss = (self.value_loss_scale * reward_policy_total + self.ra_loss_scale * ra_policy_total + entropy_total)
                critic_loss = (value_total + ra_loss + comp_loss)

                # STEP 5-3: reward-vs-RA gradient diagnostics, once per minibatch.
                cosine, conflict = self._gradient_conflict(reward_policy_total, ra_policy_total)
                cumulative['grad_cosine'] += cosine
                cumulative['grad_conflict_rate'] += conflict
                min_grad_cosine = min(min_grad_cosine, cosine)
                max_grad_cosine = max(max_grad_cosine, cosine)

                # STEP 6: accumulate gradients before changing any parameters.
                self.optimizers['actor'].zero_grad(set_to_none=True)
                for uid in self.possible_agents:
                    self.optimizers['value_critic'][uid].zero_grad(set_to_none=True)
                self.optimizers['ra_critic'].zero_grad(set_to_none=True)
                self.optimizers['time_compensator'].zero_grad(set_to_none=True)
                actor_loss.backward()
                critic_loss.backward()

                # Gradient clipping (no clipping for RA critic or compensator.)
                if self.grad_norm_clip > 0:
                    nn.utils.clip_grad_norm_(self.shared_actor.parameters(), self.grad_norm_clip)
                    for uid in self.possible_agents:
                        nn.utils.clip_grad_norm_(self.value_critics[uid].parameters(), self.grad_norm_clip)

                self.optimizers['actor'].step()
                for uid in self.possible_agents:
                    self.optimizers['value_critic'][uid].step()
                self.optimizers['ra_critic'].step()
                self.optimizers['time_compensator'].step()

                cumulative['reward_policy_loss'] += reward_policy_total.item()
                cumulative['ra_policy_loss'] += ra_policy_total.item()
                cumulative['entropy_loss'] += entropy_total.item()
                cumulative['value_loss'] += value_total.item()
                cumulative['ra_loss'] += ra_loss.item()
                cumulative['comp_loss'] += comp_loss.item()
                update_count += 1

            # STEP 7: epoch-local max-agent KL, not joint KL or cumulative KL.
            if self.learning_rate_scheduler is not None and all(epoch_kl.values()):
                max_kl = max(torch.stack(epoch_kl[uid]).mean().item() for uid in self.possible_agents)
                self.optimizer_schedulers['actor'].step(max_kl)
                for uid in self.possible_agents:
                    self.optimizer_schedulers['value_critic'][uid].step(max_kl)
                self.optimizer_schedulers['ra_critic'].step(max_kl)
                self.optimizer_schedulers['time_compensator'].step(max_kl)

        self.set_running_mode('eval')
        if update_count == 0:
            raise RuntimeError('No minibatches were processed.')

        # Agent-wise sums are averaged over agents; shared losses/diagnostics are not.
        agent_count = update_count * self.num_agents
        for name in ('reward_policy_loss', 'ra_policy_loss', 'value_loss', 'entropy_loss', 'approx_kl'):
            cumulative[name] /= agent_count
        for name in ('ra_loss', 'comp_loss', 'grad_cosine', 'grad_conflict_rate'):
            cumulative[name] /= update_count
        actor_lr = self.optimizers['actor'].param_groups[0]['lr']
        return {
            **cumulative,
            'max_grad_cosine': max_grad_cosine,
            'min_grad_cosine': min_grad_cosine,
            'learning_rate': {uid: actor_lr for uid in self.possible_agents},
        }
