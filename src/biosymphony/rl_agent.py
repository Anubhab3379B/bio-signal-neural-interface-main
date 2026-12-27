"""
BioSymphony — PPO Actor-Critic RL Agent for Intervention Policy
================================================================
Implements Proximal Policy Optimisation (PPO) as the reinforcement learning
backbone for learning stabilising intervention policies in the cellular
phase space defined by CellularSimulator.

Why PPO over Q-learning?
-------------------------
- Q-learning (DQN) is sample-inefficient for continuous action spaces.
- PPO constrains policy updates via KL divergence clipping (clip ratio ε),
  ensuring monotonic improvement and training stability.
- The Actor-Critic architecture naturally separates policy learning (Actor)
  from value estimation (Critic), enabling biologically plausible reward
  shaping without the value function collapsing.

Biologically Plausible Reward Shaping
---------------------------------------
The reward function is designed with three biologically grounded components:
  r(t) = w₁ · stability(t) + w₂ · Δphase(t) − w₃ · ‖action‖

  1. stability(t): distance-based reward for staying near healthy attractor
     (penalises drift toward disease states — aligns with Lyapunov stability)
  2. Δphase(t): incremental reward for transitioning to lower-severity phases
  3. ‖action‖: L2 action cost (penalises large interventions, mimicking
     dose-response toxicity — a pharmacological principle)

SAFETY & ETHICS NOTE
---------------------
This RL agent operates ONLY on the synthetic CellularSimulator, NOT on real
patient data. No clinical decisions should be derived from these policies.
The intervention actions are dimensionless mathematical control signals, not
drug dosages.

References
----------
- Schulman J et al. (2017). Proximal Policy Optimization Algorithms.
  arXiv:1707.06347. https://doi.org/10.48550/arXiv.1707.06347
- Mnih V et al. (2016). Asynchronous Methods for Deep Reinforcement Learning.
  ICML. https://proceedings.mlr.press/v48/mniha16.html
- Sutton RS, Barto AG (2018). Reinforcement Learning: An Introduction, 2nd Ed.
  MIT Press. http://incompleteideas.net/book/the-book-2nd.html

Run standalone:
    python -m src.biosymphony.rl_agent
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
from dataclasses import dataclass


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ─────────────────────────────────────────────────────────────────────────────
# Actor-Critic Network
# ─────────────────────────────────────────────────────────────────────────────

class ActorCritic(nn.Module):
    """
    Shared-backbone Actor-Critic network for continuous action space.

    Architecture:
        Shared MLP → split into Actor head (Gaussian policy) + Critic head (V(s))

    Actor output: μ, log_σ for each action dimension
    Critic output: scalar value estimate V(s)
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 128):
        super().__init__()
        # Shared feature extractor
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
        )
        # Actor: mean of Gaussian policy
        self.actor_mu  = nn.Linear(hidden, action_dim)
        # Actor: log std (learnable, state-independent)
        self.log_std   = nn.Parameter(torch.zeros(action_dim) - 0.5)
        # Critic: state value function
        self.critic    = nn.Linear(hidden, 1)

        # Orthogonal initialisation (recommended for PPO — Schulman 2021)
        for layer in self.shared:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor_mu.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor,
                                                    torch.Tensor]:
        """Returns mu, log_std, value for given observation."""
        feat  = self.shared(obs)
        mu    = torch.tanh(self.actor_mu(feat))  # bound ∈ [-1, 1]
        log_s = self.log_std.clamp(-3.0, 0.5)
        value = self.critic(feat).squeeze(-1)
        return mu, log_s, value

    def act(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample action from Gaussian policy; return action & log-prob."""
        mu, log_s, _ = self.forward(obs)
        dist  = torch.distributions.Normal(mu, log_s.exp())
        action = dist.rsample()
        log_p  = dist.log_prob(action).sum(-1)
        return action.clamp(-1.0, 1.0), log_p


# ─────────────────────────────────────────────────────────────────────────────
# Replay Buffer (on-policy rollout)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Rollout:
    obs:      List[np.ndarray]  = None
    actions:  List[np.ndarray]  = None
    log_probs: List[float]      = None
    rewards:  List[float]       = None
    values:   List[float]       = None
    dones:    List[bool]        = None

    def __post_init__(self):
        for attr in ['obs','actions','log_probs','rewards','values','dones']:
            if getattr(self, attr) is None:
                setattr(self, attr, [])

    def add(self, ob, ac, lp, r, v, done):
        self.obs.append(ob); self.actions.append(ac)
        self.log_probs.append(lp); self.rewards.append(r)
        self.values.append(v); self.dones.append(done)

    def __len__(self): return len(self.obs)


# ─────────────────────────────────────────────────────────────────────────────
# Reward Shaper
# ─────────────────────────────────────────────────────────────────────────────

class BioRewardShaper:
    """
    Computes biologically plausible reward for cellular stabilisation.

    Components
    ----------
    - Stability reward: how close state is to healthy attractor
    - Phase transition: bonus for moving to lower-severity phase
    - Action cost: penalise large interventions (toxicity proxy)
    - Terminal bonus: large reward for reaching/maintaining healthy phase

    All weights are configurable hyperparameters.
    """

    def __init__(self, healthy_attractor: np.ndarray,
                 w_stability: float = 0.5,
                 w_transition: float = 0.3,
                 w_action_cost: float = 0.1,
                 terminal_bonus: float = 5.0):
        self.attractor      = healthy_attractor
        self.w_stability    = w_stability
        self.w_transition   = w_transition
        self.w_action_cost  = w_action_cost
        self.terminal_bonus = terminal_bonus
        self._prev_phase    = None

    def reset(self, init_phase: int):
        self._prev_phase = init_phase

    def compute(self, state_vec: np.ndarray, action: np.ndarray,
                 current_phase: int, done: bool) -> float:
        """Compute reward for one transition."""
        # Stability: negative L2 from healthy attractor, normalised
        n = min(len(state_vec), len(self.attractor))
        dist = np.linalg.norm(state_vec[:n] - self.attractor[:n])
        max_dist = np.sqrt(n)   # maximum possible L2 distance in [0,1]^n
        r_stability = self.w_stability * (1.0 - dist / max_dist)

        # Phase transition (lower phase = healthier)
        if self._prev_phase is not None and current_phase < self._prev_phase:
            r_transition = self.w_transition * (self._prev_phase - current_phase)
        else:
            r_transition = 0.0
        self._prev_phase = current_phase

        # Action cost (L2 norm of intervention)
        r_action = -self.w_action_cost * float(np.linalg.norm(action))

        # Terminal bonus
        r_terminal = self.terminal_bonus if (done and current_phase == 0) else 0.0

        return float(r_stability + r_transition + r_action + r_terminal)


# ─────────────────────────────────────────────────────────────────────────────
# PPO Agent
# ─────────────────────────────────────────────────────────────────────────────

class PPOAgent:
    """
    PPO Actor-Critic agent for cellular phase stabilisation.

    Parameters
    ----------
    obs_dim    : Observation space dimension (= n_genes + n_proteins)
    action_dim : Action space (= n_genes, intervention per gene)
    clip_eps   : PPO clip ratio ε (Schulman et al., 2017 recommend 0.1–0.2)
    n_epochs   : PPO update epochs per rollout
    lr_actor, lr_critic : Learning rates
    gamma, gae_lambda  : Discount + GAE-λ (Schulman et al., 2016)
    """

    def __init__(self, obs_dim: int, action_dim: int,
                 clip_eps: float = 0.2, n_epochs: int = 4,
                 lr_actor: float = 3e-4, lr_critic: float = 1e-3,
                 gamma: float = 0.99, gae_lambda: float = 0.95,
                 entropy_coef: float = 0.01):
        self.clip_eps    = clip_eps
        self.n_epochs    = n_epochs
        self.gamma       = gamma
        self.lam         = gae_lambda
        self.entropy_c   = entropy_coef

        self.net       = ActorCritic(obs_dim, action_dim).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.net.parameters(),
                                           lr=lr_actor, eps=1e-5)
        self.episode_rewards: List[float] = []
        self.update_losses:   List[float] = []

    def select_action(self, ob: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """Returns action, log_prob, value."""
        obs_t = torch.FloatTensor(ob).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            action, lp = self.net.act(obs_t)
            _, _, val  = self.net(obs_t)
        return (action.squeeze(0).cpu().numpy(),
                float(lp.item()),
                float(val.item()))

    def _gae(self, rewards: List[float], values: List[float],
              dones: List[bool]) -> Tuple[np.ndarray, np.ndarray]:
        """Generalised Advantage Estimation (Schulman et al., 2016)."""
        returns, advs = [], []
        gae_val = 0.0
        next_val = 0.0
        for r, v, d in zip(reversed(rewards), reversed(values), reversed(dones)):
            delta   = r + self.gamma * next_val * (1 - d) - v
            gae_val = delta + self.gamma * self.lam * (1 - d) * gae_val
            returns.insert(0, gae_val + v)
            advs.insert(0, gae_val)
            next_val = v
        advs_arr = np.array(advs, dtype=np.float32)
        advs_arr = (advs_arr - advs_arr.mean()) / (advs_arr.std() + 1e-8)
        return np.array(returns, dtype=np.float32), advs_arr

    def update(self, rollout: Rollout) -> float:
        """Perform n_epochs PPO gradient updates on collected rollout."""
        returns, advs = self._gae(rollout.rewards, rollout.values, rollout.dones)

        obs_t   = torch.FloatTensor(np.stack(rollout.obs)).to(DEVICE)
        acts_t  = torch.FloatTensor(np.stack(rollout.actions)).to(DEVICE)
        lps_old = torch.FloatTensor(rollout.log_probs).to(DEVICE)
        rets_t  = torch.FloatTensor(returns).to(DEVICE)
        advs_t  = torch.FloatTensor(advs).to(DEVICE)

        total_loss = 0.0
        for _ in range(self.n_epochs):
            mu, log_s, vals_pred = self.net(obs_t)
            dist   = torch.distributions.Normal(mu, log_s.exp())
            lps_new = dist.log_prob(acts_t).sum(-1)
            entropy = dist.entropy().mean()

            ratio  = (lps_new - lps_old).exp()
            surr1  = ratio * advs_t
            surr2  = ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps) * advs_t
            actor_loss  = -torch.min(surr1, surr2).mean()
            critic_loss =  F.mse_loss(vals_pred, rets_t)
            loss = actor_loss + 0.5 * critic_loss - self.entropy_c * entropy

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
            self.optimizer.step()
            total_loss += loss.item()

        self.update_losses.append(total_loss / self.n_epochs)
        return total_loss / self.n_epochs

    def train_episode(self, simulator, reward_shaper: BioRewardShaper,
                       n_steps: int = 100) -> float:
        """Run one episode, collect rollout, update agent."""
        rollout = Rollout()
        reward_shaper.reset(simulator.state.phase_label)
        ep_reward = 0.0

        for step in range(n_steps):
            obs   = simulator.state.as_vector
            ac, lp, val = self.select_action(obs)

            # Environment step
            next_state = simulator.step(intervention=ac[:simulator.n_genes])
            done = (step == n_steps - 1)
            r    = reward_shaper.compute(next_state.as_vector, ac,
                                          next_state.phase_label, done)
            rollout.add(obs, ac, lp, r, val, float(done))
            ep_reward += r

        self.update(rollout)
        self.episode_rewards.append(ep_reward)
        return ep_reward


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('='*60)
    print('BioSymphony PPO Agent — Standalone Demo')
    print('='*60)
    print('\nSAFETY NOTE: Synthetic simulation only. Not clinical.\n')

    from src.biosymphony.cellular_simulator import CellularSimulator

    sim    = CellularSimulator(n_genes=16, n_proteins=8, seed=42)
    obs_dim = sim.n_genes + sim.n_proteins   # 24
    agent   = PPOAgent(obs_dim=obs_dim, action_dim=sim.n_genes)
    shaper  = BioRewardShaper(sim._attractors[0])

    n_episodes = 30
    print(f'Training for {n_episodes} episodes on CellularSimulator ...')
    print(f'Device: {DEVICE}, obs_dim={obs_dim}, action_dim={sim.n_genes}\n')

    for ep in range(n_episodes):
        sim.reset(phase=2)   # start at malignant state
        ep_r = agent.train_episode(sim, shaper, n_steps=80)
        if (ep+1) % 5 == 0:
            last_phase = sim.state.phase_label
            phase_name = CellularSimulator.PHASE_NAMES[last_phase]
            stab       = sim.stability_score()
            print(f'  Episode {ep+1:3d}: reward={ep_r:.3f}  '
                  f'final_phase={phase_name:<15s}  stability={stab:.3f}')

    # Final evaluation
    sim.reset(phase=2)
    for _ in range(100):
        obs = sim.state.as_vector
        ac, _, _ = agent.select_action(obs)
        sim.step(intervention=ac[:sim.n_genes])
    final_phase = CellularSimulator.PHASE_NAMES[sim.state.phase_label]
    print(f'\nPost-training final phase: {final_phase}')
    print(f'Stability score: {sim.stability_score():.3f}')
    print('\n' + '='*60)
    print('PPO Agent demo COMPLETE')
    print('(Synthetic evaluation only — no clinical claims)')
    print('='*60)
