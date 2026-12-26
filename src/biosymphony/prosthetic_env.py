"""
Prosthetic Arm Simulation Environment
=======================================
A physics-grounded simulation of a 3-DOF robotic prosthetic arm, designed
as an RL training environment for the PPO Agent.

The environment integrates the full neuro-robotics pipeline:
  1. EMG intent is decoded by the BioSignalTransformer (intent class)
  2. The PPO Agent converts intent → continuous joint torques
  3. Forward kinematics updates end-effector position
  4. Reward: distance to target + smoothness + energy efficiency

This environment is structurally similar to OpenAI Gym's MuJoCo environments
but implemented entirely in NumPy/PyTorch for the purposes of this project.

Degrees of Freedom
-------------------
  Joint 0: Shoulder flexion/extension   [−90°, 90°]
  Joint 1: Elbow flexion                [0°, 145°]
  Joint 2: Wrist pronation/supination   [−90°, 90°]

Tasks Simulated
---------------
  'reach'   : Move end-effector to a 3-D target position
  'grasp'   : Sequence — reach target → close hand (intent trigger)
  'wave'    : Periodic wrist oscillation (sinusoidal trajectory tracking)

Reward Function
---------------
  r(t) = − α · ‖EE − target‖          (distance penalty)
         + β · (1 − ‖Δθ‖ / max_Δθ)   (smoothness bonus)
         − γ · ‖τ‖                     (energy/torque cost)
         + δ · δ_reached               (terminal bonus)

References
----------
- Sensinger JW & Weir RF (2008). Improvements to and limitations of
  the Kuiken approach for prosthetic arm motor intent decoding.
  IEEE Trans Neural Syst Rehabil Eng 16(2): 167-174.
- Hochberg LR et al. (2012). Reach and grasp by people with tetraplegia
  using a neurally controlled robotic arm. Nature 485: 372-375.
  https://doi.org/10.1038/nature11076
- Touillet A et al. (2010). Assessment of phantom limb pain treatment
  with cohort of unilateral upper-limb amputees.
  Ann Phys Rehabil Med 53(2): 91-104.

Run standalone:
    python -m src.biosymphony.prosthetic_env
"""

import math
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, Optional, List


# ─────────────────────────────────────────────────────────────────────────────
# Forward kinematics (3-DOF planar → 3-D approximation)
# ─────────────────────────────────────────────────────────────────────────────

# Segment lengths (m) — average adult male upper limb (Winter 1990)
L_UPPER = 0.298   # upper arm
L_LOWER = 0.279   # forearm
L_HAND  = 0.087   # hand to grip centre

def forward_kinematics(theta: np.ndarray) -> np.ndarray:
    """
    Compute end-effector (EE) Cartesian position from joint angles.

    Parameters
    ----------
    theta : (3,) joint angles in radians [shoulder, elbow, wrist]

    Returns
    -------
    (3,) EE position [x, y, z] in metres relative to shoulder origin.

    Geometry (simplified sagittal plane + wrist rotation):
      x = L_upper*cos(θ0) + L_lower*cos(θ0+θ1) + L_hand*cos(θ0+θ1+θ2w)
      y = L_upper*sin(θ0) + L_lower*sin(θ0+θ1) + L_hand*sin(θ0+θ1+θ2w)
      z = wrist pronation adds slight lateral deviation (simplified)
    """
    t0, t1, t2 = theta
    # Elbow position
    ex = L_UPPER * math.cos(t0)
    ey = L_UPPER * math.sin(t0)
    # Wrist position
    wx = ex + L_LOWER * math.cos(t0 + t1)
    wy = ey + L_LOWER * math.sin(t0 + t1)
    # End-effector
    eff_angle = t0 + t1
    ex_ee = wx + L_HAND * math.cos(eff_angle)
    ey_ee = wy + L_HAND * math.sin(eff_angle)
    ez_ee = L_HAND * math.sin(t2) * 0.3   # small z from pronation
    return np.array([ex_ee, ey_ee, ez_ee], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Joint dynamics (simplified 2nd-order inertia)
# ─────────────────────────────────────────────────────────────────────────────

class JointDynamics:
    """
    Per-joint second-order damped dynamics:
        I · θ̈ = τ − b · θ̇
    Integrated with Euler method.

    Parameters: inertia I, damping b, angle limits.
    """
    # Limb inertias (kg·m²) — anthropometric models (Winter 1990, Table A.1)
    # Shoulder:  ~0.18, Elbow: ~0.065, Wrist: ~0.008
    INERTIA = [0.18, 0.065, 0.008]
    DAMPING  = [2.5,  1.2,   0.5]
    LIMITS_RAD = [
        (-math.pi/2, math.pi/2),    # shoulder
        (0.0,  math.pi * 0.8),       # elbow (0–145°)
        (-math.pi/2, math.pi/2),    # wrist
    ]

    def __init__(self, dt: float = 0.01):
        self.dt     = dt
        self.theta  = np.zeros(3)   # joint angles (rad)
        self.dtheta = np.zeros(3)   # angular velocities (rad/s)

    def reset(self, init_theta: Optional[np.ndarray] = None):
        self.theta  = (init_theta if init_theta is not None
                       else np.zeros(3)).astype(np.float32)
        self.dtheta = np.zeros(3, dtype=np.float32)

    def step(self, torques: np.ndarray) -> np.ndarray:
        """
        Apply joint torques (Nm) and advance dynamics.

        Returns updated joint angles.
        """
        for j in range(3):
            acc = (torques[j] - self.DAMPING[j] * self.dtheta[j]) / self.INERTIA[j]
            self.dtheta[j] += acc * self.dt
            self.theta[j]  += self.dtheta[j] * self.dt
            lo, hi = self.LIMITS_RAD[j]
            if self.theta[j] < lo:
                self.theta[j] = lo; self.dtheta[j] = 0.0
            elif self.theta[j] > hi:
                self.theta[j] = hi; self.dtheta[j] = 0.0
        return self.theta.copy()


# ─────────────────────────────────────────────────────────────────────────────
# Prosthetic Environment
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ProstheticState:
    theta:          np.ndarray   # (3,) joint angles
    dtheta:         np.ndarray   # (3,) angular velocities
    ee_pos:         np.ndarray   # (3,) end-effector position
    target_pos:     np.ndarray   # (3,) current task target
    distance:       float        # EE-to-target distance (m)
    t:              float        # simulation time (s)
    task_complete:  bool = False


class ProstheticEnvironment:
    """
    Simulated 3-DOF prosthetic arm environment for RL training.

    Observation space (13,):
      [theta(3), dtheta(3), ee_pos(3), target_pos(3), distance(1)]

    Action space (3,) ∈ [−1, 1]:
      Normalised joint torques scaled to physiological range.

    Parameters
    ----------
    task         : 'reach' | 'grasp' | 'wave'
    dt           : Simulation timestep (s)
    max_steps    : Episode length
    target_radius: Task success radius (m)
    """

    OBS_DIM    = 13
    ACTION_DIM = 3
    MAX_TORQUE = np.array([15.0, 10.0, 3.0])  # Nm per joint (physiological)
    SUCCESS_R  = 0.05   # 5 cm success radius

    def __init__(self, task: str = 'reach', dt: float = 0.02,
                 max_steps: int = 200, seed: int = 42):
        self.task      = task
        self.dt        = dt
        self.max_steps = max_steps
        self.rng       = np.random.default_rng(seed)
        self.dynamics  = JointDynamics(dt=dt)
        self._step_count = 0
        self._target   = np.zeros(3)
        self._prev_dist = 1.0
        self._prev_theta = np.zeros(3)

    def reset(self) -> np.ndarray:
        """Reset environment and return initial observation."""
        init_theta = np.array([0.0, math.pi / 4, 0.0])
        self.dynamics.reset(init_theta)
        self._step_count = 0
        self._target = self._sample_target()
        ee = forward_kinematics(self.dynamics.theta)
        self._prev_dist  = float(np.linalg.norm(ee - self._target))
        self._prev_theta = self.dynamics.theta.copy()
        return self._get_obs()

    def _sample_target(self) -> np.ndarray:
        """Sample a reachable target within workspace."""
        # Workspace radius ≈ L_upper + L_lower + L_hand ≈ 0.66 m
        # Sample in reachable cone
        if self.task == 'wave':
            # Fixed target for wrist trajectory
            return np.array([0.40, 0.10, 0.0], dtype=np.float32)
        r   = self.rng.uniform(0.25, 0.55)
        ang = self.rng.uniform(-0.5, 1.2)   # shoulder angle range
        z   = self.rng.uniform(-0.1, 0.15)
        return np.array([r * math.cos(ang),
                          r * math.sin(ang), z], dtype=np.float32)

    def _get_obs(self) -> np.ndarray:
        """Return 13-dim observation vector."""
        ee   = forward_kinematics(self.dynamics.theta)
        dist = float(np.linalg.norm(ee - self._target))
        return np.concatenate([
            self.dynamics.theta,
            self.dynamics.dtheta,
            ee,
            self._target,
            [dist],
        ]).astype(np.float32)

    def step(self, action: np.ndarray
             ) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Apply action, advance simulation, compute reward.

        Parameters
        ----------
        action : (3,) normalised torques ∈ [−1, 1]

        Returns
        -------
        obs, reward, done, info
        """
        torques = np.clip(action, -1.0, 1.0) * self.MAX_TORQUE
        self.dynamics.step(torques)
        self._step_count += 1

        ee   = forward_kinematics(self.dynamics.theta)
        dist = float(np.linalg.norm(ee - self._target))
        reached = dist <= self.SUCCESS_R

        # Reward components
        r_dist       = -0.5  * dist                                   # distance
        r_approach   =  0.3  * (self._prev_dist - dist)               # approach bonus
        r_smooth     = -0.05 * float(np.sum((self.dynamics.theta -     # smoothness
                                              self._prev_theta)**2))
        r_energy     = -0.01 * float(np.linalg.norm(torques))         # energy
        r_terminal   =  5.0  if reached else 0.0                      # success

        reward = r_dist + r_approach + r_smooth + r_energy + r_terminal
        done   = reached or (self._step_count >= self.max_steps)

        self._prev_dist  = dist
        self._prev_theta = self.dynamics.theta.copy()

        obs  = self._get_obs()
        info = {
            'distance': dist,
            'reached':  reached,
            'step':     self._step_count,
            'ee_pos':   ee.tolist(),
            'theta_deg': (self.dynamics.theta * 180 / math.pi).tolist(),
        }
        return obs, float(reward), done, info

    def run_episode(self, agent=None, render: bool = False
                    ) -> dict:
        """
        Run a full episode. If *agent* is None, uses random policy.

        Returns episode summary dict.
        """
        obs    = self.reset()
        total_r = 0.0
        min_dist = 1e9
        traj   = []

        for step in range(self.max_steps):
            if agent is None:
                action = self.rng.uniform(-0.3, 0.3, size=3).astype(np.float32)
            else:
                action, _, _ = agent.select_action(obs)

            obs, r, done, info = self.step(action)
            total_r   += r
            min_dist   = min(min_dist, info['distance'])
            traj.append({'step': step, 'dist': info['distance'],
                          'ee': info['ee_pos']})
            if done:
                break

        return {
            'total_reward': total_r,
            'min_distance': min_dist,
            'success':      info['reached'],
            'steps':        self._step_count,
            'trajectory':   traj,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Standalone demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('='*60)
    print('Prosthetic Arm Simulation Environment — Standalone Demo')
    print('='*60)

    np.random.seed(42)
    env = ProstheticEnvironment(task='reach', dt=0.02,
                                 max_steps=200, seed=42)

    print('\n[1] Observation/Action space ...')
    obs = env.reset()
    print(f'    Obs dim: {len(obs)}  (expected {env.OBS_DIM})')
    print(f'    Action dim: {env.ACTION_DIM}')
    print(f'    Target: {env._target.round(3)}')
    print(f'    Initial EE: {forward_kinematics(env.dynamics.theta).round(3)}')

    print('\n[2] Random policy episode ...')
    result = env.run_episode(agent=None)
    print(f'    Total reward: {result["total_reward"]:.3f}')
    print(f'    Min dist to target: {result["min_distance"]*100:.1f} cm')
    print(f'    Success: {result["success"]}')
    print(f'    Steps: {result["steps"]}')

    print('\n[3] Forward kinematics test ...')
    for angles_deg in [[0,0,0], [30,45,0], [60,90,30]]:
        angles_rad = np.array(angles_deg) * math.pi / 180
        ee = forward_kinematics(angles_rad)
        r  = float(np.linalg.norm(ee))
        print(f'    Angles {angles_deg}° → EE={ee.round(3)}  ‖EE‖={r:.3f}m')

    print('\n[4] Forward dynamics test ...')
    kin = JointDynamics(dt=0.02)
    kin.reset()
    for _ in range(20):
        theta = kin.step(np.array([5.0, 3.0, 0.5]))
    print(f'    After 20 steps: θ={theta * 180/math.pi} deg')

    print('\n' + '='*60)
    print('Prosthetic Environment COMPLETE')
    print('='*60)
