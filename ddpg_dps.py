# ddpg_dps.py — DDPG agent implementing DPS algorithm (Algorithm 1)
# Deep Deterministic Policy Gradient for continuous action control (power-splitting)
# References: Lillicrap et al. 2016, paper Algorithm 1

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from config import ALPHA_A, ALPHA_C, GAMMA, BATCH_SIZE, REPLAY_CAPACITY

device = torch.device("cpu")

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
            nn.Sigmoid()  # action scaled 0..1 (power split fraction)
        )
    def forward(self, x): return self.net(x)

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )
    def forward(self, s, a): return self.net(torch.cat([s, a], dim=1))

class DDPGAgent:
    def __init__(self, state_dim, action_dim, tau=0.005):
        self.actor = Actor(state_dim, action_dim).to(device)
        self.actor_target = Actor(state_dim, action_dim).to(device)
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=ALPHA_A)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=ALPHA_C)
        self.replay = deque(maxlen=REPLAY_CAPACITY)
        self.tau = tau
        self._hard_update()
    def _hard_update(self):
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
    def _soft_update(self):
        for param, target in zip(self.actor.parameters(), self.actor_target.parameters()):
            target.data.copy_(self.tau*param.data + (1-self.tau)*target.data)
        for param, target in zip(self.critic.parameters(), self.critic_target.parameters()):
            target.data.copy_(self.tau*param.data + (1-self.tau)*target.data)
    def store(self, s,a,r,s2,done): self.replay.append((s,a,r,s2,done))
    def act(self, s, noise=0.05):
        s_t = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad(): a = self.actor(s_t).cpu().numpy()[0]
        a = a + np.random.normal(scale=noise, size=a.shape)
        return np.clip(a, 0.0, 1.0)
    def train(self):
        """
        Train DDPG agent on a mini-batch from replay buffer.
        
        Updates:
        1. Critic Q-network: MSE loss on Bellman target (eq 46)
        2. Actor μ-network: policy gradient using critic feedback
        3. Soft update of target networks: θ_target ← τ*θ + (1-τ)*θ_target
        
        Includes gradient clipping for stability.
        """
        # Allow training with whatever samples are available (warm-start)
        if len(self.replay) == 0:
            return

        # Use up to BATCH_SIZE samples; if fewer are available, use them
        batch_size = min(BATCH_SIZE, len(self.replay))
        if batch_size < BATCH_SIZE:
            # Helpful debug: indicate warm-start training with smaller batch
            # (this avoids waiting for buffer to fill completely before any update)
            # print(f"[ddpg] warm-start training with batch_size={batch_size}")
            pass

        batch = random.sample(self.replay, batch_size)
        s, a, r, s2, done = zip(*batch)
        
        # Convert to tensors
        s = torch.tensor(np.array(s), dtype=torch.float32, device=device)
        a = torch.tensor(np.array(a), dtype=torch.float32, device=device)
        r = torch.tensor(np.array(r), dtype=torch.float32, device=device).unsqueeze(1)
        s2 = torch.tensor(np.array(s2), dtype=torch.float32, device=device)
        done_mask = torch.tensor(np.array(done), dtype=torch.float32, device=device).unsqueeze(1)
        
        # ===== Critic Update =====
        # Compute target Q-value: y = r + (1-done)*γ*Q_target(s', a_target(s'))
        with torch.no_grad():
            a2 = self.actor_target(s2)  # target actor action
            q2 = self.critic_target(s2, a2)  # target critic value
            y = r + (1.0 - done_mask) * GAMMA * q2
        
        # Compute critic loss: MSE(Q(s,a), y)
        q = self.critic(s, a)
        critic_loss = nn.MSELoss()(q, y)
        
        # Critic gradient step with clipping
        self.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_opt.step()
        
        # ===== Actor Update =====
        # Actor loss: -E[Q(s, μ(s))] (policy gradient)
        a_pred = self.actor(s)
        actor_loss = -self.critic(s, a_pred).mean()
        
        # Actor gradient step with clipping
        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_opt.step()
        
        # ===== Soft Target Update =====
        # θ_target ← τ*θ + (1-τ)*θ_target
        self._soft_update()
