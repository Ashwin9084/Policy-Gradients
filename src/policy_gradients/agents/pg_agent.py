from typing import Optional, Sequence
import numpy as np
import torch

from policy_gradients.networks.critics import ValueCritic
from policy_gradients.networks.policies import MLPPolicyPG
from policy_gradients.infrastructure import pytorch_util as ptu
from torch import nn


class PGAgent(nn.Module):
    def __init__(
        self,
        ob_dim: int,
        ac_dim: int,
        discrete: bool,
        n_layers: int,
        layer_size: int,
        gamma: float,
        learning_rate: float,
        use_baseline: bool,
        use_reward_to_go: bool,
        baseline_learning_rate: Optional[float],
        baseline_gradient_steps: Optional[int],
        gae_lambda: Optional[float],
        normalize_advantages: bool,
        ppo:bool = False,
        ppo_epochs: Optional[int] = 10,
        ppo_clip: Optional[float] = 0.2,
        ppo_minibatch_size: Optional[int] = 256,
    ):
        super().__init__()

        # create the actor (policy) network
        self.actor = MLPPolicyPG(
            ac_dim, ob_dim, discrete, n_layers, layer_size, learning_rate
        )

        # create the critic (baseline) network, if needed
        if use_baseline:
            self.critic = ValueCritic(
                ob_dim, n_layers, layer_size, baseline_learning_rate
            )
            self.baseline_gradient_steps = baseline_gradient_steps
        else:
            self.critic = None

        # other agent parameters
        self.gamma = gamma
        self.use_reward_to_go = use_reward_to_go
        self.gae_lambda = gae_lambda
        self.normalize_advantages = normalize_advantages
        
        ## PPO parameters
        self.ppo = ppo
        self.ppo_epochs = ppo_epochs
        self.ppo_clip = ppo_clip
        self.ppo_minibatch_size = ppo_minibatch_size

    def update(
        self,
        obs: Sequence[np.ndarray],
        actions: Sequence[np.ndarray],
        rewards: Sequence[np.ndarray],
        terminals: Sequence[np.ndarray],
    ) -> dict:
        """The train step for PG involves updating its actor using the given observations/actions and the calculated
        qvals/advantages that come from the seen rewards.

        Each input is a list of NumPy arrays, where each array corresponds to a single trajectory. The batch size is the
        total number of samples across all trajectories (i.e. the sum of the lengths of all the arrays).
        """

        # step 1: calculate Q values of each (s_t, a_t) point, using rewards (r_0, ..., r_t, ..., r_T)
        q_values: Sequence[np.ndarray] = self._calculate_q_vals(rewards)

        # flatten the per-trajectory lists into single arrays with a leading dimension of batch_size,
        # so everything below is vectorised (trajectory boundaries are kept in `terminals`)
        # list of (T_i, ...) arrays -> one (B, ...) array, where B = Σ T_i
        obs = np.concatenate(obs)
        actions = np.concatenate(actions)
        rewards = np.concatenate(rewards)
        terminals = np.concatenate(terminals)
        q_values = np.concatenate(q_values)

        # step 2: calculate advantages from Q values
        advantages: np.ndarray = self._estimate_advantage(
            obs, rewards, q_values, terminals
        )

        # step 3: use all datapoints (s_t, a_t, adv_t) to update the PG actor/policy
        # vanilla PG: one gradient step per batch; PPO: K epochs of clipped minibatch steps
        
        if not self.ppo:
            info: dict = self.actor.update(obs, actions, advantages)
        else:
            info: dict = self._ppo_actor_update(obs, actions, advantages)
        # step 4: if needed, use all datapoints (s_t, a_t, q_t) to update the PG critic/baseline
        if self.critic is not None:
            # fit V(s) to the Monte Carlo returns, baseline_gradient_steps regression steps per batch
            for _ in range(self.baseline_gradient_steps):
                critic_info = self.critic.update(obs, q_values)

            info.update(critic_info)

        return info

    def _discounted_return(self, rewards: Sequence[float]) -> Sequence[float]:
        """
        Helper function which takes a list of rewards {r_0, r_1, ..., r_t', ... r_T} and returns
        a list where each index t contains sum_{t'=0}^T gamma^t' r_{t'}

        Note that all entries of the output list should be the exact same because each sum is from 0 to T (and doesn't
        involve t)!
        """
        
        T = len(rewards)
        dicounts = self.gamma ** np.arange(T)
        discounted_return = np.sum(dicounts * rewards)  ## we basically calcualte teh sum of the rewards here 

        return np.full(T, discounted_return) ## brodcast the discounted return to all timesteps of a trajectory  
      

    def _discounted_reward_to_go(self, rewards: Sequence[float]) -> Sequence[float]:
        """
        Helper function which takes a list of rewards {r_0, r_1, ..., r_t', ... r_T} and returns a list where the entry
        in each index t is sum_{t'=t}^T gamma^(t'-t) * r_{t'}.
        """
        T = len(rewards)
        rtg = np.zeros(T)
        running = 0.0 
        for t in reversed(range(T)):
            running = rewards[t] + self.gamma * running
            rtg[t] = running
        return rtg
            

    def _calculate_q_vals(self, rewards: Sequence[np.ndarray]) -> Sequence[np.ndarray]:
        """Monte Carlo estimation of the Q function."""

        if not self.use_reward_to_go:
            # Case 1: in trajectory-based PG, we ignore the timestep and instead use the discounted return for the entire
            # trajectory at each point.
            # In other words: Q(s_t, a_t) = sum_{t'=0}^T gamma^t' r_{t'}
            q_values = [self._discounted_return(r) for r in rewards]
        else:
            # Case 2: in reward-to-go PG, we only use the rewards after timestep t to estimate the Q-value for (s_t, a_t).
            # In other words: Q(s_t, a_t) = sum_{t'=t}^T gamma^(t'-t) * r_{t'}
            q_values = [self._discounted_reward_to_go(r) for r in rewards]


        return q_values

    def _estimate_advantage(
        self,
        obs: np.ndarray,
        rewards: np.ndarray,
        q_values: np.ndarray,
        terminals: np.ndarray,
    ) -> np.ndarray:
        """Computes advantages by (possibly) subtracting a value baseline from the estimated Q-values.

        Operates on flat 1D NumPy arrays.
        """
        if self.critic is None:
            # no baseline: the advantage is the Monte Carlo return estimate itself
            advantages = q_values.copy()
        else:
            # baseline: V(s_t) from the critic, (B,) like q_values
            values = ptu.to_numpy(self.critic(ptu.from_numpy(obs)))
            assert values.shape == q_values.shape

            if self.gae_lambda is None:
                # A_t = Q_t - V(s_t)
                advantages = q_values - values
            else:
                # GAE: A_t = delta_t + gamma * lambda * A_{t+1}, computed backwards, cut at episode ends
                batch_size = obs.shape[0]
                # dummy V(s_{T+1}) = 0 and A_{T+1} = 0, so i+1 never goes out of range
                values = np.append(values, [0])
                advantages = np.zeros(batch_size + 1)
                for i in reversed(range(batch_size)):
                    # If step i is the LAST step of its trajectory, there is no
                    # "next state" in this trajectory: values[i+1] belongs to the
                    # NEXT episode's first state (or the dummy 0). Mask it out.
                    not_done = 1.0 - terminals[i]

                    # TD error: one-step surprise
                    delta = rewards[i] + self.gamma * values[i + 1] * not_done - values[i]

                    # backwards recursion, cut at episode boundaries
                    advantages[i] = delta + self.gamma * self.gae_lambda * not_done * advantages[i + 1]

                # remove the dummy entry -> back to length B
                advantages = advantages[:-1]


        # normalise advantages to mean 0, std 1 within the batch
        if self.normalize_advantages:
            advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)

        return advantages
    
    def _ppo_actor_update(self, obs, actions, advantages):
        ##shuffuling for minibatches for k epochs of the minibatch
        
        obs_t = ptu.from_numpy(obs)
        actions_t = ptu.from_numpy(actions)
        advantages_t = ptu.from_numpy(advantages)
        
        
        with torch.no_grad():
            old_dist = self.actor(obs_t)
            old_log_probs = old_dist.log_prob(actions_t.long() if self.actor.discrete else actions_t)
        batch_size = obs_t.shape[0]
        for _ in range(self.ppo_epochs):
            # shuffle the indices for minibatch sampling
            perm = torch.randperm(batch_size, device=obs_t.device)
            
            for start in range(0, batch_size, self.ppo_minibatch_size):
                idx = perm[start:start + self.ppo_minibatch_size]
                info = self.actor.ppo_update(
                    obs_t[idx],
                    actions_t[idx],
                    advantages_t[idx],
                    old_log_probs[idx],
                    self.ppo_clip
                )
        return info