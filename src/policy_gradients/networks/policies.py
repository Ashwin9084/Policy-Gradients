import itertools
from torch import nn
from torch.nn import functional as F
import torch.distributions as D
from torch import optim

import numpy as np
import torch
from torch import distributions

from policy_gradients.infrastructure import pytorch_util as ptu


class MLPPolicy(nn.Module):
    """Base MLP policy, which can take an observation and output a distribution over actions.

    This class should implement the `forward` and `get_action` methods. The `update` method should be written in the
    subclasses, since the policy update rule differs for different algorithms.
    """

    def __init__(
        self,
        ac_dim: int,
        ob_dim: int,
        discrete: bool,
        n_layers: int,
        layer_size: int,
        learning_rate: float,
    ):
        super().__init__()

        if discrete:
            self.logits_net = ptu.build_mlp(
                input_size=ob_dim,
                output_size=ac_dim,
                n_layers=n_layers,
                size=layer_size,
            ).to(ptu.device)
            parameters = self.logits_net.parameters()
        else:
            self.mean_net = ptu.build_mlp(
                input_size=ob_dim,
                output_size=ac_dim,
                n_layers=n_layers,
                size=layer_size,
            ).to(ptu.device)
            self.logstd = nn.Parameter(
                torch.zeros(ac_dim, dtype=torch.float32, device=ptu.device)
            )
            parameters = itertools.chain([self.logstd], self.mean_net.parameters())

        self.optimizer = optim.Adam(
            parameters,
            learning_rate,
        )

        self.discrete = discrete

    @torch.no_grad()  ## this would be used for inference, so we don't need to compute gradients
    def get_action(self, obs: np.ndarray) -> np.ndarray:
        """Takes a single observation (as a numpy array) and returns a single action (as a numpy array)."""
        # now obs dim (obs_dim,) but we want (1, obs_dim) to feed into the network
        obs = ptu.from_numpy(obs[None])  # add a batch dimension
        action = self(obs).sample() ### Sampling from the action distribution
        return ptu.to_numpy(action)[0]  # convert back to numpy array and return
        

    def forward(self, obs: torch.FloatTensor):
        """
        This function defines the forward pass of the network.  You can return anything you want, but you should be
        able to differentiate through it. For example, you can return a torch.FloatTensor. You can also return more
        flexible objects, such as a `torch.distributions.Distribution` object. It's up to you!
        """
        if self.discrete:
            logits = self.logits_net(obs)
            return D.Categorical(logits=logits)  # return a categorical distribution over actions
        else:
            mean = self.mean_net(obs)
            std = torch.exp(self.logstd)  # convert logstd to std
            return D.Independent(D.Normal(mean, std), 1)  # return a multivariate normal distribution over actions
        
    def update(self, obs: np.ndarray, actions: np.ndarray, *args, **kwargs) -> dict:
        """
        Performs one iteration of gradient descent on the provided batch of data. You don't need to implement this
        method in the base class, but you do need to implement it in the subclass.
        """
        raise NotImplementedError


class MLPPolicyPG(MLPPolicy):
    """Policy subclass for the policy gradient algorithm."""

    def update(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        advantages: np.ndarray,
    ) -> dict:
        
        """Implements the policy gradient actor update."""
        obs = ptu.from_numpy(obs)  #(B, obs_dim)
        actions = ptu.from_numpy(actions) #(B,) discrete or (B, ac_dim) continuous
        advantages = ptu.from_numpy(advantages) #(B,) advantages for each action taken

        # policy-gradient surrogate loss: -(log pi(a|s) * A).mean()
        dist = self(obs)  # get the action distribution for the given observations
        if self.discrete:
            # convert to long to match the expected input type for log_prob for categorical distribution
            log_probs = dist.log_prob(actions.long()) 
        else:
            log_probs = dist.log_prob(actions)  # compute the log probabilities of the taken actions
        loss = -(log_probs * advantages).mean()  # compute the policy gradient loss

        
        self.optimizer.zero_grad()  # zero the gradients
        loss.backward()  # compute the gradients
        self.optimizer.step()  # perform an optimizer step

        return {
            "Actor Loss": loss.item(),
        }

    def ppo_update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        advantages: torch.Tensor,
        old_log_probs: torch.Tensor,
        clip_eps:float,
    ):
        dist = self(obs)
        log_probs = dist.log_prob(actions.long() if self.discrete else actions)
        
        ratio = torch.exp(log_probs - old_log_probs)
        
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
        loss = -torch.min(unclipped, clipped).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        
        ##diagnostic information for logging
        ## how far did the policy move from the old policy? (in terms of KL divergence)
        with torch.no_grad():
            approx_kl = (old_log_probs - log_probs).mean().item()
            clipped_frac = (torch.abs(ratio - 1.0) > clip_eps).float().mean().item() # share of samples clipped
        
        return {
            "Actor Loss": loss.item(),
            "Approx KL": approx_kl,
            "Clipped Fraction": clipped_frac,
        }