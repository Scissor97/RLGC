import copy
import numpy as np
import torch
from torch.distributions import Categorical


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.manual_seed(1)


class PixelWiseA3C_InnerState:
    def __init__(
        self,
        model,
        optimizer,
        batch_size,
        t_max,
        gamma,
        beta=1e-2,
        phi=lambda x: x,
        pi_loss_coef=1.0,
        v_loss_coef=0.5,
        average_reward_tau=1e-2,
        act_deterministically=False,
        average_entropy_decay=0.999,
        average_value_decay=0.999,
    ):
        self.shared_model = model.to(device)
        self.model = copy.deepcopy(self.shared_model).to(device)
        self.model.train()
        self.shared_model.train()

        self.optimizer = optimizer
        self.batch_size = batch_size

        self.t_max = t_max
        self.gamma = gamma
        self.beta = beta
        self.phi = phi
        self.pi_loss_coef = pi_loss_coef
        self.v_loss_coef = v_loss_coef
        self.average_reward_tau = average_reward_tau
        self.act_deterministically = act_deterministically
        self.average_value_decay = average_value_decay
        self.average_entropy_decay = average_entropy_decay

        self.t = 0
        self.t_start = 0
        self.past_action_log_prob = {}
        self.past_action_entropy = {}
        self.past_states = {}
        self.past_rewards = {}
        self.past_values = {}
        self.average_reward = 0

        self.explorer = None
        self.average_value = 0
        self.average_entropy = 0

        self.sync_parameters()

    def sync_parameters(self):
        self.model.load_state_dict(self.shared_model.state_dict())

    def _clear_local_grads(self):
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad.zero_()

    def _copy_grads_to_shared(self):
        shared_params = dict(self.shared_model.named_parameters())
        for name, local_param in self.model.named_parameters():
            shared_param = shared_params[name]
            if local_param.grad is None:
                shared_param.grad = None
            else:
                if shared_param.grad is None:
                    shared_param.grad = local_param.grad.detach().clone()
                else:
                    shared_param.grad.copy_(local_param.grad.detach())

    def _state_to_tensor(self, state):
        if state is None:
            return None
        if isinstance(state, torch.Tensor):
            return state.to(device=device, dtype=torch.float32)
        return torch.as_tensor(state, dtype=torch.float32, device=device)

    def _reward_to_tensor(self, reward):
        return torch.as_tensor(reward, dtype=torch.float32, device=device)

    def _forward_model(self, statevar):
        out = self.model(statevar)
        if isinstance(out, (tuple, list)) and len(out) == 2:
            pout, vout = out
        else:
            raise ValueError(
                "Expected model(state) to return (policy, value), "
                f"but got type={type(out)} with len={len(out) if isinstance(out, (tuple, list)) else 'N/A'}."
            )

        if torch.isnan(pout).any() or torch.isinf(pout).any():
            raise RuntimeError("Policy output contains NaN or Inf.")
        if torch.isnan(vout).any() or torch.isinf(vout).any():
            raise RuntimeError("Value output contains NaN or Inf.")

        # FCN.py already outputs probabilities via softmax(dim=1).
        # Keep a safeguard for non-normalized outputs.
        prob_sum = pout.sum(dim=1, keepdim=True)
        is_prob = torch.all(pout >= 0) and torch.allclose(
            prob_sum, torch.ones_like(prob_sum), atol=1e-4, rtol=1e-4
        )
        if not is_prob:
            pout = torch.softmax(pout, dim=1)

        return pout, vout

    def update(self, statevar):
        assert self.t_start < self.t

        if statevar is None:
            R = torch.zeros_like(self.past_values[self.t - 1])
        else:
            statevar = self._state_to_tensor(statevar)
            with torch.no_grad():
                _, vout = self._forward_model(statevar)
                R = vout.detach()

        pi_loss = 0.0
        v_loss = 0.0

        for i in reversed(range(self.t_start, self.t)):
            R = self.gamma * R + self.past_rewards[i]
            v = self.past_values[i]
            advantage = R - v
            log_prob = self.past_action_log_prob[i]
            entropy = self.past_action_entropy[i]

            pi_loss = pi_loss - log_prob * advantage.detach() - self.beta * entropy
            v_loss = v_loss + 0.5 * (v - R).pow(2)

        total_loss = self.pi_loss_coef * pi_loss + self.v_loss_coef * v_loss
        total_loss = total_loss.mean()

        self.optimizer.zero_grad()
        self._clear_local_grads()
        total_loss.backward()
        self._copy_grads_to_shared()
        self.optimizer.step()
        self.sync_parameters()

        self.past_action_log_prob = {}
        self.past_action_entropy = {}
        self.past_states = {}
        self.past_rewards = {}
        self.past_values = {}
        self.t_start = self.t

    def act_and_train(self, state, reward):
        statevar = self._state_to_tensor(state)

        if self.t > 0:
            self.past_rewards[self.t - 1] = self._reward_to_tensor(reward)

        if self.t - self.t_start == self.t_max:
            self.update(statevar)

        self.past_states[self.t] = statevar
        pout, vout = self._forward_model(statevar)

        p_trans = pout.permute(0, 2, 3, 1).contiguous()
        dist = Categorical(probs=p_trans)

        if self.act_deterministically:
            action = torch.argmax(p_trans, dim=-1)
        else:
            action = dist.sample().detach()

        action_prob = pout.gather(1, action.unsqueeze(1)).clamp_min(1e-8)
        entropy = dist.entropy().unsqueeze(1)

        self.past_action_log_prob[self.t] = action_prob.log()
        self.past_action_entropy[self.t] = entropy
        self.past_values[self.t] = vout
        self.t += 1

        return action.detach().cpu().numpy()

    def stop_episode_and_train(self, state, reward, done=False):
        if self.t > 0:
            self.past_rewards[self.t - 1] = self._reward_to_tensor(reward)

        if done:
            self.update(None)
        else:
            statevar = self._state_to_tensor(state)
            self.update(statevar)

    def act(self, state):
        statevar = self._state_to_tensor(state)
        with torch.no_grad():
            pout, _ = self._forward_model(statevar)
            p_trans = pout.permute(0, 2, 3, 1).contiguous()
            if self.act_deterministically:
                action = torch.argmax(p_trans, dim=-1)
            else:
                dist = Categorical(probs=p_trans)
                action = dist.sample()
        return action.detach().cpu().numpy()
