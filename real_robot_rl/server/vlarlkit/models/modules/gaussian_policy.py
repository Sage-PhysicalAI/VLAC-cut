import torch
import torch.nn as nn


class TanhTransform(torch.distributions.Transform):
    """Tanh bijective transform with log_abs_det_jacobian."""

    domain = torch.distributions.constraints.real
    codomain = torch.distributions.constraints.interval(-1.0, 1.0)
    bijective = True
    sign = +1

    def __init__(self):
        super().__init__(cache_size=1)

    def __call__(self, x):
        return torch.tanh(x)

    def _inverse(self, y):
        y = torch.clamp(y, -0.999999, 0.999999)
        return 0.5 * torch.log((1 + y) / (1 - y))

    def log_abs_det_jacobian(self, x, y):
        return torch.sum(torch.log(1 - y.pow(2) + 1e-7), dim=-1)


class GaussianPolicy(nn.Module):
    """Gaussian policy for SAC actor.

    Input: feature vector -> SquashedNormal -> (actions, log_prob)
    """

    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dims=(128, 128, 128),
        log_std_init=-2.0,
        low=None,
        high=None,
        action_horizon=1,
        learn_std=True,
        layer_norm=True,
        squash=True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self._action_horizon = action_horizon
        self._low = low
        self._high = high
        self._learn_std = bool(learn_std)
        self._squash = bool(squash)

        layers = []
        in_dim = input_dim
        for out_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, out_dim))
            if layer_norm:
                layers.append(nn.LayerNorm(out_dim))
            layers.append(nn.ReLU())
            in_dim = out_dim

        self._shared_net = nn.Sequential(*layers)
        self._mean_layer = nn.Linear(in_dim, output_dim)
        if self._learn_std:
            self._log_std_layer = nn.Linear(in_dim, output_dim)
        else:
            self.register_buffer(
                "_fixed_log_std",
                torch.full((output_dim,), float(log_std_init)),
            )

        self._init_weights(log_std_init)

    def _init_weights(self, log_std_init):
        nn.init.xavier_uniform_(self._mean_layer.weight, gain=0.01)
        nn.init.zeros_(self._mean_layer.bias)
        if self._learn_std:
            nn.init.xavier_uniform_(self._log_std_layer.weight, gain=0.01)
            nn.init.constant_(self._log_std_layer.bias, log_std_init)

    def _action_bounds(self, reference: torch.Tensor):
        if self._low is None or self._high is None:
            return None
        low = torch.as_tensor(self._low, device=reference.device, dtype=reference.dtype)
        high = torch.as_tensor(self._high, device=reference.device, dtype=reference.dtype)
        scale = (high - low) / 2.0
        shift = (high + low) / 2.0
        return scale, shift

    def _scale_action(self, action: torch.Tensor) -> torch.Tensor:
        bounds = self._action_bounds(action)
        if bounds is None:
            return action
        scale, shift = bounds
        return action * scale + shift

    def _clip_action(self, action: torch.Tensor) -> torch.Tensor:
        if self._low is None or self._high is None:
            return action
        low = torch.as_tensor(
            self._low,
            device=action.device,
            dtype=action.dtype,
        )
        high = torch.as_tensor(
            self._high,
            device=action.device,
            dtype=action.dtype,
        )
        return torch.maximum(torch.minimum(action, high), low)

    def _log_scale_correction_per_dim(self, y: torch.Tensor) -> torch.Tensor:
        bounds = self._action_bounds(y)
        if bounds is None:
            return torch.zeros_like(y)
        scale, _ = bounds
        return torch.log(torch.abs(scale) * torch.ones_like(y))

    def forward(
        self,
        features,
        deterministic=False,
        target_actions=None,
        return_per_dim_log_prob=False,
    ):
        """Sample actions with reparameterization trick.

        Must go through __call__ (not .sample()) when FSDP-wrapped,
        so that FSDP hooks refresh parameter views after optimizer steps.

        Returns:
            action: [B, action_horizon, output_dim]
            log_prob: [B], or [B, output_dim] when requested
        """
        h = self._shared_net(features)
        mean = self._mean_layer(h)
        if self._learn_std:
            log_std = torch.clamp(self._log_std_layer(h), -20, 2)
        else:
            log_std = self._fixed_log_std.to(
                device=mean.device,
                dtype=mean.dtype,
            ).expand_as(mean)
        std = torch.exp(log_std)

        if target_actions is not None:
            return self._log_prob_from_params(
                mean,
                std,
                target_actions,
                return_per_dim=return_per_dim_log_prob,
            )

        if deterministic:
            action = (
                self._scale_action(torch.tanh(mean))
                if self._squash
                else self._clip_action(mean)
            )
            per_dim_log_prob = torch.zeros_like(mean)
        else:
            normal = torch.distributions.Normal(mean, std)
            x_t = normal.rsample()
            per_dim_log_prob = normal.log_prob(x_t)
            if self._squash:
                y_t = torch.tanh(x_t)
                per_dim_log_prob -= torch.log(1 - y_t.pow(2) + 1e-7)
                per_dim_log_prob -= self._log_scale_correction_per_dim(y_t)
                action = self._scale_action(y_t)
            else:
                action = self._clip_action(x_t)
        log_prob = (
            per_dim_log_prob
            if return_per_dim_log_prob
            else per_dim_log_prob.sum(dim=-1)
        )

        # Expand to action_horizon: [B, output_dim] -> [B, action_horizon, output_dim]
        action = action.unsqueeze(1).repeat(1, self._action_horizon, 1)

        return action, log_prob

    def log_prob(self, features, actions):
        """Evaluate log pi(actions | features) for squashed Gaussian actions."""
        return self(features, target_actions=actions)

    def _log_prob_from_params(
        self,
        mean,
        std,
        actions,
        *,
        return_per_dim=False,
    ):
        if actions.dim() == 3 and actions.shape[1] == 1:
            actions = actions.squeeze(1)
        elif actions.dim() > 2:
            actions = actions.reshape(actions.shape[0], -1)

        if not self._squash:
            return_per_dim_log_prob = torch.distributions.Normal(
                mean,
                std,
            ).log_prob(actions)
            if return_per_dim:
                return return_per_dim_log_prob
            return return_per_dim_log_prob.sum(dim=-1)

        y = actions
        log_scale = self._log_scale_correction_per_dim(y)
        if self._low is not None and self._high is not None:
            scale, shift = self._action_bounds(actions)
            y = (actions - shift) / scale

        y = torch.clamp(y, -0.999999, 0.999999)
        x = 0.5 * torch.log((1 + y) / (1 - y))
        normal = torch.distributions.Normal(mean, std)
        per_dim_log_prob = normal.log_prob(x)
        per_dim_log_prob -= torch.log(1 - y.pow(2) + 1e-7)
        per_dim_log_prob -= log_scale
        if return_per_dim:
            return per_dim_log_prob
        return per_dim_log_prob.sum(dim=-1)
