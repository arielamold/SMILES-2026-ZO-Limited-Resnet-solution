from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn


class ZeroOrderOptimizer:
    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-2,
        eps: float = 1e-3,
        perturbation_mode: str = "gaussian",
    ) -> None:
        self.model = model
        self.lr = lr
        self.eps = eps
        self.perturbation_mode = perturbation_mode

        # Tune only the final classification head
        self.layer_names: list[str] = ["fc.weight", "fc.bias"]

    def _active_params(self) -> dict[str, nn.Parameter]:
        named = dict(self.model.named_parameters())

        missing = [n for n in self.layer_names if n not in named]
        if missing:
            raise KeyError(
                f"The following layer names were not found in the model: {missing}. "
                f"Use [n for n, _ in model.named_parameters()] to inspect valid names."
            )

        return {n: named[n] for n in self.layer_names}

    def _estimate_grad(
        self,
        loss_fn: Callable[[], float],
        params: dict[str, nn.Parameter],
    ) -> dict[str, torch.Tensor]:
        """
        SPSA estimator
        If perturbs all active parameters simultaneously:
            f_plus  = f(x+eps*u)
            f_minus = f(x-eps*u)
        Then:
            grad ~= (f_plus-f_minus)/(2*eps)*u
        """

        grads: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            directions: dict[str, torch.Tensor] = {}
            # direction +/-1 chosen randomly for every parameter
            for name, param in params.items():
                directions[name] = torch.sign(torch.randn_like(param))
            # Evaluate f(x+eps*u)
            for name, param in params.items():
                param.data.add_(self.eps*directions[name])
            f_plus = loss_fn()
            # Evaluate f(x-eps*u)
            for name, param in params.items():
                param.data.sub_(2.0*self.eps*directions[name])
            f_minus = loss_fn()
            # Restore original parameters
            for name, param in params.items():
                param.data.add_(self.eps*directions[name])
            # Shared directional derivative
            scale = (f_plus-f_minus)/(2.0*self.eps)
            for name, param in params.items():
                grads[name]=scale*directions[name]
        return grads

    def _update_params(
        self,
        params: dict[str, nn.Parameter],
        grads: dict[str, torch.Tensor],
    ) -> None:
        """
        Gradient-free update with gradient clipping.
        """

        max_norm = 1.0

        with torch.no_grad():
            for name, param in params.items():
                grad = grads[name]

                grad_norm = grad.norm()
                if grad_norm > max_norm:
                    grad = grad * (max_norm / (grad_norm + 1e-12))

                param.data.sub_(self.lr * grad)

    def step(self, loss_fn: Callable[[], float]) -> float:
        params = self._active_params()

        with torch.no_grad():
            loss_before = loss_fn()

        grads = self._estimate_grad(loss_fn, params)
        self._update_params(params, grads)

        return float(loss_before)
