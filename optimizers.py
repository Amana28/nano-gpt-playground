# copy dependencies from transformers/optimization.py
import math
import warnings
from typing import Callable, Iterable, Tuple

import torch
from torch import nn
from torch.optim import Optimizer

from transformers.utils.versions import require_version

class Adam(Optimizer):
    """
    Implements Adam algorithm
    Parameters:
        params (`Iterable[nn.parameter.Parameter]`):
            Iterable of parameters to optimize or dictionaries defining parameter groups.
        lr (`float`, *optional*, defaults to 0.001):
            The base learning rate to use.
        betas (`Tuple[float,float]`, *optional*, defaults to `(0.9, 0.999)`):
            beta parameters (b1, b2) for first moment (m) and second moment (v) EMAs.
        eps (`float`, *optional*, defaults to 1e-06):
            epsilon for numerical stability.
        correct_bias (`bool`, *optional*, defaults to `True`):
            Whether or not to correct bias
    """

    def __init__(
            self,
            params: Iterable,
            lr: float = 1e-3,
            betas: Tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-6,
            correct_bias: bool = True,
    ):
        # some basic checks
        require_version("torch>=1.5.0")  # add_ with alpha
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr} - should be >= 0.0")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[0]} - should be in [0.0, 1.0)")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[1]} - should be in [0.0, 1.0)")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps} - should be >= 0.0")
        
        defaults = {"lr": lr, "betas": betas, "eps": eps, "correct_bias": correct_bias}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable = None):
        """
        Performs a single optimization step.

        Arguments:
            closure (`Callable`, *optional*): A closure that reevaluates the model and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()
        
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad # the parameter's gradient
                state = self.state[p] # the parameter's state

                if "step" not in state:
                    # this is the first step
                    # initialize the step count
                    state["step"] = 0
                    # initialize the momentum and stepsizes m, v
                    state["grads_ema"] = torch.zeros_like(p.data)
                    state["squared_grads_ema"] = torch.zeros_like(p.data)
            
                state["step"] += 1

                # update the momentum and stepsizes m, v
                beta1, beta2 = group["betas"]
                grads_ema = state["grads_ema"]
                grads_ema.mul_(beta1).add_(grad, alpha=(1.0 - beta1))
                squared_grads_ema = state["squared_grads_ema"]
                squared_grads_ema.mul_(beta2).add_(grad**2, alpha=(1.0 - beta2))

                # bias correction
                step_size = group["lr"]
                if group["correct_bias"]:
                    # incorporate the bias corrections into the step size
                    bias_correction1 = 1.0 - beta1 ** state["step"]
                    bias_correction2 = 1.0 - beta2 ** state["step"]
                    step_size = step_size * math.sqrt(bias_correction2) / bias_correction1

                # update the parameters
                p.addcdiv_(grads_ema, squared_grads_ema.sqrt().add_(group["eps"]), value=-step_size)

        return loss

class AdamSN(Optimizer):
    """
    Implements Adam algorithm with Subset Norm (SN) variant.
    Parameters:
        params (`Iterable[nn.parameter.Parameter]`):
            Iterable of parameters to optimize or dictionaries defining parameter groups.
            The parameters are grouped into two groups: those with param_type = linear (for which we use row-wise step sizes),
            and those with param_type = regular (for which we use the per-coordinate step sizes).
        lr (`float`, *optional*, defaults to 0.001):
            The base learning rate to use.
        betas (`Tuple[float,float]`, *optional*, defaults to `(0.9, 0.999)`):
            beta parameters (b1, b2) for momentum and step size EMAs.
        eps (`float`, *optional*, defaults to 1e-06):
            epsilon for numerical stability.
        correct_bias (`bool`, *optional*, defaults to `True`):
            Whether or not to correct bias
    Base step sizes:
        As in the Adam implementation above, we will use an additional base step size (lr) for the update, i.e.:
            x' = x - lr * m / (sqrt(v) + eps)
        For the subset norm variant, we will need to increase the provided lr by sqrt(size of the subset), as follows:
        for group in self.param_groups:
            for p in group["params"]:
                if group.get("param_type") == "linear":
                    lr = group["lr"]
                    # increase the step size by sqrt(row dimension)
                    lr = lr * math.sqrt(p.size(dim=1))
    """
    def __init__(
            self,
            params: Iterable,
            lr: float = 1e-3,
            betas: Tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-6,
            correct_bias: bool = True,
    ):
        # some basic checks
        require_version("torch>=1.5.0")  # add_ with alpha
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr} - should be >= 0.0")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[0]} - should be in [0.0, 1.0)")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[1]} - should be in [0.0, 1.0)")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps} - should be >= 0.0")
        
        defaults = {"lr": lr, "betas": betas, "eps": eps, "correct_bias": correct_bias}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable = None):
        """
        Performs a single optimization step.

        Arguments:
            closure (`Callable`, *optional*): A closure that reevaluates the model and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()
        
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                if "step" not in state:
                    # this is the first step
                    # initialize the step count
                    state["step"] = 0
                    # initialize the momentum and stepsizes m, v
                    state["grads_ema"] = torch.zeros_like(p.data)
                    
                    # Second moment storage depends on param_type
                    if group.get("param_type") == "linear" and p.dim() == 2:
                        # For linear params use row-wise step sizes 
                        m = p.size(0)  # number of rows
                        state["squared_grads_ema"] = torch.zeros(m, device=p.device, dtype=p.dtype)
                    else:
                        # Regular per-coordinate storage
                        state["squared_grads_ema"] = torch.zeros_like(p.data)
            
                state["step"] += 1

                # Update momentum 
                beta1, beta2 = group["betas"]
                grads_ema = state["grads_ema"]
                grads_ema.mul_(beta1).add_(grad, alpha=(1.0 - beta1))
                
                squared_grads_ema = state["squared_grads_ema"]
                
                # Update second moment based on param_type
                if group.get("param_type") == "linear" and p.dim() == 2:
                    # Row-wise SN -- sum across columns (dim=1)
                    grad_squared_sum = (grad ** 2).sum(dim=1)  # shape: (m,)
                    
                    # EMA update
                    squared_grads_ema.mul_(beta2).add_(grad_squared_sum, alpha=(1.0 - beta2))
                    
                    # Expand back for the update
                    v_hat = squared_grads_ema.unsqueeze(1).expand_as(p)
                else:
                    # Regular per-coordinate update
                    squared_grads_ema.mul_(beta2).add_(grad ** 2, alpha=(1.0 - beta2))
                    v_hat = squared_grads_ema

                # Calculate step size
                step_size = group["lr"]
                
                # "increase the step size by sqrt(row dimension)"
                if group.get("param_type") == "linear" and p.dim() == 2:
                    n = p.size(1)  # number of columns (row dimension)
                    step_size = step_size * math.sqrt(n)
                
                # Bias correction 
                if group["correct_bias"]:
                    bias_correction1 = 1.0 - beta1 ** state["step"]
                    bias_correction2 = 1.0 - beta2 ** state["step"]
                    step_size = step_size * math.sqrt(bias_correction2) / bias_correction1

                # Update parameters
                p.addcdiv_(grads_ema, v_hat.sqrt().add_(group["eps"]), value=-step_size)

        return loss

    
class Adafactor(Optimizer):
    """
    Implements Adafactor algorithm
    Parameters:
         params (`Iterable[nn.parameter.Parameter]`):
            Iterable of parameters to optimize or dictionaries defining parameter groups.
            The parameters are grouped into two groups: 
                those with param_type = linear (for which we use the Adafactor update with no momentum and factorized step sizes),
                and those with param_type = regular (for which we use the Adam update).
        lr (`float`, *optional*, defaults to 0.001):
            The base learning rate to use.
        betas (`Tuple[float,float]`, *optional*, defaults to `(0.9, 0.999)`):
            beta parameters (b1, b2) for momentum and step size EMAs.
        eps (`float`, *optional*, defaults to 1e-06):
            epsilon for numerical stability.
        correct_bias (`bool`, *optional*, defaults to `True`):
            Whether or not to correct bias
    """
    def __init__(
            self,
            params: Iterable,
            lr: float = 1e-3,
            betas: Tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-6,
            correct_bias: bool = True,
    ):
        # Basic checks
        require_version("torch>=1.5.0")
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr} - should be >= 0.0")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[0]} - should be in [0.0, 1.0)")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[1]} - should be in [0.0, 1.0)")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps} - should be >= 0.0")
        
        defaults = {"lr": lr, "betas": betas, "eps": eps, "correct_bias": correct_bias}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable = None):
        """
        Performs a single optimization step.

        Arguments:
            closure (`Callable`, *optional*): A closure that reevaluates the model and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()
        
        for group in self.param_groups:
            param_type = group.get("param_type", "regular")
            
            for p in group["params"]:
                if p.grad is None:
                    continue
                    
                grad = p.grad
                state = self.state[p]

                
                if "step" not in state:
                    # this is the first step
                    # initialize the step count
                    state["step"] = 0
                    
                    if param_type == "regular":
                        # Regular Adam implementation
                        state["grads_ema"] = torch.zeros_like(p.data)
                        state["squared_grads_ema"] = torch.zeros_like(p.data)
                    else:  # param_type == "linear"
                        # Adafactor -- factored second moment 
                        # No momentum for linear params 
                        if p.dim() == 2:  # Matrix parameter
                            state["row_sum"] = torch.zeros(p.size(0), device=p.device, dtype=p.dtype)
                            state["col_sum"] = torch.zeros(p.size(1), device=p.device, dtype=p.dtype)
                        else:  
                            state["squared_grads_ema"] = torch.zeros_like(p.data)
                
                state["step"] += 1
                beta1, beta2 = group["betas"]
                
                if param_type == "regular":
                    # Regular Adam update
                    grads_ema = state["grads_ema"]
                    grads_ema.mul_(beta1).add_(grad, alpha=(1.0 - beta1))
                    
                    squared_grads_ema = state["squared_grads_ema"]
                    squared_grads_ema.mul_(beta2).add_(grad**2, alpha=(1.0 - beta2))
                    
                    # Bias correction
                    step_size = group["lr"]
                    if group["correct_bias"]:
                        bias_correction1 = 1.0 - beta1 ** state["step"]
                        bias_correction2 = 1.0 - beta2 ** state["step"]
                        step_size = step_size * math.sqrt(bias_correction2) / bias_correction1
                    
                    # Update parameters
                    p.addcdiv_(grads_ema, squared_grads_ema.sqrt().add_(group["eps"]), value=-step_size)
                
                else:  
                    # Adafactor update 
                    if p.dim() == 2:
                        # Use factored second moment estimation
                        grad_squared = grad ** 2
                        
                
                        row_sum = state["row_sum"]
                        col_sum = state["col_sum"]
                        
                        
                        row_sum.mul_(beta2).add_(grad_squared.sum(dim=1), alpha=(1.0 - beta2))
                        col_sum.mul_(beta2).add_(grad_squared.sum(dim=0), alpha=(1.0 - beta2))
                        total_sum = row_sum.sum()
                        
                        # Compute approximated second moment for each element
                        approx_second_moment = torch.outer(row_sum, col_sum) / (total_sum + group["eps"])
                        
                        # Bias correction (same as Adam)
                        step_size = group["lr"]
                        if group["correct_bias"]:
                            bias_correction2 = 1.0 - beta2 ** state["step"]
                            approx_second_moment = approx_second_moment / bias_correction2
                        
                        # Update parameters (no momentum)
                        p.addcdiv_(grad, approx_second_moment.sqrt().add_(group["eps"]), value=-step_size)
                    
                    else:
                        # Vector or scalar: use regular second moment (no factorization possible)
                        squared_grads_ema = state["squared_grads_ema"]
                        squared_grads_ema.mul_(beta2).add_(grad**2, alpha=(1.0 - beta2))
                        
                        step_size = group["lr"]
                        if group["correct_bias"]:
                            bias_correction2 = 1.0 - beta2 ** state["step"]
                            step_size = step_size * math.sqrt(bias_correction2)
                        
                        # No momentum, just use gradient directly
                        p.addcdiv_(grad, squared_grads_ema.sqrt().add_(group["eps"]), value=-step_size)
        
        return loss