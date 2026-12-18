import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch.distributions import Gumbel

from krait_ml.torch_blocks.model_block import TorchModelBlock, get_activation_function


class GumbelSigmoidDiscretizer(TorchModelBlock):
    def __init__(
        self, in_shape: tuple, params, learnable_temp=False, use_st=True
    ) -> None:
        super().__init__(in_shape, in_shape)

        if learnable_temp:
            self.temp = nn.Parameter(torch.tensor([params.get("start_temp", 1.0)]))
        else:
            self.temp = torch.tensor(params.get("start_temp", 1.0))

        self.use_st = use_st
        self.deterministic = False

    def deterministic_inference(self, deterministic=True):
        self.deterministic = deterministic

    def sample_gumbel_diff(
        self, shape, eps=1e-20
    ):  # Explained in https://github.com/yandexdataschool/gumbel_lstm/blob/master/gumbel_sigmoid.py
        # g = -log(-log(u))
        # g_1 - g_2 = -log(-log(u1)) + log(-log(u2))
        # = log(-log(u2)) - log(-log(u1))
        # = log(-log(u2)/-log(u1))
        # = log(log(u2)/log(u1))

        u1 = torch.rand(shape)
        u2 = torch.rand(shape)
        diff = torch.log(torch.log(u2 + eps) / torch.log(u1 + eps) + eps)
        return diff

    def _gumbel_sigmoid_samples(self, logits):
        g = self.sample_gumbel_diff(logits.shape)
        g = g.to(logits.device)
        y = (g + logits) / self.temp
        return torch.sigmoid(y)

    def forward(
        self, input_logits
    ):  # See: https://github.com/alper111/attentive-deepsym/blob/main/blocks.py
        if self.deterministic:
            assert not self.training
            y_deterministic = torch.sigmoid(input_logits)
            return y_deterministic.round()

        y_sampled = self._gumbel_sigmoid_samples(input_logits)

        if not self.use_st:
            return y_sampled

        y_hard = y_sampled.round()  # Kills the gradient

        if not self.training:  # Torch eval mode api
            return y_hard

        ret = (
            y_hard - y_sampled
        ).detach() + y_sampled  # So we do the straight through trick
        return ret

    def entropies(self, logits):
        probs = torch.sigmoid(logits)
        entropies = nn.functional.binary_cross_entropy_with_logits(
            logits, probs, reduction="none"
        )
        return entropies


class GumbelSoftmaxDiscretizer(TorchModelBlock):
    def __init__(
        self,
        in_shape: tuple,
        params,
        learnable_temp=False,
        use_st=True,
    ):
        assert len(in_shape) == 2, (
            "in_shape must be of length 2: (n_variables, n_classes)"
        )
        assert in_shape[0] > 0, "n_variables must be > 0"
        assert in_shape[1] > 1, "n_classes must be > 1"
        assert not learnable_temp, "Learnable temp is deprecated!"

        super().__init__(in_shape, in_shape)

        self.n_variables = in_shape[0]
        self.n_classes = in_shape[1]

        self.temp = params.get("start_temp", 1.0)

        self.use_st = use_st
        self.deterministic = False

    def deterministic_inference(self, deterministic=True):
        self.deterministic = deterministic

    def forward(self, input_logits):
        logits_shaped = input_logits.view(
            *input_logits.shape[:-1], self.n_variables, self.n_classes
        )

        if self.deterministic:
            assert not self.training
            argmax = torch.argmax(logits_shaped, dim=-1)
            one_hot = F.one_hot(argmax, num_classes=logits_shaped.shape[-1]).float()
            return one_hot.view(input_logits.shape)

        y_sampled = F.gumbel_softmax(
            logits_shaped, tau=self.temp, hard=self.use_st, dim=-1
        )
        y_ret = y_sampled.view(input_logits.shape)
        return y_ret

    def entropies(self, logits):
        logits_shaped = logits.view(
            *logits.shape[:-1], self.n_variables, self.n_classes
        )
        probs = F.softmax(logits_shaped, dim=-1)
        entropies = -torch.sum(probs * torch.log(probs + 1e-20), dim=-1)
        return entropies


class StraightThroughFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return (x > 0).float()

    @staticmethod
    def backward(ctx, grad):
        return grad.clamp(-1.0, 1.0)


class STLayer(TorchModelBlock):
    def __init__(self, in_shape: tuple, params):
        super().__init__(in_shape, in_shape)
        self.func = StraightThroughFunc.apply

    def forward(self, x):
        return self.func(x)
