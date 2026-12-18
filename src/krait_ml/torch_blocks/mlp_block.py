import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

import numpy as np

from krait_ml.torch_blocks.model_block import TorchModelBlock, get_activation_function


class MlpBlock(TorchModelBlock):

    def __init__(self, in_shape, out_shape, hidden_dims, activations, params):
        super().__init__(in_shape, out_shape)

        self.hidden_dims = hidden_dims

        assert len(hidden_dims) + 1 == len(activations)
        self._activation_names = activations
        self._activations = nn.ModuleList([get_activation_function(ref_name) for ref_name in activations])
        self._linears = nn.ModuleList()

        in_dim = in_shape[0]
        for hidden_dim in hidden_dims:
            self._linears.append(nn.Linear(in_dim, hidden_dim))
            in_dim = hidden_dim
        self._linears.append(nn.Linear(in_dim, out_shape[0]))

        self._weight_init_strategy = params.get('weight_init_strategy', 'default')
        self._initialize_weights()

    def forward(self, input):
        # define forward pass
        z = input.float() if input.dtype == torch.float64 else input
        for layer, activation in zip(self._linears, self._activations):
            z = activation(layer(z))
        return z

    def _initialize_weights(self):
        if self._weight_init_strategy == 'default':
            return
        elif self._weight_init_strategy == 'xavier_uniform':
            for layer, activation_name in zip(self._linears, self._activation_names):
                if activation_name == 'softmax' or activation_name == 'identity':
                    init.xavier_uniform_(layer.weight)
                else:
                    init.xavier_uniform_(layer.weight, gain=init.calculate_gain(activation_name))
        elif self._weight_init_strategy == 'xavier_normal':
            for layer, activation_name in zip(self._linears, self._activation_names):
                if activation_name == 'softmax' or activation_name == 'identity':
                    init.xavier_normal_(layer.weight)
                else:
                    init.xavier_normal_(layer.weight, gain=init.calculate_gain(activation_name))
        elif self._weight_init_strategy == 'kaiming_uniform':
            for layer, activation_name in zip(self._linears, self._activation_names):
                if "relu" in activation_name:
                    init.kaiming_uniform_(
                        layer.weight,
                        mode="fan_in",
                        nonlinearity="relu",
                    )
        else:
            raise ValueError(f"Unknown weight initialization strategy: {self._weight_init_strategy}")
