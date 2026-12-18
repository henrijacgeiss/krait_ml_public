import torch
import math

from krait_ml.torch_blocks.discretizer_block import GumbelSigmoidDiscretizer
from krait_ml.torch_blocks.mlp_block import MlpBlock
from krait_ml.torch_blocks.model_block import TorchModelBlock

from abc import ABC, abstractmethod

from typing import Tuple


class SymbolicRelationAttentionBlock(TorchModelBlock, ABC):

    def __init__(self, in_shape, qk_dim, num_heads, discretizer_block, use_bias_parameter=True):
        super().__init__(in_shape=in_shape,
                         out_shape=(num_heads, -1, -1))

        self.qk_dim = qk_dim
        self.num_heads = num_heads
        self.use_bias_parameter = use_bias_parameter
        self.discretizer_block = discretizer_block

        self._denom = math.sqrt(qk_dim)

        if self.use_bias_parameter:
            self.bias = torch.nn.Parameter(torch.zeros(1, self.num_heads, 1, 1))

    @abstractmethod
    def generate_keys_and_queries(self, objs) -> Tuple[torch.Tensor, torch.Tensor]:
        pass

    def forward(self, objs, object_mask): # batch_size x num_objects x obj_dim, batch_size x num_objects
        # Embed to queries and keys
        q, k = self.generate_keys_and_queries(objs) # batch_size x num_heads x num_objects x qk_dim

        # Compute attention scores
        logits = (q @ k.permute(0, 1, 3, 2)) / self._denom # batch_size x num_heads x num_objects x num_objects
        if self.use_bias_parameter:
            logits = logits + self.bias

        discretized_attention = self.discretizer_block(logits) # batch_size x num_heads x num_objects x num_objects

        if object_mask is not None:
            # Get object relation mask
            outer_mask_prod = torch.einsum('bo,be->boe', object_mask, object_mask)

            # Apply mask to attention scores
            discretized_attention = torch.einsum('bhoe,boe->bhoe', discretized_attention, outer_mask_prod)

        return discretized_attention


class FSEmbeddersSymbolicRelationAttentionBlock(SymbolicRelationAttentionBlock):

    def __init__(self, q_embedders, k_embedders, **kwargs):
        super().__init__(in_shape=(-1, q_embedders[0].in_shape[0]),**kwargs)
        self.q_embedders = q_embedders
        self.k_embedders = k_embedders

        assert len(self.q_embedders) == self.num_heads
        assert len(self.k_embedders) == self.num_heads

    def generate_keys_and_queries(self, objs):
        # objs: batch_size x num_objects x obj_dim
        qs = [q_emb(objs) for q_emb in self.q_embedders]
        ks = [k_emb(objs) for k_emb in self.k_embedders]

        qs_stacked = torch.stack(qs, dim=0) # num_heads x batch_size x num_objects x qk_dim
        ks_stacked = torch.stack(ks, dim=0) # num_heads x batch_size x num_objects x qk_dim

        # Transpose to batch_size x num_heads x num_objects x qk_dim
        return qs_stacked.permute(1, 0, 2, 3), ks_stacked.permute(1, 0, 2, 3)  # TODO: Validate this


class CommonEmbedderSymbolicRelationAttentionBlock(SymbolicRelationAttentionBlock):

    def __init__(self, common_embedder, weight_init_strategy, **kwargs):
        super().__init__(in_shape=(-1, common_embedder.in_shape[0]), **kwargs)
        self.common_embedder = common_embedder
        self.common_embedding_dim = common_embedder.out_shape[0]

        if weight_init_strategy == 'xavier_normal' or weight_init_strategy == 'default':
            self.q_mat = torch.nn.Parameter(torch.nn.init.xavier_normal_(
                    torch.Tensor(self.num_heads, self.qk_dim, self.common_embedding_dim)
                ))
            self.k_mat = torch.nn.Parameter(torch.nn.init.xavier_normal_(
                    torch.Tensor(self.num_heads, self.qk_dim, self.common_embedding_dim)
                ))
        elif weight_init_strategy == 'xavier_uniform':
            self.q_mat = torch.nn.Parameter(torch.nn.init.xavier_uniform_(
                    torch.Tensor(self.num_heads, self.qk_dim, self.common_embedding_dim)
                ))
            self.k_mat = torch.nn.Parameter(torch.nn.init.xavier_uniform_(
                    torch.Tensor(self.num_heads, self.qk_dim, self.common_embedding_dim)
                ))
        else:
            raise ValueError(f"Invalid weight_init_strategy: {weight_init_strategy}")

    def generate_keys_and_queries(self, objs):
        common_embedding = self.common_embedder(objs) # batch_size x num_objects x common_embedding_dim
        q = torch.einsum('hqe,boe->bhoq', self.q_mat, common_embedding)
        k = torch.einsum('hke,boe->bhok', self.k_mat, common_embedding)
        return q, k
