import torch
import torch.nn as nn
from krait_ml.torch_blocks.mlp_block import MlpBlock
from krait_ml.torch_blocks.model_block import TorchModelBlock
from torch_geometric.nn import MessagePassing
import einops


class FullyConnectedGNNStep(TorchModelBlock, MessagePassing):

    def __init__(
        self,
        node_dim_in: int,
        node_dim_out: int,
        edge_dim: int,
        n_nodes_in: int,
        edge_net_parameters,
        node_net_parameters,
        expect_context_input: bool=False,
        context_dim: int=-1,
        expect_edge_feature_input: bool=False,
        edge_feature_input_dim: int=-1,
        return_edge_features: bool=False,
        allow_self_loops: bool=False,
        aggr_fun: str='add',
        edge_input_aggr_fun: str='cat', # Available: 'cat', 'diff'
        device: str='cpu',
    ):
        super().__init__(
            in_shape=(n_nodes_in, node_dim_in),
            out_shape=(n_nodes_in, node_dim_out),
            aggr=aggr_fun
        )

        #Device
        self.device = device

        # Standard GNN dimensions
        self.node_dim_in = node_dim_in
        self.node_dim_out = node_dim_out
        self.edge_dim = edge_dim

        # Number of nodes in the graph
        self.n_nodes_in = n_nodes_in

        # Context
        self.expect_context_input = expect_context_input
        self.context_dim = context_dim

        # Edge feature input
        self.expect_edge_feature_input = expect_edge_feature_input
        self.edge_feature_input_dim = edge_feature_input_dim
        self.return_edge_features = return_edge_features

        # Allow self loops
        self.allow_self_loops = allow_self_loops

        self.fully_connected_edge_index = self._precompute_fully_connected_edge_index().to(self.device)

        # Edge network input dim
        self.edge_input_aggr_fun = edge_input_aggr_fun
        if self.edge_input_aggr_fun == 'cat':
            self.edge_net_input_dim = 2 * node_dim_in
        elif self.edge_input_aggr_fun == 'diff':
            self.edge_net_input_dim = node_dim_in
        else:
            raise ValueError(f'Unknown edge input aggregation function: {self.edge_input_aggr_fun}')

        if self.expect_edge_feature_input:
            self.edge_net_input_dim += edge_feature_input_dim
        if self.expect_context_input:
            self.edge_net_input_dim += context_dim

        # Node network input dim
        self.node_net_input_dim = edge_dim + node_dim_in
        if self.expect_context_input:
            self.node_net_input_dim += context_dim

        self.f_edge_update = MlpBlock(
            in_shape=(self.edge_net_input_dim,),
            out_shape=(self.edge_dim,),
            **edge_net_parameters
        )

        self.f_node_update = MlpBlock(
            in_shape=(self.node_net_input_dim,),
            out_shape=(self.node_dim_out,),
            **node_net_parameters
        )

    def _precompute_fully_connected_edge_index(self):
        nodes = torch.arange(self.n_nodes_in).to(torch.int64)

        source_nodes = einops.repeat(nodes, 'n -> (m n)', m=self.n_nodes_in)
        target_nodes = einops.repeat(nodes, 'n -> (n m)', m=self.n_nodes_in)

        edge_index = torch.vstack([source_nodes, target_nodes])

        if not self.allow_self_loops:
            edge_index = edge_index[einops.repeat(source_nodes != target_nodes, 'f -> s f', s=2)].reshape(2, -1)

        return edge_index

    def forward(self, node_feature, mask, context=None, edge_features=None):
        args = {}

        # Assert input correctness
        assert len(node_feature.shape) == 3
        assert len(mask.shape) == 2
        assert mask.shape[0] == node_feature.shape[0]
        assert mask.shape[1] == node_feature.shape[1]

        if self.expect_context_input:
            if context is None:
                raise ValueError('Context is expected but not provided.')
            args['context'] = context

        if self.expect_edge_feature_input:
            if edge_features is None:
                raise ValueError('Edge features are expected but not provided.')
            args['edge_features'] = edge_features

        return self.propagate(self.fully_connected_edge_index, node_feature=node_feature, mask=mask, **args)

    def _get_edge_mask(self, mask):
        return (mask[:,self.fully_connected_edge_index[0]] * mask[:,self.fully_connected_edge_index[1]]).unsqueeze(-1)

    def message(self, node_feature_j, node_feature_i, mask, context=None, edge_features=None):
        if self.edge_input_aggr_fun == 'cat':
            edge_update_message = torch.cat([node_feature_i, node_feature_j], dim=-1)
        elif self.edge_input_aggr_fun == 'diff':
            edge_update_message = node_feature_i - node_feature_j
        else:
            raise ValueError(f'Unknown edge input aggregation function: {self.edge_input_aggr_fun}')

        if self.expect_context_input:
            if context is None:
                raise ValueError('Context is expected but not provided.')
            context_repeated = einops.repeat(context, 'b c -> b n c', n=node_feature_j.shape[1])
            edge_update_message = torch.cat([edge_update_message, context_repeated], dim=-1)

        if self.expect_edge_feature_input:
            if edge_features is None:
                raise ValueError('Edge features are expected but not provided.')
            edge_update_message = torch.cat([edge_update_message, edge_features], dim=-1)

        updated_edge_features = self.f_edge_update(edge_update_message) * self._get_edge_mask(mask)

        if self.return_edge_features:
            self.updated_edge_features = updated_edge_features

        return updated_edge_features

    def update(self, aggr_out, node_feature, mask, context=None):
        node_update_message = torch.cat([aggr_out, node_feature], dim=-1)

        if self.expect_context_input:
            if context is None:
                raise ValueError('Context is expected but not provided.')
            context_repeated = einops.repeat(context, 'b c -> b n c', n=node_feature.shape[1])
            node_update_message = torch.cat([node_update_message, context_repeated], dim=-1)

        updated_node_features = self.f_node_update(node_update_message) * mask.unsqueeze(-1)

        if self.return_edge_features:
            return updated_node_features, self.updated_edge_features
        return updated_node_features


if __name__ == '__main__':
    BATCHES = 2
    N_OBJECTS = 3
    N_FEATURES = 3
    EDGE_FEATURES = 7
    CONTEXT_DIM = 3

    test_data = torch.randn(BATCHES, N_OBJECTS, N_FEATURES)

    context = torch.randn(BATCHES, CONTEXT_DIM)

    f_node_args = dict(
        hidden_dims=[64, 64],
        activations=['relu', 'relu', 'identity'],
        params={'weight_init_strategy': 'xavier_uniform'}
    )

    f_edge_args = dict(
        hidden_dims=[64, 64],
        activations=['relu', 'relu', 'identity'],
        params={'weight_init_strategy': 'xavier_uniform'}
    )

    gnn_layer_1 = FullyConnectedGNNStep(
        n_nodes_in=N_OBJECTS,
        node_dim_in=N_FEATURES,
        node_dim_out=N_FEATURES,
        edge_dim=EDGE_FEATURES,
        expect_edge_feature_input=False,
        edge_feature_input_dim=-1,
        return_edge_features=True,
        expect_context_input=True,
        context_dim=CONTEXT_DIM,
        edge_net_parameters=f_edge_args,
        node_net_parameters=f_node_args,
        allow_self_loops=True,
        edge_input_aggr_fun='diff'
    )

    gnn_layer_2 = FullyConnectedGNNStep(
        n_nodes_in=N_OBJECTS,
        node_dim_in=N_FEATURES,
        node_dim_out=N_FEATURES,
        edge_dim=EDGE_FEATURES,
        expect_edge_feature_input=True,
        edge_feature_input_dim=EDGE_FEATURES,
        return_edge_features=True,
        expect_context_input=True,
        context_dim=CONTEXT_DIM,
        edge_net_parameters=f_edge_args,
        node_net_parameters=f_node_args,
        allow_self_loops=True
    )

    mask = torch.tensor([
        [1., 1., 1.,],
        [1, 0, 0]
    ])

    l1_node_out, l1_edge_out = gnn_layer_1(
        test_data,
        mask,
        context=context
    )

    l2_node_out, l2_edge_out = gnn_layer_2(
        l1_node_out,
        mask,
        context=context,
        edge_features=l1_edge_out
    )

    print(l2_node_out)
