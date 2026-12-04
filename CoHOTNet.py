import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_adj, to_dense_batch
from torch_geometric.nn import DenseGCNConv
from torch import Tensor
from torch.nn import Parameter
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import zeros
from torch_geometric.typing import OptTensor


def gnn_norm(x, norm, mask=None):
    if mask is not None:
        out = torch.zeros_like(x)
        out[mask] = norm(x[mask])
        return out

    batch_size, num_nodes, num_channels = x.size()
    x = x.view(-1, num_channels)
    x = norm(x)
    x = x.view(batch_size, num_nodes, num_channels)

    return x


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, drop_rate):
        super(MLP, self).__init__()

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.Mish(),
            nn.Dropout(drop_rate),
        )

    def forward(self, x):
        return self.mlp(x)


class FC(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layer, drop_rate, output_dim):
        super(FC, self).__init__()

        self.predict = nn.ModuleList()
        self.predict.append(MLP(input_dim, hidden_dim, drop_rate))
        for _ in range(num_layer - 2):
            self.predict.append(MLP(hidden_dim, hidden_dim, drop_rate))
        self.predict.append(nn.Linear(hidden_dim, output_dim))

    def forward(self, h):
        for layer in self.predict:
            h = layer(h)

        return h


class CurvDenseGCNConv(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.lin = Linear(in_channels, out_channels, bias=False,
                          weight_initializer='glorot')

        self.bias = Parameter(torch.empty(out_channels))

        self.reset_parameters()

    def reset_parameters(self):
        self.lin.reset_parameters()
        zeros(self.bias)

    def forward(self, x: Tensor, adj: Tensor, mask: OptTensor = None) -> Tensor:
        x = x.unsqueeze(0) if x.dim() == 2 else x
        adj = adj.unsqueeze(0) if adj.dim() == 2 else adj

        B, N, _ = adj.size()

        out = self.lin(x)

        out = torch.matmul(adj, out)

        out = out + self.bias

        if mask is not None:
            out = out * mask.view(B, N, 1).to(x.dtype)

        return out


    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels})')


class CAGE(nn.Module):
    def __init__(self, input_nf, output_nf, hidden_nf, edges_in_d=1, act_fn=nn.SiLU()):
        super(CAGE, self).__init__()
        input_edge = input_nf * 2
        edge_coords_nf = 1

        self.edge_mlp = nn.Sequential(
            nn.Linear(input_edge + edge_coords_nf + edges_in_d, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn)

        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_nf + input_nf, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, output_nf))

    def edge_model(self, source, target, radial, edge_attr):
        out = torch.cat([source, target, radial, edge_attr], dim=1)
        out = self.edge_mlp(out)
        return out

    def node_model(self, x, edge_index, edge_attr):
        row, col = edge_index
        agg = unsorted_segment_sum(edge_attr, row, num_segments=x.size(0))
        agg = torch.cat([x, agg], dim=1)
        out = self.node_mlp(agg)
        return x + out

    def coord2radial(self, edge_index, coord):
        row, col = edge_index
        coord_diff = coord[row] - coord[col]
        radial = torch.norm(coord_diff, p=2, dim=-1, keepdim=True) ** 2

        return radial

    def forward(self, x, data):
        edge_index = data.complex_edge_index
        coord = data.pos
        edge_attr = data.complex_edge_curvature

        radial = self.coord2radial(edge_index, coord)
        row, col = edge_index

        edge_feat = self.edge_model(x[row], x[col], radial, edge_attr)
        x = self.node_model(x, edge_index, edge_feat)

        return x


def unsorted_segment_sum(data, segment_ids, num_segments):
    result_shape = (num_segments, data.size(1))
    result = data.new_full(result_shape, 0)
    segment_ids = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    result.scatter_add_(0, segment_ids, data)
    return result


class CDC(nn.Module):
    def __init__(self, input_dim, output_dim, max_num, red_node, edge):
        super().__init__()
        if edge not in ("intra_lig", "intra_pro"):
            raise ValueError("edge must be 'intra_lig' or 'intra_pro'")

        self.max_num = max_num
        self.red_node = red_node
        self.edge = edge

        self.gnn_s = CurvDenseGCNConv(input_dim, red_node)
        self.gnn_s_norm = nn.Sequential(
            nn.BatchNorm1d(red_node),
            nn.Mish(),
        )
        self.gnn_e = DenseGCNConv(input_dim, output_dim, improved=True, bias=True)
        self.gnn_e_norm = nn.Sequential(
            nn.BatchNorm1d(output_dim),
            nn.Mish(),
        )
        self.out = nn.Linear(output_dim, output_dim)
        self.out_norm = nn.Sequential(
            nn.BatchNorm1d(output_dim),
        )

    def pooling(self, x, adj, s, mask=None):
        batch_size, num_nodes, _ = x.size()
        x = x.unsqueeze(0) if x.dim() == 2 else x
        adj = adj.unsqueeze(0) if adj.dim() == 2 else adj
        s = s.unsqueeze(0) if s.dim() == 2 else s
        s = F.softmax(s, dim=-1)

        if mask is not None:
            mask = mask.view(batch_size, num_nodes, 1).to(x.dtype)
            x, s = x * mask, s * mask

        out = torch.matmul(s.transpose(1, 2), x)

        out_adj = torch.matmul(torch.matmul(s.transpose(1, 2), adj), s)

        return out, out_adj, s

    def get_branch_inputs(self, x, data):
        batch = data.batch
        batch_size = getattr(data, "num_graphs", None)
        if batch_size is None:
            batch_size = int(batch.max()) + 1 if batch.numel() else 0

        node_type = 0 if self.edge == "intra_lig" else 1
        node_mask = data.split == node_type
        node_index = node_mask.nonzero(as_tuple=False).view(-1)
        row, col = data.edge_index_intra
        edge_mask = node_mask[row] & node_mask[col]
        edge_index = data.edge_index_intra[:, edge_mask]
        curvature = getattr(data, "curvature_" + self.edge)
        if curvature is not None and curvature.size(0) != edge_index.size(1):
            raise ValueError(f"{self.edge}: curvature count must match internal edge count")

        node_map = data.edge_index_intra.new_full((x.size(0),), -1)
        node_map[node_index] = torch.arange(node_index.numel(), device=x.device)
        edge_index = node_map[edge_index]
        x = x[node_index]
        batch = batch[node_index]

        return x, edge_index, curvature, batch, batch_size

    def compute_curv_adj(self, edge_index, curvature, batch, max_num_nodes, batch_size):
        edge_curv = torch.sigmoid(curvature).squeeze(-1) if curvature is not None else None
        adj = to_dense_adj(edge_index, batch, edge_attr=edge_curv,
                           max_num_nodes=max_num_nodes, batch_size=batch_size)
        eye = torch.eye(max_num_nodes, device=adj.device).unsqueeze(0).expand(adj.shape[0], -1, -1)*2
        adj_loop = adj + eye
        sum_adj = adj_loop.sum(dim=-1)
        deg_inv_sqrt_lig = sum_adj.pow(-0.5)
        deg_inv_sqrt_lig[deg_inv_sqrt_lig == float('inf')] = 0
        norm_adj = deg_inv_sqrt_lig.unsqueeze(-1) * adj * deg_inv_sqrt_lig.unsqueeze(-2)

        return adj, norm_adj

    def forward(self, x, data):
        x, edge_index, curvature, batch, batch_size = self.get_branch_inputs(x, data)
        node_counts = torch.bincount(batch, minlength=batch_size)
        if batch_size == 0 or (node_counts == 0).any():
            raise ValueError(f"{self.edge}: every graph must contain at least one branch node")
        max_num_nodes = int(node_counts.max())
        if max_num_nodes > self.max_num:
            raise ValueError(f"{self.edge}: branch node count exceeds max_num={self.max_num}")

        curv_adj, norm_adj = self.compute_curv_adj(
            edge_index, curvature, batch, max_num_nodes=max_num_nodes,
            batch_size=batch_size,
        )
        x, mask = to_dense_batch(x, batch, fill_value=0,
                                max_num_nodes=max_num_nodes, batch_size=batch_size)

        s = gnn_norm(self.gnn_s(x, norm_adj, mask), self.gnn_s_norm, mask=mask)
        x, adj, s = self.pooling(x, curv_adj, s, mask)
        x = gnn_norm(self.gnn_e(x, adj), self.gnn_e_norm)
        x = gnn_norm(self.out(x), self.out_norm)

        return x, s


def computeTransportSinkhornBatch(distributS, distributT, M, reg, numItermax=200, stopThr=1e-6):
    B, n, m = M.shape
    device = M.device

    K = torch.exp(-M / reg)
    u = torch.ones((B, n), device=device) / n
    v = torch.ones((B, m), device=device) / m

    for i in range(numItermax):
        K_transpose_u = torch.bmm(K.transpose(1, 2), u.unsqueeze(2)).squeeze(2)
        v = distributT / (K_transpose_u + 1e-12)

        K_v = torch.bmm(K, v.unsqueeze(2)).squeeze(2)
        u = distributS / (K_v + 1e-12)

        if i % 10 == 0:
            P = u.unsqueeze(2) * K * v.unsqueeze(1)
            err = torch.norm(P.sum(dim=1) - distributT, dim=1).max()
            if err < stopThr:
                break

    P = u.unsqueeze(2) * K * v.unsqueeze(1)

    return P


def dist(X, Y, eps=1e-8):
    X = F.normalize(X, p=2, dim=-1)
    Y = F.normalize(Y, p=2, dim=-1)

    xx = (X ** 2).sum(dim=2, keepdim=True)
    yy = (Y ** 2).sum(dim=2, keepdim=True)
    yy = yy.transpose(1, 2)

    xy = torch.bmm(X, Y.transpose(1, 2))

    dist = xx + yy - 2 * xy

    dist_min = dist.view(dist.size(0), -1).min(dim=1, keepdim=True)[0].view(-1, 1, 1)
    dist_max = dist.view(dist.size(0), -1).max(dim=1, keepdim=True)[0].view(-1, 1, 1)

    dist = (dist - dist_min) / (dist_max - dist_min + eps)

    return dist


class _OTCMProjections(nn.Module):
    def __init__(self, hidden_dim, drop_rate, *, sinkhorn_max_iter=200,
                 sinkhorn_tol=1e-6):
        super().__init__()
        if sinkhorn_max_iter < 1:
            raise ValueError("sinkhorn_max_iter must be positive")
        if sinkhorn_tol <= 0:
            raise ValueError("sinkhorn_tol must be positive")
        self.hidden_dim = hidden_dim
        self.sinkhorn_max_iter = sinkhorn_max_iter
        self.sinkhorn_tol = sinkhorn_tol
        self.F_s = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.F_t = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.V = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_O = MLP(hidden_dim, hidden_dim, drop_rate)


class OTCM(nn.Module):
    def __init__(self, base_otcm):
        super().__init__()
        self.hidden_dim = base_otcm.hidden_dim
        self.sinkhorn_max_iter = base_otcm.sinkhorn_max_iter
        self.sinkhorn_tol = base_otcm.sinkhorn_tol

        self.F_s = base_otcm.F_s
        self.F_t = base_otcm.F_t
        self.V = base_otcm.V
        self.W_O = base_otcm.W_O

        self.interaction_mlp = nn.Sequential(
            nn.Linear(3 * self.hidden_dim, self.hidden_dim),
            nn.Mish(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

    def forward(self, s, t):
        batch_size, n, _ = s.shape
        m = t.size(1)
        source_projection = self.F_s(s)
        target_projection = self.F_t(t)
        values = self.V(t)

        distribution_s = s.new_full((batch_size, n), 1 / n)
        distribution_t = t.new_full((batch_size, m), 1 / m)
        cost = dist(source_projection, target_projection)
        gamma = computeTransportSinkhornBatch(
            distribution_s, distribution_t, cost, reg=0.1,
            numItermax=self.sinkhorn_max_iter, stopThr=self.sinkhorn_tol,
        )
        matching = gamma / (gamma.sum(dim=2, keepdim=True) + 1e-8)
        matched = torch.bmm(matching, values)

        product = s * matched
        node_interaction = self.interaction_mlp(
            torch.cat([s, matched, product], dim=-1)
        )

        pooled = node_interaction.sum(dim=1)
        return self.W_O(pooled) + s.sum(dim=1)


class CoHOTNet(nn.Module):
    def __init__(self, node_dim, hidden_dim, num_clusters=(28, 156), drop_rate=0.1,
                 *, sinkhorn_max_iter=200, sinkhorn_tol=1e-6,
                 max_nodes=600):
        super().__init__()
        if len(num_clusters) != 2 or any(k < 1 for k in num_clusters):
            raise ValueError("num_clusters must contain two positive cluster counts")
        if max_nodes < 1:
            raise ValueError("max_nodes must be positive")

        self.embedding = MLP(node_dim, hidden_dim, 0.0)

        self.CAGE1 = CAGE(hidden_dim, hidden_dim, hidden_dim)
        self.CAGE2 = CAGE(hidden_dim, hidden_dim, hidden_dim)
        self.CAGE3 = CAGE(hidden_dim, hidden_dim, hidden_dim)

        self.cdc1 = CDC(hidden_dim, hidden_dim, max_nodes, num_clusters[0], "intra_lig")
        self.cdc2 = CDC(hidden_dim, hidden_dim, max_nodes, num_clusters[1], "intra_pro")

        self.otcm1 = _OTCMProjections(hidden_dim, drop_rate, sinkhorn_max_iter=sinkhorn_max_iter,
                          sinkhorn_tol=sinkhorn_tol)
        self.otcm2 = _OTCMProjections(hidden_dim, drop_rate, sinkhorn_max_iter=sinkhorn_max_iter,
                          sinkhorn_tol=sinkhorn_tol)

        self.fc = FC(hidden_dim, hidden_dim, 2, drop_rate, 1)

        self.otcm1 = OTCM(self.otcm1)
        self.otcm2 = OTCM(self.otcm2)

    def forward(self, data):
        x = data.x

        x = self.embedding(x)

        x = self.CAGE1(x, data)
        x = self.CAGE2(x, data)
        x = self.CAGE3(x, data)

        x_lig, _ = self.cdc1(x, data)
        x_pro, _  = self.cdc2(x, data)

        l2p = self.otcm1(x_lig, x_pro)
        p2l = self.otcm2(x_pro, x_lig)

        x = l2p + p2l

        x = self.fc(x)

        return x.view(-1)
