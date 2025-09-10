from typing import Tuple, Union, Optional

import dgl
import dgl.function as fn
import numpy as np
import torch
from dgl.nn import AvgPooling

# from dgl.nn.functional import edge_softmax
from typing import Literal
from torch import nn
from torch.nn import functional as F

from model_utils import select_latent_neighbors_simple
from graphs import build_dgl_graphs

class RBFExpansion(nn.Module):
    """Expand interatomic distances with radial basis functions."""

    def __init__(
        self,
        vmin: float = 0,
        vmax: float = 8,
        bins: int = 40,
        lengthscale: Optional[float] = None,
    ):
        """Register torch parameters for RBF expansion."""
        super().__init__()
        self.vmin = vmin
        self.vmax = vmax
        self.bins = bins
        # self.register_buffer(
        #     "centers", torch.linspace(self.vmin, self.vmax, self.bins)
        # )
        self.centers = torch.linspace(self.vmin, self.vmax, self.bins)
        self.centers.requires_grad = False

        if lengthscale is None:
            # SchNet-style
            # set lengthscales relative to granularity of RBF expansion
            self.lengthscale = np.diff(self.centers).mean()
            self.gamma = 1 / self.lengthscale

        else:
            self.lengthscale = lengthscale
            self.gamma = 1 / (lengthscale ** 2)

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        """Apply RBF expansion to interatomic distance tensor."""
        self.centers = self.centers.to(distance.device)
        return torch.exp(
            -self.gamma * (distance.unsqueeze(-1) - self.centers) ** 2
        )

class MLPLayer(nn.Module):
    """Multilayer perceptron layer helper."""

    def __init__(self, in_features: int, out_features: int):
        """Linear, Batchnorm, SiLU layer."""
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.BatchNorm1d(out_features),
            nn.SiLU(),
        )

    def forward(self, x):
        """Linear, Batchnorm, silu layer."""
        return self.layer(x)

class EquivariantEdgeGatedGraphConv(nn.Module):
    def __init__(self, input_features: int, output_features: int, residual: bool = True):
        super().__init__()
        self.residual = residual

        # Scalar feature updates
        self.src_gate = nn.Linear(input_features, output_features)
        self.dst_gate = nn.Linear(input_features, output_features)
        self.edge_gate = nn.Linear(input_features, output_features)

        self.src_update = nn.Linear(input_features, output_features)
        self.dst_update = nn.Linear(input_features, output_features)

        self.coord_mlp = nn.Sequential(
            nn.Linear(output_features, output_features),
            nn.SiLU(),
            nn.Linear(output_features, 1)  # Scalar weight for edge vector update
        )

        self.bn_nodes = nn.LayerNorm(output_features)
        self.bn_edges = nn.LayerNorm(output_features)

    def forward(
        self,
        g: dgl.DGLGraph,
        node_feats: torch.Tensor,         # shape: (N, F)
        edge_feats: torch.Tensor,         # shape: (E, F)
        coords: torch.Tensor,             # shape: (N, 3), atomic positions
        edge_vectors: torch.Tensor        # shape: (E, 3), directional vectors between atoms
    ):
        g = g.local_var()

        # Edge attention (scalar update)
        g.ndata["e_src"] = self.src_gate(node_feats)
        g.ndata["e_dst"] = self.dst_gate(node_feats)
        g.apply_edges(fn.u_add_v("e_src", "e_dst", "e_nodes"))
        m = g.edata.pop("e_nodes") + self.edge_gate(edge_feats)

        g.edata["sigma"] = torch.sigmoid(m)

        # Node scalar feature update
        g.ndata["Bh"] = self.dst_update(node_feats)
        g.update_all(fn.u_mul_e("Bh", "sigma", "m"), fn.sum("m", "sum_sigma_h"))
        g.update_all(fn.copy_e("sigma", "m"), fn.sum("m", "sum_sigma"))
        g.ndata["h"] = g.ndata["sum_sigma_h"] / (g.ndata["sum_sigma"] + 1e-6)

        x = self.src_update(node_feats) + g.ndata.pop("h")
        x = F.silu(self.bn_nodes(x))
        y = F.silu(self.bn_edges(m))

        if self.residual:
            x = node_feats + x
            y = edge_feats + y

        # --- Equivariant coordinate update ---
        # Use the attention weights (sigma) to weigh edge_vectors
        coord_weights = self.coord_mlp(m)  # shape: (E, 1)
        coord_updates = coord_weights * edge_vectors  # shape: (E, 3)
        g.edata["coord_updates"] = coord_updates

        g.update_all(fn.copy_e("coord_updates", "m"), fn.sum("m", "delta_x"))
        new_coords = coords + g.ndata["delta_x"]

        return x, y, new_coords

class EquiviariantALIGNNConv(nn.Module):
    """Line graph update."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
    ):
        """Set up ALIGNN parameters."""
        super().__init__()
        self.node_update = EquivariantEdgeGatedGraphConv(in_features, out_features)
        self.edge_update = EquivariantEdgeGatedGraphConv(out_features, out_features)

    def forward(
        self,
        g: dgl.DGLGraph,
        lg: dgl.DGLGraph,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        coords: torch.Tensor,
        r: torch.Tensor,
        w: torch.Tensor
    ):
        """Node and Edge updates for ALIGNN layer.

        x: node input features
        y: edge input features
        z: edge pair input features
        """
        g = g.local_var()
        lg = lg.local_var()
        # Edge-gated graph convolution update on crystal graph
        x, m, coords = self.node_update(g, x, y, coords, r)

        # Edge-gated graph convolution update on crystal graph
        y, z, r = self.edge_update(lg, m, z, r, w)

        return x, y, z, coords, r

class EquALIGNN(nn.Module):
    """Atomistic Line graph network.

    Chain alternating gated graph convolution updates on crystal graph
    and atomistic line graph.
    """

    def __init__(self, config, model_type):
        """Initialize class with number of input features, conv layers."""
        super().__init__()
        
        self.config = config
        assert model_type in ['decoder', 'encoder']
        self.model_type = model_type

        if self.model_type == 'encoder':
            self.atom_embedding = MLPLayer(config.model.atom_input_features, config.model.hidden_features)

        self.edge_embedding = nn.Sequential(
            RBFExpansion(
                vmin=0,
                vmax=8.0,
                bins=config.model.edge_input_features,
            ),
            MLPLayer(config.model.edge_input_features, config.model.embedding_features),
            MLPLayer(config.model.embedding_features, config.model.hidden_features),
        )
        
        self.angle_embedding = nn.Sequential(
            RBFExpansion(
                vmin=-1,
                vmax=1.0,
                bins=config.model.triplet_input_features,
            ),
            MLPLayer(config.model.triplet_input_features, config.model.embedding_features),
            MLPLayer(config.model.embedding_features, config.model.hidden_features),
        )

        self.alignn_layers = nn.ModuleList(
            [
                EquiviariantALIGNNConv(
                    config.model.hidden_features,
                    config.model.hidden_features,
                )
                for idx in range(config.model.alignn_layers)
            ]
        )
        
        self.gcn_layers = nn.ModuleList(
            [
                EquivariantEdgeGatedGraphConv(
                    self.config.model.hidden_features, self.config.model.hidden_features
                )
                for idx in range(self.config.model.gcn_layers)
            ]
        )

        if model_type == 'encoder':
            self.x_to_mu = nn.Linear(self.config.model.hidden_features, self.config.model.latent_features)
            self.x_to_logvar = nn.Linear(self.config.model.hidden_features, self.config.model.latent_features)
            self.coords_to_mu = nn.Linear(3, config.model.latent_features)
            self.coords_to_logvar = nn.Linear(3, config.model.latent_features)
            self.logvar_mlp = nn.Sequential(nn.Linear(2*config.model.latent_features, config.model.latent_features), 
                                            nn.SiLU(), 
                                            nn.Linear(config.model.latent_features, config.model.latent_features))
        elif model_type == 'decoder':
            # note: nn.CrossEntropyLoss() combines logsoftmax with NLLLoss, so nn.Softmax() unnecessary
            self.atoms_predictor = nn.Linear(self.config.model.hidden_features, self.config.num_atom_types) 

    def forward(self, g, lg):
        """
        ALIGNN : start with `atom_features`.

        x: atom features (g.ndata)
        y: bond features (g.edata and lg.ndata)
        z: angle features (lg.edata)
        """
        g = g.local_var()
        lg = lg.local_var()

        # initial node features: atom feature network...
        x = g.ndata.pop("atom_features")
        coords = g.ndata.pop("frac_coords").float()

        if self.model_type == 'encoder':
            x = self.atom_embedding(x)

        # initial bond features
        y = g.edata.pop("bondlength")
        y = self.edge_embedding(y)
        r = g.edata.pop("r")

        # angle features (fixed)
        z = self.angle_embedding(lg.edata.pop("bond_angle"))
        w = lg.edata.pop("cross_prod")
        
        # ALIGNN updates: update node, edge, triplet features
        for i, alignn_layer in enumerate(self.alignn_layers):
            x, y, z, coords, r = alignn_layer(g, lg, x, y, z, coords, r, w)

        # gated GCN updates: update node, edge features
        for j, gcn_layer in enumerate(self.gcn_layers):
            x, y, coords = gcn_layer(g, x, y, coords, r)

        # readouts
        if self.model_type == 'encoder':
            # mu needs to maintain equivariance
            x_mu = self.x_to_mu(x)
            coords_mu = self.coords_to_mu(coords)
            mu = x_mu + coords_mu

            # logvar should be invariant
            x_logvar = self.x_to_logvar(x)
            coords_logvar = self.coords_to_logvar(coords)
            logvar = self.logvar_mlp(torch.cat([x_logvar, coords_logvar], dim = -1))
            logvar = torch.clamp(logvar, min=-10.0, max=10.0)
            logvar = x_logvar

            return mu, logvar

        elif self.model_type == 'decoder':
            x = self.atoms_predictor(x)
            coords = coords % 1.0
            return x, coords
    
class PoolAndPredict(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.property_predictor = nn.Linear(config.model.latent_features, config.model.num_targets)
        self.lattice_predictor = nn.Linear(config.model.latent_features, 9)
        self.config = config

    def forward(self, x):
        graph_embedding = torch.mean(x, axis = 1)
        target_pred = self.property_predictor(graph_embedding)
        lattice_pred = self.lattice_predictor(graph_embedding).view(-1,3,3)

        return target_pred, lattice_pred

class MLPEdgeDecoder2(nn.Module):
    def __init__(self):
        super().__init__()
        # self.cutoff = cutoff
        # self.rbf = RBFExpansion(0.0, cutoff, bins)
        # self.net = nn.Sequential(
        #     nn.Linear(bins, 64),
        #     nn.ReLU(),
        #     nn.Linear(64, 1),
        # )

    @staticmethod
    def min_image(df):  # df: [B,N,N,3] fractional deltas
        return df - torch.round(df)

    def forward(self, frac_coords, lattice):  # lattice: [B,3,3]
        df = frac_coords.unsqueeze(2) - frac_coords.unsqueeze(1)     # [B,N,N,3]
        df = self.min_image(df)
        dr = torch.einsum('bijn,bmn->bijm', df, lattice)             # [B,N,N,3]
        dij = torch.linalg.norm(dr, dim=-1)#.clamp(max=self.cutoff)  # [B,N,N]
        # rbf = self.rbf(dij)                                        # [B,N,N,bins]
        # logits = self.net(rbf)                                     # [B,N,N,1]
        # A = torch.sigmoid(logits.squeeze(-1))                      # [B,N,N]
        A = torch.sigmoid(dij)
        A = 0.5*(A + A.transpose(1,2)) # symmetry
        A = A - torch.diag_embed(torch.diagonal(A, dim1=1, dim2=2)) # zero diagonal
        return A

class MLPEdgeDecoder1(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1))

    def forward(self, h):
        B, N, D = h.shape
        hi = h.unsqueeze(2).expand(B, N, N, D)  # [B, N, N, D]
        hj = h.unsqueeze(1).expand(B, N, N, D)  # [B, N, N, D]
        diff = torch.abs(hi - hj)
        prod = hi * hj
        x = torch.cat([hi, hj, diff, prod], dim=-1)  # [B, N, N, 4D]
        logits = self.net(x).squeeze(-1)  # [B, N, N]
        return torch.sigmoid(logits)

class EquALIGNNDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.graph_predictor = PoolAndPredict(config)
        self.adjacency_predictor = MLPEdgeDecoder1(config.model.latent_features)
        self.z_to_x = nn.Linear(config.model.latent_features, config.model.hidden_features)
        self.z_to_coords = nn.Linear(config.model.latent_features, 3)
        self.graph_decoder = EquALIGNN(config, 'decoder')
        self.config = config

    def forward(self, z, lattice):
        # split z back to x and coords
        z = z.view(-1, self.config.max_num_atoms, self.config.model.latent_features)
        x_mu = self.z_to_x(z)
        coords_mu = self.z_to_coords(z)

        # target, lattice, and connectivity prediction
        target_pred, lattice_pred = self.graph_predictor(z)
        adj_pred = self.adjacency_predictor(z)
        edges_pred = select_latent_neighbors_simple(adj_pred)

        # on the fly graph construction
        dgl_graphs = [build_dgl_graphs(x_mu[i], coords_mu[i], edges_pred[i], lattice[i], self.config.max_num_atoms, z.device) for i in range(self.config.batch_size)]
        g_recon, lg_recon = zip(*dgl_graphs)
        g_recon = dgl.batch(g_recon).local_var()
        lg_recon = dgl.batch(lg_recon).local_var()

        atoms_recon, coords_recon = self.graph_decoder(g_recon, lg_recon)

        return atoms_recon, coords_recon, adj_pred, lattice_pred

class EquALIGNNVAE(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.encoder = EquALIGNN(config, 'encoder')
        self.decoder = EquALIGNNDecoder(config)
        self.config = config

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, g, lg, lattice):
        # encoder
        mu, logvar = self.encoder(g, lg)
        z = self.reparameterize(mu, logvar)
        atoms_recon, coords_recon, adj_pred, lattice_pred = self.decoder(z, lattice)

        return atoms_recon, coords_recon, adj_pred, lattice_pred, mu, logvar