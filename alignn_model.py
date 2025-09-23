from typing import Tuple, Union, Optional

import dgl
import dgl.function as fn
import numpy as np
import torch
from dgl.nn import AvgPooling

from dgl.nn.functional import edge_softmax
from typing import Literal
from torch import nn
from torch.nn import functional as F

from model_utils import select_latent_neighbors_simple
from graphs import build_dgl_graphs, compute_edge_vectors_batched, compute_geometry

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

class CoordRBFExpansion(nn.Module):
    """RBF-expand 3D coordinates per axis and concat → (..., 60)."""
    def __init__(self, bins_per_dim: int = 20, vmin: float = 0.0, vmax: float = 1.0, lengthscale: float = None):
        super().__init__()
        self.bins = bins_per_dim
        self.register_buffer("centers", torch.linspace(vmin, vmax, bins_per_dim))
        if lengthscale is None:
            lengthscale = (vmax - vmin) / max(bins_per_dim - 1, 1)
        self.gamma = 1.0 / (lengthscale ** 2)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        c = self.centers.to(coords)                       # (B,)
        feats = [torch.exp(-self.gamma * (coords[..., i:i+1] - c) ** 2) for i in range(3)]
        return torch.cat(feats, dim=-1)

class MLPLayer(nn.Module):
    """Multilayer perceptron layer helper."""

    def __init__(self, in_features: int, out_features: int, batchnorm: bool = True):
        """Linear, Batchnorm, SiLU layer."""
        super().__init__()
        if batchnorm: 
            self.layer = nn.Sequential(
                nn.Linear(in_features, out_features),
                nn.BatchNorm1d(out_features),
                nn.SiLU(),
            )
        else:
            self.layer = nn.Sequential(
                nn.Linear(in_features, out_features),
                nn.SiLU(),
            )

    def forward(self, x):
        """Linear, Batchnorm, silu layer."""
        return self.layer(x)

class EquivariantEdgeGatedGraphConv(nn.Module):
    def __init__(self, config, input_features, output_features, graph_type, residual = True):
        super().__init__()
        self.config = config
        self.residual = residual

        # Scalar feature updates
        self.src_gate = nn.Linear(input_features, output_features)
        self.dst_gate = nn.Linear(input_features, output_features)
        self.edge_gate = nn.Linear(input_features, output_features)

        self.src_update = nn.Linear(input_features, output_features)
        self.dst_update = nn.Linear(input_features, output_features)

        self.coord_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(input_features, output_features),
            nn.SiLU(),
            nn.Linear(output_features, 1),  # Scalar weight for edge vector update
        )

        self.bn_nodes = nn.LayerNorm(output_features)
        self.bn_edges = nn.LayerNorm(output_features)

        self.graph_type = graph_type

    def forward(
        self,
        g: dgl.DGLGraph,
        node_feats: torch.Tensor,         # shape: (N, F)
        edge_feats: torch.Tensor,         # shape: (E, F)
        coords: torch.Tensor,             # shape: (N, 3), atomic positions
        lattice: torch.Tensor,            # shape: (3, 3), lattice matrix
    ):
        g = g.local_var()

        src, dst = g.edges()
        neighbor_coords = coords[dst] + g.edata['shifts']
        print("input coords: {}".format(coords))

        # Edge attention (scalar update)
        # print('node_feats scale: {}, {}'.format(node_feats.min().item(), node_feats.max().item()))
        # print('edge_feats scale: {}, {}'.format(edge_feats.min().item(), edge_feats.max().item()))
        g.ndata["e_src"] = self.src_gate(node_feats)
        g.ndata["e_dst"] = self.dst_gate(node_feats)
        g.apply_edges(fn.u_add_v("e_src", "e_dst", "e_nodes"))
        # print('edge_feats: {}'.format(edge_feats))
        # print("g.edata['e_nodes']: {}".format(g.edata['e_nodes']))
        m = g.edata.pop("e_nodes") + self.edge_gate(edge_feats)
        print('m: {}'.format(m))
        # print('m scale: {}, {}'.format(m.min().item(), m.max().item()))

        g.edata["sigma"] = torch.sigmoid(m)

        # Node scalar feature update
        g.ndata["Bh"] = self.dst_update(node_feats)
        g.update_all(fn.u_mul_e("Bh", "sigma", "m"), fn.sum("m", "sum_sigma_h"))
        g.update_all(fn.copy_e("sigma", "m"), fn.sum("m", "sum_sigma"))
        g.ndata["h"] = g.ndata["sum_sigma_h"] / (g.ndata["sum_sigma"] + 1e-6)
        # print('g.ndata["sum_sigma"] scale: {}, {}'.format(g.ndata["sum_sigma"].min().item(), g.ndata["sum_sigma"].max().item()))
        # print('g.ndata["sum_sigma_h"] scale: {}, {}'.format(g.ndata["sum_sigma_h"].min().item(), g.ndata["sum_sigma_h"].max().item()))

        x = self.src_update(node_feats) + g.ndata.pop("h")
        x = F.silu(self.bn_nodes(x))
        y = F.silu(self.bn_edges(m))

        if self.residual:
            x = node_feats + x
            y = edge_feats + y

        return x, y, coords, r

class EquiviariantALIGNNConv(nn.Module):
    """Line graph update."""

    def __init__(
        self,
        config,
        in_features,
        out_features,
    ):
        """Set up ALIGNN parameters."""
        super().__init__()
        self.node_update = EquivariantEdgeGatedGraphConv(config, in_features, out_features, 'atomistic')
        self.edge_update = EquivariantEdgeGatedGraphConv(config, out_features, out_features, 'line')

    def forward(
        self,
        g: dgl.DGLGraph,
        lg: dgl.DGLGraph,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        coords: torch.Tensor,
        r: torch.Tensor,
        w: torch.Tensor,
        lattice: torch.Tensor
    ):
        """Node and Edge updates for ALIGNN layer.

        x: node input features
        y: edge input features
        z: edge pair input features
        """
        g = g.local_var()
        lg = lg.local_var()
        # Edge-gated graph convolution update on crystal graph
        # print('ALIGNN NODE UPDATE')
        x, m, coords, r = self.node_update(g, x, y, coords, r, lattice)

        # print('ALIGNN EDGE UPDATE')
        # Edge-gated graph convolution update on crystal graph
        y, z, r, w = self.edge_update(lg, m, z, r, w, lattice)

        return x, y, z, coords, r, w

class EquivariantUpdate(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(g, node_feats, edge_feats, invariant_m):
        g = g.local_var()

        m_weights = self.coord_mlp(invariant_m)  # shape: (E, 1)
        g.ndata["coords_src"] = node_feats
        g.ndata["coords_dst"] = node_feats
        g.apply_edges(fn.u_add_v("coords_src", "coords_dst", "coords_m"))
        m = m_weights * (g.edata.pop("coords_m") + edge_feats)
        m = m / (m.norm(dim=-1, keepdim=True) + 1e-8)
        g.edata["m"] = m
        g.update_all(fn.copy_e("m", "m"), fn.mean("m", "node_updates"))

        node_feats = node_feats + g.ndata["node_updates"]

        return node_feats

class EquivariantALIGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.node_update = EquivariantUpdate()
        self.edge_update = EquivariantUpdate()

    def forward(g, lg, coords, r, w, invariant_m_r, invariant_m_w):
        g = g.local_var()
        lg = lg.local_var()

        r = self.edge_update(lg, r, w, invariant_m_w)
        coords = self.node_update(g, coords, r, invariant_m_w)

        r, w = compute_geometry(coords, lattice)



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
        # self.src_coords_embedding = nn.Sequential(
        #     CoordRBFExpansion(bins_per_dim=config.model.coords_input_features), 
        #     MLPLayer(3*config.model.coords_input_features, config.model.embedding_features)
        # )
        # self.dst_coords_embedding = nn.Sequential(
        #     CoordRBFExpansion(bins_per_dim=config.model.coords_input_features), 
        #     MLPLayer(3*config.model.coords_input_features, config.model.embedding_features)
        # )
        # self.combined_edge_embedding = MLPLayer(3*config.model.embedding_features, config.model.hidden_features)
        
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
                EquivariantALIGNNConv(
                    config,
                    config.model.hidden_features,
                    config.model.hidden_features,
                )
                for idx in range(config.model.encoder_alignn_layers if model_type == 'encoder' 
                                    else config.model.decoder_alignn_layers)
            ]
        )
        
        self.gcn_layers = nn.ModuleList(
            [
                EquivariantEdgeGatedGraphConv(
                    config, config.model.hidden_features, config.model.hidden_features, 'atomistic'
                )
                for idx in range(config.model.encoder_gcn_layers if model_type == 'encoder' 
                                    else config.model.decoder_gcn_layers)
            ]
        )

        if model_type == 'encoder':
            self.x_to_mu = nn.Linear(self.config.model.hidden_features, self.config.model.latent_features)
            self.x_to_logvar = nn.Linear(self.config.model.hidden_features, self.config.model.latent_features)
            self.coords_to_logvar = nn.Sequential(nn.Linear(3, 3), nn.SiLU(), nn.Linear(3, 3))
            # self.logvar_mlp = nn.Sequential(nn.Linear(2*config.model.latent_features, config.model.latent_features), 
            #                                 nn.SiLU(), 
            #                                 nn.Linear(config.model.latent_features, config.model.latent_features))
        elif model_type == 'decoder':
            # note: nn.CrossEntropyLoss() combines logsoftmax with NLLLoss, so nn.Softmax() unnecessary
            self.atoms_predictor = nn.Linear(self.config.model.hidden_features, self.config.num_atom_types) 

    def forward(self, g, lg, lattice):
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
        if self.model_type == 'encoder':
            x = self.atom_embedding(x)

        # initial bond features
        coords = g.ndata.pop("frac_coords").float()
        # src_coords = coords[src]
        # print('edges: {}'.format(torch.cat([src.unsqueeze(1), dst.unsqueeze(1)], dim = -1)))
        # print('coords[dst]: {}'.format(coords[dst]))
        # print('dst_coords: {}'.format(dst_coords))
        y = g.edata.pop("bondlength")
        y = self.edge_embedding(y)
        # src_coords_emb = self.src_coords_embedding(src_coords)
        # dst_coords_emb = self.dst_coords_embedding(dst_coords)
        # print('src_coords_emb: {}'.format(src_coords_emb))
        # print('dst_coords_emb: {}'.format(dst_coords_emb))
        # y = self.combined_edge_embedding(torch.cat([y, src_coords_emb, dst_coords_emb], dim = -1))
        # print('y: {}'.format(y))

        if self.config.model.cartesian_radius: 
            r = g.edata.pop("r_cart")
        else:
            r = g.edata.pop("r_frac")

        # angle features (fixed)
        z = self.angle_embedding(lg.edata.pop("bond_angle"))
        w = lg.edata.pop("cross_prod")
        # print('EquALIGNN MODEL TYPE: {}'.format(self.model_type))
        # print('z scale: {}, {}'.format(z.min().item(), z.max().item()))
        # print('w scale: {}, {}'.format(w.min().item(), w.max().item()))
        
        # ALIGNN updates: update node, edge, triplet features
        for i, alignn_layer in enumerate(self.alignn_layers):
            x, y, z, coords, r, w = alignn_layer(g, lg, x, y, z, coords, r, w, lattice)

        # gated GCN updates: update node, edge features
        for j, gcn_layer in enumerate(self.gcn_layers):
            x, y, coords, r = gcn_layer(g, x, y, coords, lattice)

        # readouts
        if self.model_type == 'encoder':
            # mu needs to maintain equivariance
            x_mu = self.x_to_mu(x)

            # logvar should be invariant
            x_logvar = self.x_to_logvar(x)
            coords_logvar = self.coords_to_logvar(coords)
            # logvar = self.logvar_mlp(torch.cat([x_logvar, coords_logvar], dim = -1))
            x_logvar = torch.clamp(x_logvar, min=-10.0, max=10.0)
            coords_logvar = torch.clamp(coords_logvar, min=-10.0, max=10.0)

            return x_mu, x_logvar, coords, coords_logvar, r

        elif self.model_type == 'decoder':
            x = self.atoms_predictor(x)
            coords = coords % 1.0
            return x, coords
    
class PoolAndPredict(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.property_predictor = nn.Sequential(*[MLPLayer(config.model.latent_features, config.model.latent_features, batchnorm = False) 
                                    for i in range(config.model.property_predictor_layers-1)],
                                    nn.Linear(config.model.latent_features, config.model.num_targets))
        self.lattice_predictor = nn.Sequential(*[MLPLayer(config.model.latent_features, config.model.latent_features, batchnorm = False) 
                                    for i in range(config.model.lattice_predictor_layers-1)],
                                    nn.Linear(config.model.latent_features, 6))
        self.binary_atom_predictor = nn.Sequential(*[MLPLayer(config.model.latent_features, config.model.latent_features, batchnorm = False) 
                                    for i in range(config.model.lattice_predictor_layers-1)],
                                    nn.Linear(config.model.latent_features, 1), nn.Sigmoid()
                                    )
        self.config = config

    def forward(self, x):
        graph_embedding = torch.mean(x, axis = 1)
        real_fake_atoms = self.binary_atom_predictor(x)
        target_pred = self.property_predictor(graph_embedding)
        lattice_params_pred = self.lattice_predictor(graph_embedding)

        return target_pred, lattice_params_pred, real_fake_atoms

class EquALIGNNDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.graph_predictor = PoolAndPredict(config)
        self.graph_decoder = EquALIGNN(config, 'decoder')
        self.config = config

    def forward(self, z_x, z_coords, lattice):
        # split z back to x and coords
        z_x = z_x.view(-1, self.config.max_num_atoms, self.config.model.latent_features) # B, N, F
        z_coords = z_coords.view(-1, self.config.max_num_atoms, 3) # B, N, F

        # target, lattice, and connectivity prediction
        target_pred, lattice_pred, real_atoms_probs = self.graph_predictor(z_x)
        real_atoms_pred = (real_atoms_probs > 0.5).view(-1, self.config.max_num_atoms)

        z_coords = real_atoms_pred.unsqueeze(-1) * z_coords
        print('z_coords: {}'.format(z_coords))

        # on the fly graph construction
        dgl_graphs = [build_dgl_graphs(z_x[i], z_coords[i], lattice[i], real_atoms_pred[i], 
                                        self.config.model.cartesian_radius, z_x.device, self.config.max_num_atoms) 
                                        for i in range(self.config.batch_size)]
        g_recon, lg_recon = zip(*dgl_graphs)
        g_recon = dgl.batch(g_recon).local_var()
        lg_recon = dgl.batch(lg_recon).local_var()

        atoms_recon, coords_recon = self.graph_decoder(g_recon, lg_recon, lattice)

        return atoms_recon, coords_recon, real_atoms_probs, lattice_pred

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

        x_mu, x_logvar, coords_mu, coords_logvar, r = self.encoder(g, lg, lattice)
        z_x = self.reparameterize(x_mu, x_logvar)
        z_coords = self.reparameterize(coords_mu, coords_logvar)
        atoms_recon, coords_recon, real_atoms_probs, lattice_pred = self.decoder(z_x, z_coords, lattice)
        print('coords_recon: {}'.format(coords_recon))

        return atoms_recon, coords_recon, real_atoms_probs, lattice_pred, x_mu, x_logvar, coords_mu, coords_logvar, r