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

from model_utils import select_latent_neighbors_simple, cart_to_frac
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
        self.register_buffer(
            "centers", torch.linspace(self.vmin, self.vmax, self.bins)
        )
        # self.centers = torch.linspace(self.vmin, self.vmax, self.bins)
        self.centers.requires_grad = False

        if lengthscale is None:
            # SchNet-style
            # set lengthscales relative to granularity of RBF expansion
            self.lengthscale = np.diff(self.centers).mean()
            self.gamma = 1 / (self.lengthscale ** 2)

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
        c = self.centers.to(coords.device)                       # (B,)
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

class EdgeGatedGraphConv(nn.Module):
    def __init__(self, config, input_features, output_features, residual = True):
        super().__init__()
        self.config = config
        self.residual = residual

        # Scalar feature updates
        self.src_gate = nn.Linear(input_features, output_features)
        self.dst_gate = nn.Linear(input_features, output_features)
        self.edge_gate = nn.Linear(input_features, output_features)

        self.src_update = nn.Linear(input_features, output_features)
        self.dst_update = nn.Linear(input_features, output_features)

        self.bn_nodes = nn.LayerNorm(output_features)
        self.bn_edges = nn.LayerNorm(output_features)

    def forward(
        self,
        g: dgl.DGLGraph,
        node_feats: torch.Tensor,         # shape: (N, F)
        edge_feats: torch.Tensor,         # shape: (E, F)
    ):
        g = g.local_var()

        src, dst = g.edges()
        g.ndata["e_src"] = self.src_gate(node_feats)
        g.ndata["e_dst"] = self.dst_gate(node_feats)
        g.apply_edges(fn.u_add_v("e_src", "e_dst", "e_nodes"))
        m = g.edata.pop("e_nodes") + self.edge_gate(edge_feats)

        g.edata["sigma"] = torch.sigmoid(m)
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

        return x, y, m

class ALIGNNConv(nn.Module):
    """Line graph update."""

    def __init__(
        self,
        config,
        in_features,
        out_features,
    ):
        """Set up ALIGNN parameters."""
        super().__init__()
        self.node_update = EdgeGatedGraphConv(config, in_features, out_features)
        self.edge_update = EdgeGatedGraphConv(config, out_features, out_features)

    def forward(
        self,
        g: dgl.DGLGraph,
        lg: dgl.DGLGraph,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
    ):
        """Node and Edge updates for ALIGNN layer.

        x: node input features
        y: edge input features
        z: edge pair input features
        """
        g = g.local_var()
        lg = lg.local_var()
        # Convolution on atomistic graph
        # print('ALIGNN NODE UPDATE')
        x, m, m_r = self.node_update(g, x, y)

        # print('ALIGNN EDGE UPDATE')
        # Convolution on line graph
        y, z, m_w = self.edge_update(lg, m, z)

        return x, y, z, m_r, m_w # m_r, m_w are coefficients used in equivariant updates

class EquivariantUpdate(nn.Module):
    def __init__(self, mlp_layers, features):
        super().__init__()
        self.coord_mlp = nn.Sequential(*[m for _ in range(mlp_layers - 1) 
                            for m in (nn.SiLU(), nn.Linear(features, features))],
                            nn.SiLU(), nn.Linear(features, 1))

    def forward(
        self,
        g: dgl.DGLGraph,
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor,
        invariant_m: torch.Tensor
    ):
        g = g.local_var()
        print('input node_feats: {}'.format(node_feats))

        m_weights = self.coord_mlp(invariant_m)  # shape: (E, 1)
        # g.ndata["coords_src"] = node_feats
        # g.ndata["coords_dst"] = node_feats
        # g.apply_edges(fn.u_add_v("coords_src", "coords_dst", "coords_m"))
        # m = m_weights * (g.edata.pop("coords_m") + edge_feats)
        # m = m / (m.norm(dim=-1, keepdim=True) + 1e-8)
        m = m_weights * edge_feats
        m = m / (m.norm(dim=-1, keepdim=True) + 1e-8)
        g.edata["m"] = m
        g.update_all(fn.copy_e("m", "m_"), fn.mean("m_", "node_updates"))
        print('g.ndata["node_updates"]: {}'.format(g.ndata["node_updates"]))
        node_feats = node_feats + g.ndata["node_updates"]
        print('output node_feats: {}'.format(node_feats))

        return node_feats

class EquivariantGeoALIGNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.node_update = EquivariantUpdate(config.model.eq_mlp_layers, config.model.hidden_features)
        self.edge_update = EquivariantUpdate(config.model.eq_mlp_layers, config.model.hidden_features)

    def forward(
        self, 
        g: dgl.DGLGraph, 
        lg: dgl.DGLGraph, 
        coords: torch.Tensor, 
        r: torch.Tensor, 
        w: torch.Tensor, 
        invariant_m_r: torch.Tensor, 
        invariant_m_w: torch.Tensor,
        lattice: torch.Tensor
    ):
        g = g.local_var()
        lg = lg.local_var()

        print('######### EQUIVARIANT EDGE UPDATE ############')
        r = self.edge_update(lg, r, w, invariant_m_w)
        print('######### EQUIVARIANT NODE UPDATE ############')
        coords = self.node_update(g, coords, r, invariant_m_r)

        r, w = compute_geometry(g, lg, coords, lattice)
        print('r after recomputing geometry: {}'.format(r))

        return coords, r, w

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
            MLPLayer(config.model.embedding_features, config.model.hidden_features))
        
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
                ALIGNNConv(
                    config,
                    config.model.hidden_features,
                    config.model.hidden_features,
                )
                for idx in range(config.model.encoder_alignn_layers if model_type == 'encoder' 
                                    else config.model.decoder_alignn_layers)
            ]
        )

        self.eq_geo_layers = nn.ModuleList(
            [
                EquivariantGeoALIGNN(config)
                for idx in range(config.model.encoder_alignn_layers if model_type == 'encoder' 
                    else config.model.decoder_alignn_layers)
            ]
        )
        
        self.gcn_layers = nn.ModuleList(
            [
                EdgeGatedGraphConv(
                    config, 
                    config.model.hidden_features, 
                    config.model.hidden_features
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

        # invariant features
        x = g.ndata.pop("atom_features")
        if self.model_type == 'encoder':
            x = self.atom_embedding(x)
        y = g.edata.pop("bondlength")
        y = self.edge_embedding(y)
        z = self.angle_embedding(lg.edata.pop("bond_angle"))

        # equivariant features
        coords = g.ndata.pop("cart_coords").float()
        r = g.edata.pop("r_cart")
        w = lg.edata.pop("cross_prod")
        
        # ALIGNN updates: update node, edge, triplet features
        for i, (alignn_layer, eq_geo_layer) in enumerate(zip(self.alignn_layers, self.eq_geo_layers)):
            x, y, z, m_r, m_w = alignn_layer(g, lg, x, y, z)
            coords, r, w = eq_geo_layer(g, lg, coords, r, w, m_r, m_w, lattice)

        # gated GCN updates: update node, edge features
        for j, gcn_layer in enumerate(self.gcn_layers):
            x, y, m_r = gcn_layer(g, x, y)

        # readouts
        if self.model_type == 'encoder':
            # mu needs to maintain equivariance
            x_mu = self.x_to_mu(x)

            # logvar should be invariant
            x_logvar = self.x_to_logvar(x)
            coords_logvar = self.coords_to_logvar(coords)
            x_logvar = torch.clamp(x_logvar, min=-10.0, max=10.0)
            coords_logvar = torch.clamp(coords_logvar, min=-10.0, max=10.0)

            return x_mu, x_logvar, coords, coords_logvar, r

        elif self.model_type == 'decoder':
            x = self.atoms_predictor(x)
            # coords = coords % 1.0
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
        z_x = z_x.view(-1, self.config.max_num_atoms, self.config.model.latent_features)
        z_coords = z_coords.view(-1, self.config.max_num_atoms, 3) # B, N, F

        # target, lattice, and connectivity prediction
        target_pred, lattice_pred, real_atoms_probs = self.graph_predictor(z_x)
        mask = (real_atoms_probs > 0.5).detach().squeeze(-1)          # (B, N) bool

        # gate coords without in-place ops; keep grads out of mask
        z_coords = z_coords * mask.unsqueeze(-1).to(z_coords.dtype)   # (B, N, 3)

        # on-the-fly graph construction (use actual batch size)
        B = z_x.size(0)
        dgl_graphs = [build_dgl_graphs(z_x[i], z_coords[i], lattice[i], mask[i],
                self.config.model.cartesian_radius, z_x.device, self.config.max_num_atoms) for i in range(B)]
        g_recon, lg_recon = zip(*dgl_graphs)
        g_recon = dgl.batch(g_recon).local_var()
        lg_recon = dgl.batch(lg_recon).local_var()

        atoms_recon, coords_recon = self.graph_decoder(g_recon, lg_recon, lattice)
        frac_coords_recon = cart_to_frac(coords_recon, lattice, self.config.max_num_atoms)

        print('coords_recon: {}'.format(coords_recon))
        print('frac_coords_recon: {}'.format(frac_coords_recon))

        return atoms_recon, frac_coords_recon, real_atoms_probs, lattice_pred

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

        return atoms_recon, coords_recon, real_atoms_probs, lattice_pred, x_mu, x_logvar, coords_mu, coords_logvar, r