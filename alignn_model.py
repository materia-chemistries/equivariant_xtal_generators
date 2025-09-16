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
from graphs import build_dgl_graphs, compute_edge_vectors_batched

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
        edge_vectors: torch.Tensor,       # shape: (E, 3), directional vectors between atoms
        lattice: torch.Tensor,            # shape: (3, 3), lattice matrix
    ):
        g = g.local_var()

        # Edge attention (scalar update)
        # print('node_feats scale: {}, {}'.format(node_feats.min().item(), node_feats.max().item()))
        # print('edge_feats scale: {}, {}'.format(edge_feats.min().item(), edge_feats.max().item()))
        g.ndata["e_src"] = self.src_gate(node_feats)
        g.ndata["e_dst"] = self.dst_gate(node_feats)
        g.apply_edges(fn.u_add_v("e_src", "e_dst", "e_nodes"))
        m = g.edata.pop("e_nodes") + self.edge_gate(edge_feats)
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

        # --- Equivariant coordinate update ---
        coord_logits = self.coord_mlp(m)  # shape: (E, 1)
        g.edata["coord_logits"] = coord_logits
        g.edata["alpha"] = edge_softmax(g, g.edata["coord_logits"])  # attention
        coord_updates = g.edata["alpha"] * edge_vectors / (edge_vectors.norm(dim=-1, keepdim=True) + 1e-8)  # shape: (E, 3)
        # print('coord_weights scale: {}, {}'.format(coord_weights.min().item(), coord_weights.max().item()))
        g.edata["coord_updates"] = coord_updates

        g.update_all(fn.copy_e("coord_updates", "m"), fn.sum("m", "delta_x"))
        coords = coords + g.ndata["delta_x"]

        r = compute_edge_vectors_batched(g, coords, lattice, self.graph_type, self.config.cartesian_radius)

        # print('x scale: {}, {}'.format(x.min().item(), x.max().item()))
        # print('y scale: {}, {}'.format(y.min().item(), y.max().item()))
        # print('new_coords scale: {}, {}'.format(new_coords.min().item(), new_coords.max().item()))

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
                    config,
                    config.model.hidden_features,
                    config.model.hidden_features,
                )
                for idx in range(config.model.alignn_layers)
            ]
        )
        
        self.gcn_layers = nn.ModuleList(
            [
                EquivariantEdgeGatedGraphConv(
                    config, config.model.hidden_features, config.model.hidden_features, 'atomistic'
                )
                for idx in range(self.config.model.gcn_layers)
            ]
        )

        if model_type == 'encoder':
            self.x_to_mu = nn.Linear(self.config.model.hidden_features, self.config.model.latent_features)
            self.x_to_logvar = nn.Linear(self.config.model.hidden_features, self.config.model.latent_features)
            self.coords_to_mu = nn.Linear(3, 3)
            self.coords_to_logvar = nn.Linear(3, 3)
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
        coords = g.ndata.pop("frac_coords").float()

        if self.model_type == 'encoder':
            x = self.atom_embedding(x)

        # initial bond features
        y = g.edata.pop("bondlength")
        y = self.edge_embedding(y)
        if self.config.cartesian_radius: 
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
            x, y, coords, r = gcn_layer(g, x, y, coords, r, lattice)

        # readouts
        if self.model_type == 'encoder':
            # mu needs to maintain equivariance
            x_mu = self.x_to_mu(x)
            coords_mu = self.coords_to_mu(coords)

            # logvar should be invariant
            x_logvar = self.x_to_logvar(x)
            coords_logvar = self.coords_to_logvar(coords)
            # logvar = self.logvar_mlp(torch.cat([x_logvar, coords_logvar], dim = -1))
            x_logvar = torch.clamp(x_logvar, min=-10.0, max=10.0)
            coords_logvar = torch.clamp(coords_logvar, min=-10.0, max=10.0)

            return x_mu, x_logvar, coords_mu, coords_logvar

        elif self.model_type == 'decoder':
            x = self.atoms_predictor(x)
            # coords = coords % 1.0
            return x, coords
    
class PoolAndPredict(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.property_predictor = nn.Sequential(*[MLPLayer(config.model.latent_features, config.model.latent_features) 
                                    for i in range(config.model.property_predictor_layers-1)],
                                    nn.Linear(config.model.latent_features, config.model.num_targets))
        self.lattice_predictor = nn.Sequential(*[MLPLayer(config.model.latent_features, config.model.latent_features) 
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
        z_coords = z_coords.view(-1, self.config.max_num_atoms, 3)

        # target, lattice, and connectivity prediction
        target_pred, lattice_pred, real_atoms_probs = self.graph_predictor(z_x)
        real_atoms_pred = (real_atoms_probs > 0.5).view(-1, self.config.max_num_atoms)

        # on the fly graph construction
        dgl_graphs = [build_dgl_graphs(z_x[i], z_coords[i], lattice[i], real_atoms_pred[i], z_x.device, self.config.max_num_atoms) for i in range(self.config.batch_size)]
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
        x_mu, x_logvar, coords_mu, coords_logvar = self.encoder(g, lg, lattice)
        z_x = self.reparameterize(x_mu, x_logvar)
        z_coords = self.reparameterize(coords_mu, coords_logvar)
        atoms_recon, coords_recon, real_atoms_probs, lattice_pred = self.decoder(z_x, z_coords, lattice)

        return atoms_recon, coords_recon, real_atoms_probs, lattice_pred, x_mu, x_logvar, coords_mu, coords_logvar