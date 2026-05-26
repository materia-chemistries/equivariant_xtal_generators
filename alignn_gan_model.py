from typing import Tuple, Union, Optional

import dgl
import dgl.function as fn
from dgl.nn import AvgPooling
from dgl.nn.functional import edge_softmax
from pymatgen.core.lattice import Lattice

import random
import numpy as np
import torch
from typing import Literal
from torch import nn
from torch.nn import functional as F
from jarvis.core.specie import chem_data, get_node_attributes

from model_utils import lattice_from_parameters_batched
from graphs import build_dgl_graphs, compute_edge_vectors_batched, compute_geometry, get_graphs_from_preds_gan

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

class MLPLayer(nn.Module):
    """Multilayer perceptron layer helper."""

    def __init__(self, in_features: int, out_features: int, batchnorm: bool = True):
        """Linear, Batchnorm, SiLU layer."""
        super().__init__()
        if batchnorm: 
            self.layer = nn.Sequential(
                nn.Linear(in_features, out_features),
                nn.LayerNorm(out_features),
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
    """
    Equivariant update analogous to EdgeGatedGraphConv.

    If g is an atomistic graph:
        node_feats = cartesian coordinates (num atoms x 3)
        edge_feats = cartesian distance vector, equaling difference between cartesinan coordinates (num bonds x 3)
        invariant_m = transformation of atomic and bond distance features (num bonds x hidden feat)

    If g is a line graph (lg):
        node_feats = cartesian distance vector, same as edge_feats for atomistic graph (num bonds x 3)
        edge_feats = cross product between cartesian distance vectors (num triplets x 3)
        invariant_m = transformation of bond distance and angle features (num triplets x hidden feat)

    Steps:
        1) map invariant_m to scaler m_weights.
        2) normalize edge_feats.
        3) use m_weights to scale normalized edge_feats.
        4) update node feats by aggregating and adding edge_feats.
    """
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
        # print('input node_feats: {}'.format(node_feats))

        m_weights = self.coord_mlp(invariant_m)  # shape: (E, 1)
        e_normed = edge_feats / (edge_feats.norm(dim=-1, keepdim=True) + 1e-8)
        m = m_weights * e_normed
        g.edata["m"] = m
        g.update_all(fn.copy_e("m", "m_"), fn.mean("m_", "node_updates"))
        # print('g.ndata["node_updates"]: {}'.format(g.ndata["node_updates"]))
        # equivariant update of node features
        node_feats = node_feats + g.ndata["node_updates"]
        # print('output node_feats: {}'.format(node_feats))

        return node_feats

class EquivariantGeoALIGNN(nn.Module):
    """
    Equivariant update analagous to ALIGNNConv.

    Steps:
        1) Propagate cross products to update distance vector information.
        2) Propagate distance vectors to update coordinate information.
    """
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
        invariant_m_w: torch.Tensor
    ):
        g = g.local_var()
        lg = lg.local_var()

        # print('######### EQUIVARIANT EDGE UPDATE ############')
        r = self.edge_update(lg, r, w, invariant_m_w)
        # print('######### EQUIVARIANT NODE UPDATE ############')
        coords = self.node_update(g, coords, r, invariant_m_r)

        return coords

class EquALIGNN(nn.Module):
    """
    Equivariant modification of the atomistic line graph network.
    Used as the GENERATOR in the ALIGNNGAN.

    Chain alternating gated graph convolution updates on crystal graph and atomistic line graph.

    Logic
        Standard invariant transformation of nodes with ALIGNN.
        Equivariant update of coordinates.
        Recompute graph to obtain new edges, new bond distances, new bond angles based on updated coordinates.
        Node features are maintained from invariant update, but edge features are replaced with new bond distances/angles.
    """

    def __init__(self, config):
        """Initialize class with number of input features, conv layers."""
        super().__init__()
        
        self.config = config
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
                for idx in range(config.model.gen_alignn_layers)
            ]
        )

        self.eq_alignn_layers = nn.ModuleList(
            [
                EquivariantGeoALIGNN(config) for idx in range(config.model.gen_alignn_layers)
            ]
        )
        
        self.gcn_layers = nn.ModuleList(
            [
                EdgeGatedGraphConv(
                    config, 
                    config.model.hidden_features, 
                    config.model.hidden_features
                )
                for idx in range(config.model.gen_gcn_layers)
            ]
        )

        self.eq_gcn_layers = nn.ModuleList(
            [
                EquivariantUpdate(config.model.eq_mlp_layers, config.model.hidden_features) for idx in range(config.model.gen_gcn_layers)
            ]
        )

        # note: nn.CrossEntropyLoss() combines logsoftmax with NLLLoss, so nn.Softmax() unnecessary
        self.atoms_predictor = nn.Linear(self.config.model.hidden_features, self.config.num_atom_types) 

    def forward(self, g, lg, lattice_mats, tau=1.0, hard=False):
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
        x = self.atom_embedding(x)
        y = g.edata.pop("bondlength")
        y = self.edge_embedding(y)
        z = lg.edata.pop("bond_angle")
        z = self.angle_embedding(z)

        # equivariant features
        coords = g.ndata.pop("cart_coords").float()
        r = g.edata.pop("r_cart")
        w = lg.edata.pop("cross_prod")
        
        # ALIGNN updates: update node, edge, triplet features
        for i, (alignn_layer, eq_geo_layer) in enumerate(zip(self.alignn_layers, self.eq_alignn_layers)):
            x, y, z, m_r, m_w = alignn_layer(g, lg, x, y, z)
            coords = eq_geo_layer(g, lg, coords, r, w, m_r, m_w)

            #RECOMPUTE GRAPH
            #unbatch and split
            unbatched_g = dgl.unbatch(g)
            coords_split = torch.split(coords, [gg.num_nodes() for gg in unbatched_g], dim=0)
            x_split = torch.split(x, [gg.num_nodes() for gg in unbatched_g], dim=0)

            #rebuild graphs
            new_gs = [build_dgl_graphs(x_split[j], coords_split[j], lattice_mats[j], x.device) for j in range(self.config.batch_size)]
            g, lg = zip(*new_gs)
            g = dgl.batch(g).local_var()
            lg = dgl.batch(lg).local_var()

            if ((i!=(len(self.alignn_layers)-1)) or (len(self.gcn_layers)!=0)):
                # invariant features
                _ = g.ndata.pop("atom_features")
                y = g.edata.pop("bondlength")
                y = self.edge_embedding(y)
                z = lg.edata.pop("bond_angle")
                z = self.angle_embedding(z)

                # equivariant features
                coords = g.ndata.pop("cart_coords").float()
                r = g.edata.pop("r_cart")
                w = lg.edata.pop("cross_prod")

        # # gated GCN updates: update node, edge features
        for j, (gcn_layer, eq_gcn_layer) in enumerate(zip(self.gcn_layers, self.eq_gcn_layers)):
            x, y, m_r = gcn_layer(g, x, y)
            coords = eq_gcn_layer(g, coords, r, m_r)

            #RECOMPUTE GRAPH
            #unbatch and split
            unbatched_g = dgl.unbatch(g)
            coords_split = torch.split(coords, [gg.num_nodes() for gg in unbatched_g], dim=0)
            x_split = torch.split(x, [gg.num_nodes() for gg in unbatched_g], dim=0)

            if i!=(len(self.gcn_layers)-1):
                # rebuild graphs - only g is needed for gcn layers
                new_gs = [build_dgl_graphs(x_split[j], coords_split[j], lattice_mats[j], x.device, return_lg = False) for j in range(self.config.batch_size)]
                g = dgl.batch(new_gs).local_var()

                _ = g.ndata.pop("atom_features")
                y = g.edata.pop("bondlength")
                y = self.edge_embedding(y)

                # equivariant features
                coords = g.ndata.pop("cart_coords").float()
                r = g.edata.pop("r_cart")

            else:
                # rebuild graphs - revised lg needed for return
                new_gs = [build_dgl_graphs(x_split[j], coords_split[j], lattice_mats[j], x.device) for j in range(self.config.batch_size)]
                g, lg = zip(*new_gs)
                g = dgl.batch(g).local_var()
                lg = dgl.batch(lg).local_var()

        # convert new atom features to atom types
        atoms_logits_pred = self.atoms_predictor(x)
        atoms_class_probs = F.softmax(atoms_logits_pred, dim=-1)
        #atoms_class_pred = F.gumbel_softmax(atoms_logits_pred, tau=tau, hard=hard)

        return g, lg, atoms_class_probs

class ALIGNN(nn.Module):
    """
    Very similar to the standard atomistic line graph network, but includes additional code for lattice encoding.

    Used as the DISCRIMINATOR in the ALIGNNGAN.

    Chain alternating gated graph convolution updates on crystal graph
    and atomistic line graph.
    """

    def __init__(self, config):
        """Initialize class with number of input features, conv layers."""
        super().__init__()
        # print(config)
        self.config = config

        self.atom_embedding = MLPLayer(
            config.atom_input_features, config.hidden_features
        )

        self.edge_embedding = nn.Sequential(
            RBFExpansion(
                vmin=0,
                vmax=8.0,
                bins=config.edge_input_features,
            ),
            MLPLayer(config.edge_input_features, config.embedding_features),
            MLPLayer(config.embedding_features, config.hidden_features),
        )
        self.angle_embedding = nn.Sequential(
            RBFExpansion(
                vmin=-1,
                vmax=1.0,
                bins=config.triplet_input_features,
            ),
            MLPLayer(config.triplet_input_features, config.embedding_features),
            MLPLayer(config.embedding_features, config.hidden_features),
        )

        self.alignn_layers = nn.ModuleList(
            [
                ALIGNNConv(
                    config,
                    config.hidden_features,
                    config.hidden_features,
                )
                for idx in range(config.disc_alignn_layers)
            ]
        )
        self.gcn_layers = nn.ModuleList(
            [
                EdgeGatedGraphConv(
                    config, 
                    config.hidden_features, 
                    config.hidden_features
                )
                for idx in range(config.disc_gcn_layers)
            ]
        )

        self.lattice_embedding = nn.Sequential(
            MLPLayer(6, config.init_predictor_layers),
            MLPLayer(config.init_predictor_layers, config.init_predictor_layers),
        )

        self.readout = AvgPooling()
        self.fc = nn.Sequential(
            MLPLayer(config.hidden_features+config.init_predictor_layers, config.hidden_features),
            MLPLayer(config.hidden_features, config.hidden_features//2),
            MLPLayer(config.hidden_features//2, 1),
        )

    def forward(self, g, lg, lattice):
        """ALIGNN : start with `atom_features`.

        x: atom features (g.ndata)
        y: bond features (g.edata and lg.ndata)
        z: angle features (lg.edata)
        """
        g = g.local_var()
        lg = lg.local_var()

        # initial node features: atom feature network...
        x = g.ndata.pop("atom_features")
        x = self.atom_embedding(x)

        # initial bond features
        bondlength = g.edata.pop("bondlength")
        y = self.edge_embedding(bondlength)

        # angle features
        z = self.angle_embedding(lg.edata.pop("bond_angle"))

        # ALIGNN updates: update node, edge, triplet features
        for i, alignn_layer in enumerate(self.alignn_layers):
            x, y, z, _, _ = alignn_layer(g, lg, x, y, z)

        # gated GCN updates: update node, edge features
        for j, gcn_layer in enumerate(self.gcn_layers):
            x, y, _ = gcn_layer(g, x, y)

        l = self.lattice_embedding(lattice)

        # pool and classify
        gh = self.readout(g, x)
        h = torch.cat((gh, l), dim = -1)
        logits = self.fc(h)

        return logits #logits are used for WGAN

class Predictor(nn.Module):
    '''
    Predictor logic
        Feed sampled z ~ N(0,1) to MLP to predict num atoms, composition, and lattice
        Assign atom types (elements) by sampling num atoms from the composition's CDF
    '''

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_atoms_predictor = nn.Sequential(*[MLPLayer(config.model.latent_features, config.model.latent_features, batchnorm = False) 
                                    for i in range(config.model.init_predictor_layers-1)],
                                    nn.Linear(config.model.latent_features, 1), nn.Sigmoid())
        self.lattice_predictor = nn.Sequential(*[MLPLayer(config.model.latent_features, config.model.latent_features, batchnorm = False) 
                                    for i in range(config.model.init_predictor_layers-1)],
                                    nn.Linear(config.model.latent_features, 6), nn.Sigmoid())
        atoms_dim = config.num_atom_types# * config.max_num_atoms
        self.composition_predictor = nn.Sequential(*[MLPLayer(config.model.latent_features, config.model.latent_features, batchnorm = False) 
                                    for i in range(config.model.init_predictor_layers-1)],
                                    nn.Linear(config.model.latent_features, atoms_dim))
        self.config = config

    def forward(self, z, tau=1.0, hard=False):
        # N - (B,1)
        num_atoms_pred = torch.round(1 + self.num_atoms_predictor(z)*(self.config.max_num_atoms-1)).long() # ensure at least 1 atom in the graph

        # L - (B,6)
        lattice_logits_pred = self.lattice_predictor(z)
        # restrict lattice lengths and angles
        lattice_lengths_pred = lattice_logits_pred[...,:3] * self.config.max_lattice_length
        lattice_angles_pred = self.config.min_lattice_angle + lattice_logits_pred[...,3:] * (self.config.max_lattice_angle-self.config.min_lattice_angle)
        lattice_params_pred = torch.cat((lattice_lengths_pred, lattice_angles_pred), dim = -1)

        # C - (B,num_atom_types)
        composition_logits = self.composition_predictor(z)

        # use only if you want to sample atoms using the composition
        # # A - (B,max_num_atoms)
        # if hard == False:
        #     elems_pred = self.sample_atoms_from_composition(composition_pred)
        # else:
        #     # multiply num_atoms_pred by composition_pred to get tensor of floats, shape (B,num_atom_types)
        #     # round this tensor to be integers

        return lattice_params_pred, composition_logits, num_atoms_pred#, elems_pred

class EquALIGNNGenerator(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config
        self.predictor = Predictor(config)
        self.generator = EquALIGNN(config)
        self.avg_pooling = AvgPooling()

    def forward(self, z, tau):
        # predict num atoms, atom types, lattice from noise using initial predictor
        lattice_params_pred, composition_logits, num_atoms_pred = self.predictor(z, tau=tau)

        # convert lattice params to lattice matrices
        lattice_mats_pred = lattice_from_parameters_batched(lattice_params_pred)

        # randomly assign fractional or cartesian coordinates using Uniform(0,1)
        init_coords = torch.rand(self.config.batch_size, self.config.max_num_atoms, 3).to(z.device)

        # get atom_dgl_multigraphs
        fake_graphs = [get_graphs_from_preds_gan(self.config,
                                                num_atoms_pred[i].item(),
                                                composition_logits[i], 
                                                init_coords[i], 
                                                lattice_mats_pred[i], 
                                                tau,
                                                z.device)
                        for i in range(self.config.batch_size)]

        g_fake, lg_fake = zip(*fake_graphs)
        g_fake = dgl.batch(g_fake).local_var()
        lg_fake = dgl.batch(lg_fake).local_var()

        # feed graphs to equivariant generator
        # obtain updated predictions for coordinates and atom features after graph convolutions
        g_fake, lg_fake, atoms_class_probs = self.generator(g_fake, lg_fake, lattice_mats_pred, tau=tau)
        atom_features = torch.matmul(atoms_class_probs, self.config.atom_init.to(z.device))
        g_fake.ndata["atoms_class_probs"] = atoms_class_probs.float()
        g_fake.ndata["atom_features"] = atom_features.float()
        # g_fake.ndata["atomic_numbers"] = atoms_class_pred.long()

        target_comp = F.softmax(composition_logits, dim=-1)
        pred_comp = self.avg_pooling(g_fake, g_fake.ndata.pop("atoms_class_probs"))

        return g_fake, lg_fake, lattice_params_pred, target_comp, pred_comp