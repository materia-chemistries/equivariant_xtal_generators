import dgl
import torch
from dgl.data import DGLDataset
from typing import List, Tuple, Sequence, Optional
from pymatgen.core import Structure
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.analysis.graphs import StructureGraph
from dgl.data import DGLDataset
from torch.utils.data import Dataset
import numpy as np
from collections import defaultdict
import copy
import os
import time
import pickle
from data_utils import create_extended_graph, create_extended_adj, bin_coords

class GraphsOnlyDataset(DGLDataset):
    """
    Dataset of crystal DGLGraphs.
    
    """

    def __init__(self, graphs, adj_matxs, zeolite_codes):
        """Pytorch Dataset for atomistic graphs.

        `graphs`: DGLGraph representations corresponding to rows in `df`
        `line_graphs`: DGLGraph representations corresponding to rows in `df`
        `labels`: key for label column in `df`
        """
        self.graphs = graphs
        self.adj_matxs = adj_matxs
        self.zeolite_codes = zeolite_codes
        self.prepare_batch = prepare_dgl_batch

    def __len__(self):
        """Get length."""
        return len(self.zeolite_codes)

    def __getitem__(self, idx):
        """Get StructureDataset sample."""
        g = self.graphs[idx]
        adj_matx = self.adj_matxs[idx]
        code = self.zeolite_codes[idx]

        return g, adj_matx, code

    @staticmethod
    def collate(samples):
        """Dataloader helper to batch graphs cross `samples`."""
        graphs, adj_matxs, zeolite_codes = map(list, zip(*samples))
        batched_graph = dgl.batch(graphs)
        return batched_graph, adj_matxs, zeolite_codes

class EGNNDataset(Dataset):
    """
    Dataset for EGNN and EGAE.
    """

    def __init__(self, data_dict):
        # self.coords = data_dict['atom_coords_lst']
        self.extended_coords = data_dict['atom_coords_extended_lst']
        self.node_feats = data_dict['node_feats']
        self.neighbor_inds = data_dict['neighbors_inds']
        # self.extended_adj = data_dict['adj_matxs_extended']
        self.lattice_mats = data_dict['lattice_mats']
        self.compositions = data_dict['compositions']
        self.cif_ids = data_dict['cif_ids']
        # self.edge_feats = edge_feats

    def __len__(self):
        """Get length."""
        return len(self.cif_ids)

    def __getitem__(self, idx):
        """Get StructureDataset sample."""
        # coords = self.coords[idx]
        extended_coords = self.extended_coords[idx]
        node_feats = self.node_feats[idx]
        neighbor_inds = self.neighbor_inds[idx]
        # extended_adj = self.extended_adj[idx]
        lattice_mat = self.lattice_mats[idx]
        composition = self.compositions[idx]
        cif_id = self.cif_ids[idx]

        return extended_coords, node_feats, neighbor_inds, lattice_mat, composition, cif_id

class EGNNDatasetNormalized(Dataset):
    """
    Dataset for EGNN and EGAE.
    """

    def __init__(self, data_dict):
        # self.coords = data_dict['atom_coords_lst']
        # self.extended_coords = data_dict['atom_coords_extended_lst']
        self.normalized_extended_coords = data_dict['normalized_extended_coords_lst']
        self.extended_coords_mean = data_dict['atom_coords_extended_mean_lst']
        self.extended_coords_global_std = data_dict['global_std_lst']
        self.node_feats = data_dict['node_feats']
        self.neighbor_inds = data_dict['neighbors_inds']
        self.compositions = data_dict['compositions']
        self.cif_ids = data_dict['cif_ids']

    def __len__(self):
        """Get length."""
        return len(self.cif_ids)

    def __getitem__(self, idx):
        """Get StructureDataset sample."""
        # coords = self.coords[idx]
        # extended_coords = self.extended_coords[idx]
        normalized_extended_coords = self.normalized_extended_coords[idx]
        extended_coords_mean = self.extended_coords_mean[idx]
        extended_coords_global_std = self.extended_coords_global_std[idx]
        node_feats = self.node_feats[idx]
        neighbor_inds = self.neighbor_inds[idx]
        composition = self.compositions[idx]
        cif_id = self.cif_ids[idx]

        # return coords, extended_coords, normalized_extended_coords, extended_coords_mean, extended_coords_global_std, node_feats, neighbor_inds, composition, cif_id#, edge_feats, adj
        return normalized_extended_coords, extended_coords_mean, extended_coords_global_std, node_feats, neighbor_inds, composition, cif_id

class EGNNGraphs(DGLDataset):
    """
    Dataset for EGNN and EGAE.
    For Jarvis structures, comment out lattice params code.
    """

    def __init__(self, data_dict):
        self.graphs = data_dict['graphs']
        self.line_graphs = data_dict['line_graphs']
        self.lattice_mats = data_dict['lattice_mats']
        self.lattice_params = data_dict['lattice_params']
        self.compositions = data_dict['compositions']
        self.cif_ids = data_dict['cif_ids']
        self.targets = data_dict['targets']

    def __len__(self):
        """Get length."""
        return len(self.cif_ids)

    def __getitem__(self, idx):
        g = self.graphs[idx]
        lg = self.line_graphs[idx]
        lattice_mat = self.lattice_mats[idx]
        lattice_params = self.lattice_params[idx]
        composition = self.compositions[idx]
        cif_id = self.cif_ids[idx]
        targets = self.targets[idx]

        return g, lg, lattice_mat, lattice_params, composition, cif_id, targets

    @staticmethod
    def collate_line_graph(samples):
        """Dataloader helper to batch graphs cross `samples`."""
        graphs, line_graphs, lattice_mats, compositions, cif_ids, targets = map(list, zip(*samples))
        batched_graph = dgl.batch(graphs)
        batched_line_graph = dgl.batch(line_graphs)
        return batched_graph, batched_line_graph, lattice_mats, lattice_params, compositions, cif_ids, targets


