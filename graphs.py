from jarvis.core.atoms import get_supercell_dims
from jarvis.core.specie import Specie
from jarvis.core.utils import random_colors
import numpy as np
import pandas as pd
from collections import OrderedDict
from jarvis.analysis.structure.neighbors import NeighborsAnalysis
from jarvis.core.specie import chem_data, get_node_attributes
import math
import os
import random

# from jarvis.core.atoms import Atoms
from collections import defaultdict
from typing import List, Tuple, Sequence, Optional
from dgl.data import DGLDataset

import torch
import torch.nn.functional as F
import dgl

def canonize_edge(
    src_id,
    dst_id,
    src_image,
    dst_image,
):
    """Compute canonical edge representation.

    Sort vertex ids
    shift periodic images so the first vertex is in (0,0,0) image
    """
    # store directed edges src_id <= dst_id
    if dst_id < src_id:
        src_id, dst_id = dst_id, src_id
        src_image, dst_image = dst_image, src_image

    # shift periodic images so that src is in (0,0,0) image
    if not np.array_equal(src_image, (0, 0, 0)):
        shift = src_image
        src_image = tuple(np.subtract(src_image, shift))
        dst_image = tuple(np.subtract(dst_image, shift))

    assert src_image == (0, 0, 0)

    return src_id, dst_id, src_image, dst_image

def nearest_neighbor_edges(
    structure=None,
    cutoff=8,
    max_neighbors=12,
    id=None,
    use_canonize=False,
):
    """Construct k-NN edge list."""
    # returns List[List[Tuple[site, distance, index, image]]]
    all_neighbors = structure.get_all_neighbors(r=cutoff)

    # if a site has too few neighbors, increase the cutoff radius
    min_nbrs = min(len(neighborlist) for neighborlist in all_neighbors)

    attempt = 0
    # print ('cutoff=',all_neighbors)
    if min_nbrs < max_neighbors:
        # print("extending cutoff radius!", attempt, cutoff, id)
        lat = structure.lattice
        if cutoff < max(lat.a, lat.b, lat.c):
            r_cut = max(lat.a, lat.b, lat.c)
        else:
            r_cut = 2 * cutoff
        attempt += 1

        return nearest_neighbor_edges(
            structure=structure,
            use_canonize=use_canonize,
            cutoff=r_cut,
            max_neighbors=max_neighbors,
            id=id,
        )
    # build up edge list
    # NOTE: currently there's no guarantee that this creates undirected graphs
    # An undirected solution would build the full edge list where nodes are
    # keyed by (index, image), and ensure each edge has a complementary edge

    # indeed, JVASP-59628 is an example of a calculation where this produces
    # a graph where one site has no incident edges!

    # build an edge dictionary u -> v
    # so later we can run through the dictionary
    # and remove all pairs of edges
    # so what's left is the odd ones out
    edges = defaultdict(set)
    for site_idx, neighborlist in enumerate(all_neighbors):
        # sort on distance
        neighborlist = sorted(neighborlist, key=lambda x: x[2])
        distances = np.array([nbr[2] for nbr in neighborlist])
        ids = np.array([nbr[1] for nbr in neighborlist])
        images = np.array([nbr[3] for nbr in neighborlist])

        # find the distance to the k-th nearest neighbor
        max_dist = distances[max_neighbors - 1]
        # max_dist = distances[max_neighbors - 1]

        # keep all edges out to the neighbor shell of the k-th neighbor
        ids = ids[distances <= max_dist]
        images = images[distances <= max_dist]
        distances = distances[distances <= max_dist]

        # keep track of cell-resolved edges
        # to enforce undirected graph construction
        for dst, image in zip(ids, images):
            src_id, dst_id, src_image, dst_image = canonize_edge(site_idx, dst, (0, 0, 0), tuple(image))
            if use_canonize:
                edges[(src_id, dst_id)].add(dst_image)
            else:
                edges[(site_idx, dst)].add(tuple(image))

    return edges


def build_undirected_edgedata(structure=None,edges={}):
    """Build undirected graph data from edge set.

    edges: dictionary mapping (src_id, dst_id) to set of dst_image
    r: cartesian displacement vector from src -> dst
    shifts: lattice image vector from src -> dst
    """
    u, v, r, shifts = [], [], [], []
    for (src_id, dst_id), images in edges.items():
        for dst_image in images:
            # fractional coordinate for periodic image of dst
            dst_coord = structure.frac_coords[dst_id] + dst_image
            # cartesian displacement vector pointing from src -> dst
            d = structure.lattice.cart_coords(
                dst_coord - structure.frac_coords[src_id]
            )
            # add edges for both directions
            for uu, vv, dd, shift in [
                (src_id, dst_id, d, dst_image),
                (dst_id, src_id, -d, tuple(-np.array(dst_image))),
            ]:
                u.append(uu)
                v.append(vv)
                r.append(dd)
                shifts.append(shift)
    
    # Convert to tensors
    u = torch.tensor(u)
    v = torch.tensor(v)
    r = torch.tensor(np.array(r)).type(torch.get_default_dtype())
    shifts = torch.tensor(shifts, dtype=torch.int64)

    return u, v, r, shifts

def compute_bond_cosines_and_cross(edges):
    """Compute bond angle cosines from bond displacement vectors."""
    # line graph edge: (a, b), (b, c)
    # `a -> b -> c`
    # use law of cosines to compute angles cosines
    # negate src bond so displacements are like `a <- b -> c`
    # cos(theta) = ba \dot bc / (||ba|| ||bc||)
    r1 = -edges.src["r"]
    r2 = edges.dst["r"]
    bond_cosine = torch.sum(r1 * r2, dim=1) / (torch.norm(r1, dim=1) * torch.norm(r2, dim=1))
    bond_cosine = torch.clamp(bond_cosine, -1, 1)
    cross_prod = torch.cross(r1, r2, dim=-1)
    return {"bond_angle": bond_cosine, "cross_prod": cross_prod}

def atom_dgl_multigraph(
    structure=None,
    neighbor_strategy="k-nearest",
    cutoff=8.0,
    max_neighbors=12,
    atom_features="cgcnn",
    id: Optional[str] = None,
    compute_line_graph: bool = True,
    use_canonize: bool = True,
):
    """Obtain a DGLGraph for Atoms object, including edge shifts."""
    if neighbor_strategy == "k-nearest":
        edges = nearest_neighbor_edges(
            structure=structure,
            cutoff=cutoff,
            max_neighbors=max_neighbors,
            id=id,
            use_canonize=use_canonize,
        )
        u, v, r, shifts = build_undirected_edgedata(structure, edges)
    elif neighbor_strategy == "radius_graph":
        raise NotImplementedError("shifts not implemented for radius_graph")
    else:
        raise ValueError("Not implemented yet", neighbor_strategy)
    
    # get node features
    sps_features = []
    for ii, s in enumerate(structure.elements):
        feat = list(get_node_attributes(s, atom_features=atom_features))
        sps_features.append(feat)
    sps_features = np.array(sps_features)
    node_features = torch.tensor(sps_features).type(torch.get_default_dtype())
    atomic_numbers = torch.tensor(np.array(structure.atomic_numbers))

    g = dgl.graph((u, v))
    g.ndata["atom_features"] = node_features.float()
    g.ndata["atomic_numbers"] = atomic_numbers.float()
    g.edata["r"] = r.float()
    g.edata["bondlength"] = torch.norm(r, dim=1).float()
    g.ndata["frac_coords"] = torch.tensor(structure.frac_coords).float()

    if compute_line_graph:
        lg = g.line_graph(shared=True)
        lg.apply_edges(compute_bond_cosines_and_cross)
        return g, lg
    else:
        return g

def build_dgl_graphs(x_embedding, coords_embedding, edges_pred, lattice, max_num_atoms, device):
    u_pred, v_pred = edges_pred[0], edges_pred[1]
    if len(u_pred) == 0 or len(v_pred) == 0:
        u_pred = torch.randint(0, max_num_atoms, (50,))
        v_pred = torch.randint(0, max_num_atoms, (50,))
    else:
        u_pred = torch.tensor(u_pred)
        v_pred = torch.tensor(v_pred)
    g = dgl.graph((u_pred, v_pred)).to(device)
    if g.num_nodes() < max_num_atoms:
        g.add_nodes(max_num_atoms-g.num_nodes())
    g.ndata["atom_features"] = x_embedding
    g.ndata["frac_coords"] = coords_embedding
    r = get_neighbor_pbc_distance_vectors(coords_embedding, u_pred, v_pred, lattice)
    g.edata["r"] = r
    g.edata["bondlength"] = torch.linalg.norm(r, dim=-1)

    lg = g.line_graph(shared=True)
    lg.apply_edges(compute_bond_cosines_and_cross)
    
    # print('g: {}, lg: {}'.format(g, lg))

    return g, lg

def get_batched_graph_adj(g):
    graphs = dgl.unbatch(g)
    adj_list = []
    for g_i in graphs:
        src, dst = g_i.edges()
        num_nodes = g_i.num_nodes()
        
        # Create dense adjacency matrix
        adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
        adj[src, dst] = 1.0
        
        adj_list.append(adj)
    return torch.stack(adj_list)

def get_neighbor_pbc_distance_vectors(coords_embedding, u_pred, v_pred, lattice):
    # Step 1: Get fractional displacements
    delta_frac = coords_embedding[v_pred] - coords_embedding[u_pred]  # shape (E, 3)

    # Step 2: Wrap under PBC: bring to range [-0.5, 0.5)
    delta_frac = (delta_frac - torch.round(delta_frac)).float()  # wrapped fractional vector

    # Step 3: Convert to Cartesian using predicted lattice
    delta_cart = delta_frac @ lattice  # shape (E, 3)

    return delta_cart

def get_all_pbc_distances(coords_embedding, lattice):
    # Step 1: Get fractional displacements
    delta_frac = coords_embedding[v_pred] - coords_embedding[u_pred]  # shape (E, 3)

    # Step 2: Wrap under PBC: bring to range [-0.5, 0.5)
    delta_frac = (delta_frac - torch.round(delta_frac)).float()  # wrapped fractional vector

    # Step 3: Convert to Cartesian using predicted lattice
    delta_cart = delta_frac @ lattice  # shape (E, 3)

    return delta_cart