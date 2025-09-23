# from jarvis.core.atoms import get_superlattice_dims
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
from ase.neighborlist import primitive_neighbor_list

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

def nearest_neighbor_edges(structure, cutoff=8, max_neighbors=12, id=None, use_canonize=False, structure_type='jarvis'):
    assert structure_type in ['jarvis', 'pymatgen']
    # neighbors: JARVIS -> tuples; pymatgen -> PeriodicNeighbor objs

    if structure_type == 'jarvis':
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

        edges = defaultdict(set)
        for site_idx, neighborlist in enumerate(all_neighbors):
            # sort on distance
            neighborlist = sorted(neighborlist, key=lambda x: x[2])
            distances = np.array([nbr[2] for nbr in neighborlist])
            ids = np.array([nbr[1] for nbr in neighborlist])
            images = np.array([nbr[3] for nbr in neighborlist])

            # find the distance to the k-th nearest neighbor
            max_dist = distances[max_neighbors - 1]

            # keep all edges out to the neighbor shell of the k-th neighbor
            ids = ids[distances <= max_dist]
            images = images[distances <= max_dist]
            distances = distances[distances <= max_dist]

            # keep track of lattice-resolved edges
            # to enforce undirected graph construction
            for dst, image in zip(ids, images):
                src_id, dst_id, src_image, dst_image = canonize_edge(site_idx, dst, (0, 0, 0), tuple(image))
                if use_canonize:
                    edges[(src_id, dst_id)].add(dst_image)
                else:
                    edges[(site_idx, dst)].add(tuple(image))

    elif structure_type == 'pymatgen':
        all_neighbors = structure.get_all_neighbors(r=cutoff, include_index=True)
        key      = lambda n: n.nn_distance
        get_dist = lambda n: n.nn_distance
        get_id   = lambda n: n.index
        get_img  = lambda n: tuple(n.image)

        # ensure enough neighbors; if not, expand cutoff and retry
        if min(len(nbl) for nbl in all_neighbors) < max_neighbors:
            lat = structure.lattice
            r_cut = max(cutoff*2, max(lat.a, lat.b, lat.c))
            return nearest_neighbor_edges(structure, r_cut, max_neighbors, id=id, use_canonize=use_canonize, structure_type=structure_type)

        edges = defaultdict(set)
        for src, nbl in enumerate(all_neighbors):
            nbl = sorted(nbl, key=key)
            dists = np.array([get_dist(n) for n in nbl])
            ids = np.array([get_id(n) for n in nbl])
            imgs = np.array([get_img(n) for n in nbl])

            max_dist = dists[max_neighbors - 1]
            mask = dists <= max_dist
            ids, imgs = ids[mask], imgs[mask]

            for dst, img in zip(ids, imgs):
                s_id, d_id, s_im, d_im = canonize_edge(src, dst, (0,0,0), tuple(img))
                if use_canonize:
                    edges[(s_id, d_id)].add(d_im)
                else:
                    edges[(src, dst)].add(tuple(img))

    return edges

def build_undirected_edgedata(structure=None,edges={},structure_type='jarvis'):
    """Build undirected graph data from edge set.

    edges: dictionary mapping (src_id, dst_id) to set of dst_image
    r: cartesian displacement vector from src -> dst
    shifts: lattice image vector from src -> dst
    """
    u, v, r_frac, r_cart, shifts = [], [], [], [], []
    assert structure_type in ['jarvis', 'pymatgen']
    if structure_type == 'jarvis':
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
    elif structure_type == 'pymatgen':
        lat = structure.lattice
        frac = np.asarray(structure.frac_coords)
        for (i, j), imgs in edges.items():
            for img in imgs:
                d_cart = lat.get_cartesian_coords((frac[j] + np.asarray(img)) - frac[i])
                d_frac = frac[j] + np.asarray(img) - frac[i]
                for uu, vv, dd, df, sh in ((i, j, d_cart, d_frac, img), (j, i, -d_cart, -d_frac, tuple(-np.asarray(img)))):
                    u.append(uu)
                    v.append(vv)
                    r_cart.append(dd)
                    r_frac.append(df)
                    shifts.append(sh)
        u = torch.tensor(u)
        v = torch.tensor(v)
        r_frac = torch.tensor(np.array(r_frac)).type(torch.get_default_dtype())
        r_cart = torch.tensor(np.array(r_cart)).type(torch.get_default_dtype())
        shifts = torch.tensor(shifts, dtype=torch.int64)

    return u, v, r_frac, r_cart, shifts

def compute_bond_cosines_and_cross(edges, eps=1e-12):
    """Compute bond angle cosines from bond displacement vectors."""
    # line graph edge: (a, b), (b, c)
    # `a -> b -> c`
    # use law of cosines to compute angles cosines
    # negate src bond so displacements are like `a <- b -> c`
    # cos(theta) = ba \dot bc / (||ba|| ||bc||)
    r1 = -edges.src["r_cart"]
    r2 = edges.dst["r_cart"]
    n1 = torch.norm(r1, dim=1)
    n2 = torch.norm(r2, dim=1)
    denom = n1 * n2
    dot = (r1 * r2).sum(dim=1)
    mask = denom > eps
    bond_cosine = torch.zeros_like(denom)
    bond_cosine[mask] = dot[mask] / denom[mask]
    bond_cosine = torch.clamp(bond_cosine, -1.0, 1.0)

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
    structure_type: str = 'jarvis'
):
    """Obtain a DGLGraph for Atoms object, including edge shifts."""
    if neighbor_strategy == "k-nearest":
        edges = nearest_neighbor_edges(
            structure=structure,
            cutoff=cutoff,
            max_neighbors=max_neighbors,
            id=id,
            use_canonize=use_canonize,
            structure_type=structure_type
        )
        u, v, r_frac, r_cart, shifts = build_undirected_edgedata(structure, edges, structure_type)
    elif neighbor_strategy == "radius_graph":
        raise NotImplementedError("shifts not implemented for radius_graph")
    else:
        raise ValueError("Not implemented yet", neighbor_strategy)
    
    # get node features
    sps_features = []
    if structure_type == 'jarvis':
        elements = structure.elements
    elif structure_type == 'pymatgen':
        elements = [site.species_string for site in structure]
    for ii, s in enumerate(elements):
        feat = list(get_node_attributes(s, atom_features=atom_features))
        sps_features.append(feat)
    sps_features = np.array(sps_features)
    node_features = torch.tensor(sps_features).type(torch.get_default_dtype())
    atomic_numbers = torch.tensor(np.array(structure.atomic_numbers))

    g = dgl.graph((u, v))
    g.ndata["atom_features"] = node_features.float()
    g.ndata["atomic_numbers"] = atomic_numbers.float()
    g.edata["r_frac"] = r_frac.float()
    g.edata["r_cart"] = r_cart.float()
    g.edata["bondlength"] = torch.norm(r_cart, dim=1).float()
    g.edata["shifts"] = shifts
    g.ndata["frac_coords"] = torch.tensor(structure.frac_coords).float()
    g.ndata["cart_coords"] = torch.tensor(structure.cart_coords).float()

    if compute_line_graph:
        lg = g.line_graph(shared=True)
        lg.apply_edges(compute_bond_cosines_and_cross)
        return g, lg
    else:
        return g

def build_dgl_graphs(x_embedding, coords_embedding, lattice, real_atoms, cartesian_radius, device, max_num_nodes):
    '''
    Builds dgl graphs using coordinate and atom feature embeddings.
    '''
    # Graphs need at least two real atoms - accounting for edge cases (usually in the first epoch when real_atoms inaccurate).
    if torch.sum(real_atoms) == 0:
        idx = torch.randperm(40, device=real_atoms.device)[:2]  # two distinct indices
        real_atoms[idx] = 1 
    elif torch.sum(real_atoms) == 1:
        one_ind = torch.nonzero(real_atoms.squeeze(), as_tuple=True)[0].item()
        inds = torch.randperm(40, device=real_atoms.device)[:2]
        idx = inds[1] if inds[0].item() == one_ind else inds[0]
        real_atoms[idx] = 1

    # Attain edges and interatomic distances based on coordinates.
    # Only predicted real atoms are included in edges.
    src, dst, shifts, r = knn12_from_ase(coords_embedding, lattice, real_atoms, cartesian_radius)
    shifts, r = shifts.to(device), r.to(device)
    g = dgl.graph((src, dst), num_nodes = max_num_nodes).to(device)

    g.ndata["atom_features"] = x_embedding
    g.ndata["frac_coords"] = coords_embedding
    g.edata["shifts"] = shifts

    if cartesian_radius:
        # g.ndata["cart_coords"] = coords_embedding
        g.edata["r_cart"] = r
        g.edata["bondlength"] = torch.linalg.norm(r, dim=-1)
    else:
        # g.ndata["frac_coords"] = coords_embedding
        g.edata["r_frac"] = r
        g.edata["r_cart"] = torch.zeros_like(r)
        r_cart_approx = torch.matmul(r, lattice)
        g.edata["bondlength"] = torch.linalg.norm(r_cart_approx, dim=-1)

    lg = g.line_graph(shared=True)
    lg.apply_edges(compute_bond_cosines_and_cross)

    return g, lg

def knn12_from_ase(frac, lattice, real_atoms, cartesian_radius, k=12, cutoff=8.0):
    """
    frac: (N,3) fractional coords 
    lattice: (3,3) lattice matrix
    real_atoms : (N,) boolean mask

    returns:
      src    : (E,) LongTensor
      dst    : (E,) LongTensor
      shifts : (E,3) LongTensor (integer image shifts)
      vecs   : (E,3) FloatTensor (displacement vectors - cartesian or fractional)
    """
    # NumPy for ASE
    frac_np = frac.detach().cpu().numpy()
    lattice_np = lattice.detach().cpu().numpy()
    mask_np = real_atoms.detach().cpu().numpy()
    real_idx = np.flatnonzero(mask_np) #indices of nonzero (real) atoms

    # neighbor list on compact (real-only) structure
    # i, j are local indices
    i, j, S, d = primitive_neighbor_list(
        "ijSd", pbc=[1,1,1], cell=lattice_np,
        positions=frac_np[real_idx], cutoff=cutoff, use_scaled_positions=True)# use_scaled_positions=cartesian_radius)
    # i lives in range [0, len(real_idx)]
    # real_idx[i] maps local indices back to global indices
    gi = real_idx[i]
    gj = real_idx[j]

    src, dst, shifts, vecs = [], [], [], []
    for u in real_idx:                      # iterate only real (global) atoms
        m = (gi == u)
        if not np.any(m):
            continue
        jj, SS, dd = gj[m], S[m], d[m]

        # stable sort + take up to k (if fewer available, take what's there)
        take = np.argsort(dd, kind="mergesort")[:min(k, len(jj))]
        jj, SS = jj[take], SS[take]

        dfrac = frac_np[jj] + SS - frac_np[u]   # (k,3)
        dcart = dfrac @ lattice_np

        src.extend([u]*len(jj))
        dst.extend(jj.tolist())
        shifts.append(SS)
        if cartesian_radius: 
            vecs.append(dcart)
        else:
            vecs.append(dfrac)

    # to torch tensors
    assert len(src) > 0
    assert len(dst) == len(src)
    src_t    = torch.as_tensor(src, dtype=torch.long)
    dst_t    = torch.as_tensor(dst, dtype=torch.long)
    shifts_t = torch.as_tensor(np.vstack(shifts), dtype=torch.long)
    vecs_t   = torch.as_tensor(np.vstack(vecs), dtype=torch.float)

    return src_t, dst_t, shifts_t, vecs_t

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

def compute_edge_vectors_batched(
    g: dgl.DGLGraph,
    node_feats: torch.Tensor,   # (N_total, 3), concatenated fractional coords
    lattices: torch.Tensor,      # (B, 3, 3), lattice per graph in the batch
    graph_type: str,
    cartesian_radius: bool
):
    """
    Recompute edge vectors from node embeddings for a DGL batched graph g = dgl.batch(list_of_graphs).
    If atomistic graph, node embeddings are "coords" with PBC (min-image).
    If line graph node embeddings are "distance vectors".
    """
    device = node_feats.device
    src, dst = g.edges()

    # Map each node to its graph id within the batch
    num_nodes_per_graph = torch.tensor(g.batch_num_nodes(), device=device)  # (B,)
    graph_ids = torch.arange(len(num_nodes_per_graph), device=device)
    node2graph = torch.repeat_interleave(graph_ids, num_nodes_per_graph)    # (N_total,)

    if graph_type == 'atomistic':
        df = node_feats[dst] + g.edata['shifts'].to(device) - node_feats[src]
        if cartesian_radius == False:
            r = df
        else:
            # 2) pick lattice for each edge (use dst node's graph id; src has same id)
            edge_graph_ids = node2graph[dst]                                        # (E,)
            L = lattices[edge_graph_ids]                                            # (E, 3, 3)
            r = torch.einsum('ek,ekm->em', df, L)

    elif graph_type == 'line':
        if cartesian_radius: 
            r = torch.cross(node_feats[dst], node_feats[src], dim=-1)
        else:
            raise NotImplementedError("Fractional coords not implemented for line graph")

    return r

def compute_geometry(
    g: dgl.DGLGraph,
    lg: dgl.DGLGraph,
    coords: torch.Tensor
):
    """
    Recompute edge vectors from node embeddings for a DGL batched graph g = dgl.batch(list_of_graphs).
    If atomistic graph, node embeddings are "coords" with PBC (min-image).
    If line graph node embeddings are "distance vectors".
    """
    device = coords.device
    src_g, dst_g = g.edges()
    src_lg, dst_lg = lg.edges()

    r = coords[dst_g] + g.edata['shifts_cart'].to(device) - coords[src_g]
    w = torch.cross(r[dst_lg], coords[src_lg], dim=-1)

    return r, w

def niggli_params_matrix(params, eps=1e-12):
    """
    NOTE: this produces different matrix than the one derived directly from Pymatgen, by a change of basis.
    To obtain the original lattice, you must apply the integer (unimodular) change-of-basis matrix mapping original->reduced.
    Convert (a,b,c,alpha,beta,gamma) to a 3x3 lattice matrix.
    Inputs can be scalars or broadcastable tensors. Angles are in degrees.
    Returns a tensor of shape (..., 3, 3) with rows [a_vec; b_vec; c_vec].

    PMG convention:
      a = (a, 0, 0)
      b = (b*cos(gamma), b*sin(gamma), 0)
      c = (c*cos(beta),
           c*(cos(alpha)-cos(beta)*cos(gamma))/sin(gamma),
           sqrt(c^2 - cx^2 - cy^2)), cz >= 0
    """
    a, b, c, alpha_deg, beta_deg, gamma_deg = torch.unbind(params, dim=-1)
    
    # to radians
    alpha = torch.deg2rad(alpha_deg)
    beta  = torch.deg2rad(beta_deg)
    gamma = torch.deg2rad(gamma_deg)

    cos_alpha, cos_beta, cos_gamma = torch.cos(alpha), torch.cos(beta), torch.cos(gamma)
    sin_gamma = torch.sin(gamma)

    # a row
    ax = a
    ay = torch.zeros_like(a)
    az = torch.zeros_like(a)

    # b row
    bx = b * cos_gamma
    by = b * sin_gamma
    bz = torch.zeros_like(b)

    # c row
    cx = c * cos_beta
    # Guard against gamma ~ 0 or 180; keep gradients by using smooth denom fix
    denom = torch.where(sin_gamma.abs() < eps, sin_gamma.sign() * eps, sin_gamma)
    cy = c * (cos_alpha - cos_beta * cos_gamma) / denom

    # cz >= 0 with small negative clamp for numerical safety
    cz_sq = c*c - cx*cx - cy*cy
    cz = torch.sqrt(torch.clamp(cz_sq, min=0.0))

    # stack rows -> (..., 3, 3)
    row_a = torch.stack([ax, ay, az], dim=-1)
    row_b = torch.stack([bx, by, bz], dim=-1)
    row_c = torch.stack([cx, cy, cz], dim=-1)
    M = torch.stack([row_a, row_b, row_c], dim=-2)
    return M