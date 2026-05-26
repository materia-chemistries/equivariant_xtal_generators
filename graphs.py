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
import json

from jarvis.core.atoms import Atoms, Lattice as jarvis_Lattice
from pymatgen.core import Structure, Lattice as pmg_Lattice
from collections import defaultdict
from typing import List, Tuple, Sequence, Optional
from dgl.data import DGLDataset
from ase.neighborlist import primitive_neighbor_list

import torch
import torch.nn.functional as F
import dgl

from graph_utils import wrap_cartesian_coordinates, cart_to_frac, frac_to_cart, compute_bond_cosines_and_cross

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

            # kep all edges out to the neighbor shell of the k-th neighbor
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

def get_graphs_from_preds(elements, frac_coords, lattice_lengths, lattice_angles, device, structure_type = 'pymatgen'):
    '''
    Inputs
        elements: atomic numbers

    '''
    assert structure_type in ['jarvis', 'pymatgen']

    a, b, c = lattice_lengths_pred
    alpha, beta, gamma = lattice_angles_pred

    if structure_type == 'jarvis':
        lattice_mat = jarvis_Lattice.from_parameters(a, b, c, alpha, beta, gamma)
        structure = Atoms(
            lattice_mat=lattice_mat,
            elements=elements,
            coords=frac_coords,
            cartesian=False
        )
        assert structure.pbc  # should be True
        structure = structure.wrap()  # wrap coords into the unit cell if needed

    else:
        lattice_mat = pmg_Lattice.from_parameters(a, b, c, alpha, beta, gamma)
        structure = Structure(
            lattice=lattice_mat,
            species=elements.detach().cpu().numpy().tolist(),
            coords=frac_coords,
            coords_are_cartesian=False
        )
        structure.to_unit_cell(inplace=True)

    g, lg = atom_dgl_multigraph(structure=structure,neighbor_strategy="k-nearest",cutoff=8.0,max_neighbors=12,atom_features="cgcnn",
                                compute_line_graph = True,use_canonize = True,structure_type=structure_type)
    g = g.to(device)
    lg = lg.to(device)
    lattice_mat = lattice_mat.to(device)

    return g, lg, lattice_mat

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
    coords: torch.Tensor,
    lattice: torch.Tensor
):
    """
    Recompute edge vectors from node embeddings for a DGL batched graph g = dgl.batch(list_of_graphs).
    If atomistic graph, node embeddings are "coords" with PBC (min-image).
    If line graph node embeddings are "distance vectors".
    """
    device = coords.device
    src_g, dst_g = g.edges()
    src_lg, dst_lg = lg.edges()

    # print('shifts shape: {}'.format(g.edata['shifts'].shape))
    # print('lattice shape: {}'.format(lattice.shape))
    cart_shifts = []
    for gi, L in zip(dgl.unbatch(g), lattice):
        S = gi.edata['shifts'].to(device=L.device, dtype=L.dtype)   # (Ei, 3)
        cart_shifts.append(S @ L)                         # (Ei, 3)
    cart_shifts = torch.cat(cart_shifts, dim=0)
    r = coords[dst_g] + cart_shifts.to(device) - coords[src_g]
    w = torch.cross(-r[src_lg], r[dst_lg], dim=-1)

    return r, w

def build_radius_edges_pbc(coords, lattices, atom_mask, cutoff):
    """
    coords:   (B, N, 3) Cartesian
    lattices: (B, 3, 3)
    cutoff:   float
    atom_mask: (B, N) bool or None

    Returns:
        edge_index: (2, E) long tensor of global node indices
        rel_vecs:   (E, 3) relative vectors r_j - r_i (with PBC, for message passing)
    """
    device = coords.device
    B, N, _ = coords.shape
    cutoff2 = cutoff ** 2

    # get inverse lattices
    inv_lattices = torch.linalg.inv(lattices)

    # Cartesian -> fractional: (B, N, 3)
    frac = torch.matmul(coords, inv_lattices)  # row-vector convention

    # pairwise fractional displacement: (B, N, N, 3)
    fi = frac.unsqueeze(2)   # (B, N, 1, 3)
    fj = frac.unsqueeze(1)   # (B, 1, N, 3)
    df = fj - fi

    # minimum image
    df_wrapped = df - torch.round(df)  # (B, N, N, 3)

    # back to Cartesian: (B, N, N, 3)
    df_flat = df_wrapped.view(B, N * N, 3)
    dr_flat = torch.bmm(df_flat, lattices)  # (B, N*N, 3)
    dr = dr_flat.view(B, N, N, 3)

    d2 = torch.sum(dr**2, dim=-1)  # (B, N, N)

    # masks: valid atoms + exclude self
    valid_i = atom_mask.unsqueeze(2)  # (B, N, 1)
    valid_j = atom_mask.unsqueeze(1)  # (B, 1, N)
    valid_pairs = valid_i & valid_j

    not_self = ~torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0)
    mask = valid_pairs & not_self & (d2 <= cutoff2)

    # indices for edges
    b_idx, i_idx, j_idx = torch.nonzero(mask, as_tuple=True)  # (E,)

    # global node indexing (PyG style)
    global_i = b_idx * N + i_idx
    global_j = b_idx * N + j_idx
    edge_index = torch.stack([global_i, global_j], dim=0)  # (2, E)

    # relative vectors per edge (for equivariant GNN)
    rel_vecs = dr[b_idx, i_idx, j_idx, :]  # (E, 3)

    return edge_index, rel_vecs


#######
# FOR GAN
#######
def canonicalize_edges(src, dst, shifts):
    """
    Makes each edge representation consistent by enforcing src <= dst and flipping the image shift when swapped. 
    Prevents having both (i → j, S) and (j → i, -S) treated as different canonical edges.
    Prevents subtle redundancy or instability downstream.

    Inputs:
      src, dst:   (E,) LongTensor
      shifts:     (E,3) LongTensor = dst_image for edge src->dst, with src_image=(0,0,0)

    Outputs:
      src2, dst2: (E,) LongTensor with src2 <= dst2
      shifts2:    (E,3) LongTensor = canonical dst_image (src_image is implicitly (0,0,0))
    """
    swap = dst < src

    src2 = torch.where(swap, dst, src)
    dst2 = torch.where(swap, src, dst)

    # if we swap endpoints, the dst_image should become -old_dst_image
    shifts2 = torch.where(swap.unsqueeze(-1), -shifts, shifts)

    # assert src_image == (0, 0, 0)

    return src2, dst2, shifts2

def dedup_rows_first(key):
    # key: (M, D) integer tensor
    # Make it contiguous for stable behavior
    key = key.contiguous()
    uniq, inv = torch.unique(key, dim=0, return_inverse=True)
    # For each unique row, find the first index where it occurs:
    first = torch.full((uniq.size(0),), key.size(0), device=key.device, dtype=torch.long)
    idx = torch.arange(key.size(0), device=key.device)
    first.scatter_reduce_(0, inv, idx, reduce="amin")  # torch>=1.12ish, works in 2.x
    keep = first.sort().values
    return keep

def ase_to_alignn_undirected(src, dst, shifts, r_cart):
    """
    Inputs:
      src, dst:   (E,) long
      shifts:     (E,3) long   image shift from src -> dst
      r_cart:     (E,3) float  displacement vector from src -> dst

    Returns:
      u, v:       (E2,) long
      shifts2:    (E2,3) long
      r_cart2:    (E2,3) float
    """
    # 1) add reverse direction
    u = torch.cat([src, dst], dim=0)
    v = torch.cat([dst, src], dim=0)
    sh = torch.cat([shifts, -shifts], dim=0)
    r  = torch.cat([r_cart, -r_cart], dim=0)

    # 2) dedup exact duplicates (same u,v,shift)
    key = torch.cat([u[:, None], v[:, None], sh], dim=1)          # (E2,5)
    keep = dedup_rows_first(key)

    return u[keep], v[keep], sh[keep], r[keep]

def knn12_from_ase(coords, lattice, k=12, cutoff=8.0, tie_tol=1e-8):
    """
    coords: (N,3) cartesian coords 
    lattice: (3,3) lattice matrix

    returns:
        src    : (E,) LongTensor
        dst    : (E,) LongTensor
        shifts : (E,3) LongTensor (integer image shifts)
        vecs   : (E,3) FloatTensor (displacement vectors - cartesian or fractional)
    """
    # NumPy for ASE
    coords_np = coords.detach().cpu().numpy()
    lattice_np = lattice.detach().cpu().numpy()

    # get neighbors using pbc
    i, j, S, d = primitive_neighbor_list(
        "ijSd",
        pbc=[1, 1, 1],
        cell=lattice_np,
        positions=coords_np,
        cutoff=cutoff,
        use_scaled_positions=False,
    )

    N = coords_np.shape[0]
    # Group edges by source atom i
    order = np.lexsort((d, i))  # sort by i, then distance
    i, j, S, d = i[order], j[order], S[order], d[order]

    # Take first k neighbors per atom i
    counts = np.bincount(i, minlength=N)
    if (counts < k).any():
        new_c = cutoff + 2.0
        print(f"Radius too small, expanding to: {new_c}")
        return knn12_from_ase(coords, lattice, k=k, cutoff=new_c, tie_tol=tie_tol)

    # mask: keep first k occurrences for each i
    idx = np.arange(len(i)) - np.repeat(np.cumsum(counts) - counts, counts)

    # distance of the k-th neighbor for each i (after sorting)
    kth_mask = idx == (k - 1)
    d_k = np.empty(N, dtype=d.dtype)
    d_k[i[kth_mask]] = d[kth_mask]

    # keep all neighbors with d <= d_k (tie-inclusive)
    keep = d <= (d_k[i] + tie_tol)
    i, j, S, d = i[keep], j[keep], S[keep], d[keep]

    r_cart = coords_np[j] + (S @ lattice_np) - coords_np[i]  # (E,3) minimum-image displacement

    return (torch.as_tensor(i, dtype=torch.long),
            torch.as_tensor(j, dtype=torch.long),
            torch.as_tensor(S, dtype=torch.long),
            torch.as_tensor(r_cart, dtype=coords.dtype),
            torch.as_tensor(d, dtype=coords.dtype))

def build_dgl_graphs(x_embedding, cart_coords, lattice, device, frac_coords = None, return_lg = True):
    '''
    Builds dgl graphs using updated coordinates and atom feature embeddings.
    '''
    # if frac_coords is None:
    #     frac_coords, cart_coords = wrap_cartesian_coordinates(cart_coords, lattice)

    # src, dst, shifts, r_cart, d = knn12_from_ase(cart_coords, lattice)
    # src, dst, shifts = canonicalize_edges(src, dst, shifts)
    # u, v, shifts_u, r_cart_u = ase_to_alignn_undirected(src, dst, shifts, r_cart)

    # g = dgl.graph((u.to(device), v.to(device)), num_nodes = cart_coords.shape[0], device=device)

    # g.ndata["atom_features"] = x_embedding.to(device)
    # g.ndata["cart_coords"] = cart_coords.to(device)
    # g.ndata["frac_coords"] = frac_coords.to(device)
    # g.edata["shifts"] = shifts_u.to(device)
    # g.edata["r_cart"] = r_cart_u.to(device)
    # g.edata["bondlength"] = torch.linalg.norm(g.edata["r_cart"], dim=-1)

    # if return_lg == False:
    #     return g

    # lg = g.line_graph(shared=True).to(device)
    # lg.apply_edges(compute_bond_cosines_and_cross)

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    t0=time.time()
    if frac_coords is None:
        frac_coords, cart_coords = wrap_cartesian_coordinates(cart_coords, lattice)

    t1=time.time()
    src, dst, shifts, r_cart, d = knn12_from_ase(cart_coords, lattice)
    t2=time.time()

    src, dst, shifts = canonicalize_edges(src, dst, shifts)
    u, v, shifts_u, r_cart_u = ase_to_alignn_undirected(src, dst, shifts, r_cart)
    t3=time.time()

    sync(); t4=time.time()
    g = dgl.graph((u.to(device), v.to(device)), num_nodes=cart_coords.shape[0], device=device)
    sync(); t5=time.time()

    g.ndata["atom_features"] = x_embedding.to(device); sync()
    g.ndata["cart_coords"] = cart_coords.to(device); sync()
    g.ndata["frac_coords"] = frac_coords.to(device); sync()
    g.edata["shifts"] = shifts_u.to(device); sync()
    g.edata["r_cart"] = r_cart_u.to(device); sync()
    g.edata["bondlength"] = torch.linalg.norm(g.edata["r_cart"], dim=-1); sync()
    t6=time.time()

    if not return_lg:
        print("wrap", t1-t0, "knn", t2-t1, "canon/undir", t3-t2, "graph", t5-t4, "data", t6-t5)
        return g

    sync(); t7=time.time()
    lg = g.line_graph(shared=True).to(device)
    sync(); t8=time.time()
    lg.apply_edges(compute_bond_cosines_and_cross)
    sync(); t9=time.time()

    print("wrap", t1-t0, "knn", t2-t1, "canon/undir", t3-t2, "graph", t5-t4, "edata", t6-t5,
          "line_graph", t8-t7, "apply_edges", t9-t8)

    return g, lg

def get_graphs_from_preds_gan(config, num_atoms, composition_logits, frac_coords, lattice, tau, device):
    '''
    Converts initial predictions into dgl graphs.

    Inputs
        num_atoms (int): predicted number of atoms in the unit cell.
        composition_logits (num_atom_types,): predicted composition, entries sum to 1.
        frac_coords (max_num_atoms,3): randomly initialized fractional coordinates.
        lattice (3,3): lattice matrix.
    Outputs
        g: dgl atomistic graph
        lg: dgl line graph
    Logic
        Truncate frac_coords using num_atoms and convert to cartesian
        For each atom in the unit cell, obtain a slightly noisy composition
        
    '''
    frac_coords = frac_coords[:num_atoms]
    cart_coords = frac_to_cart(frac_coords, lattice)

    logits_exp = composition_logits[None, :].expand(num_atoms, len(composition_logits)) # (N, num_atom_types)
    weights = F.gumbel_softmax(logits_exp, tau=tau, hard=False, dim=-1) # (N, num_atom_types)
    all_embeddings = torch.matmul(weights, config.atom_init.to(weights.device)) # (N, num_atom_types) x (num_atom_types, embedding_length) -> (N, embedding_length)

    g, lg = build_dgl_graphs(all_embeddings, cart_coords, lattice, device, frac_coords = frac_coords)

    return g, lg