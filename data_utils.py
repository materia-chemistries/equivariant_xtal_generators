import torch
import numpy as np
from collections import defaultdict
import copy
import os
import time
import pickle

def create_extended_graph(structure, num_neighbors, coords_type):
    """
    Change the graph of the unit cell to include atoms in adjacent cells, as the standard protocol has atom duplicates, 
        not distinguising between th coordinates of equivalent atoms in different unit cells.

    Input:
        structure: pymatgen structure
        num_neighbors: the number of neighbors around each central atom used to construct the graph

    Output:
        all_extended_coords: matrix containing the coordinates of the extracellular nodes (i.e. node coordinates in adjacent matrices)
        all_extended_neighbor_inds: list containing the new indices
    """

    """
    This block of code gets the neighbor indices and coordinates for every atom in the unit cell. Occasionally, a neighbor index will occur more than once with two different coordinates - this occurs when an equivalent atom in a different adjacent unit cell is a neighbor.

    The dictionary created has the following structure

    d['coords']: contains the cartesian coordinates of the central atom in question.
    d['neighbors']: a dictionary containing neighbor information.
    d['neighbors']['indices']: a list of the indices of the neighors for the central atom in question.
    d['neighbors']['coords']: a list of the cartesian coordinates of the neighors for the central atom in question.
    """
    if coords_type == 'cart_coords':
        d = {i:{'coords': site.coords, 'neighbors': {'indices': None, 'coords': None}} for i, site in enumerate(structure)}
    else:
        d = {i:{'coords': site.frac_coords, 'neighbors': {'indices': None, 'coords': None}} for i, site in enumerate(structure)}
    atom_indices = np.array([i for i, site in enumerate(structure)])

    for local_idx, i in enumerate(atom_indices):
        neighbors = structure.get_neighbors(structure[i], r=8.0)
        sorted_nns = sorted(neighbors, key=lambda n: n.nn_distance)[:num_neighbors]
        # print([(n.coords, len(n), n.nn_distance) for n in sorted_nns])
        d[i]['neighbors']['indices'] = [n.index for n in sorted_nns]
        if coords_type == 'cart_coords':
            d[i]['neighbors']['coords'] = [n.coords for n in sorted_nns]
        else:
            d[i]['neighbors']['coords'] = [n.frac_coords for n in sorted_nns]

    """
    This block of code takes in the dictionary created above to check whether a neighbor's coordinates are the same value as the neighbor inside the unit cell.

    extra_coords_temp is a dictionary with the following structure:

    keys: indices of the neighbor atoms where the cartesian coordinates are not the same as those of the central atom with the same index. We'll call them extra-cellular atoms.
    extra_coords_temp['key']['indices']: a list of indices of the central atoms to which the extra-cellular atoms are bonded.
    extra_coords_temp['key']['coords']: a list of coordinates of the extra-cellular atoms. Duplicates exist - e.g. one extra-cellular atom is connected to multiple central atoms.
    all_extra_coords_dict is a dictionary with the following structure:

    keys: new indices of the extracellular atoms.
    all_extra_coords_dict['key']['coords']: coords of the extra-cellular atoms. There is only one per key, as coordinates which formerly were associated with the same index have now been given a different index.
    all_extra_coords_dict['key']['neighbors']: a dictionary containing empty lists to contain the indices of the central atoms to which the extra-cellular atoms are connected, as well as their coordinates.
    """

    def get_extra_coords_dict(d):
        def nested_defaultdict1():
            return {"coords": list(), "neighbors": list()}
        def nested_defaultdict2():
            return {"coords": None, "neighbors": None}
        def nested_defaultdict3():
            return {"coords": list(), "neighbors": {"coords": list(), "indices": list()}}

        extra_coords_temp = defaultdict(nested_defaultdict1)
        extra_coords = defaultdict(nested_defaultdict2)

        for i in d.keys():
            for n in range(len(d[i]['neighbors']['indices'])):
                # check if the indices are the same as the indices for the original
                neighbor_ind = d[i]['neighbors']['indices'][n]
                neighbor_coords = d[i]['neighbors']['coords'][n]
                original_coords = d[neighbor_ind]['coords']
                if not np.allclose(neighbor_coords, original_coords, atol=0.01):
                    extra_coords_temp[neighbor_ind]['coords'].append(neighbor_coords)
                    extra_coords_temp[neighbor_ind]['neighbors'].append(i)

        all_extra_coords = []
        for i in extra_coords_temp.keys():
            arr_list = extra_coords_temp[i]['coords']
            all_extra_coords += arr_list
            
        unique = np.unique(np.stack(all_extra_coords), axis=0)
        unique_list = [np.array(row) for row in unique]
        all_extra_coords_dict = defaultdict(nested_defaultdict3)
        for i in range(len(unique_list)):
            all_extra_coords_dict[len(d)+i]['coords'] = unique_list[i]
            
        return extra_coords_temp, all_extra_coords_dict

    extra_coords_temp, all_extra_coords_dict = get_extra_coords_dict(d)

    #add in the indices of the central atoms to which the extra-cellular atom is connected. 
    #Fills in all_extra_coords_dict[key]['neighbors'] list.
    for k in extra_coords_temp.keys():
        for j in range(len(extra_coords_temp[k]['neighbors'])):
            og_ind = extra_coords_temp[k]['neighbors'][j]
            extra_coord = extra_coords_temp[k]['coords'][j]
            
            for l in all_extra_coords_dict.keys():
                extra_coord_ = all_extra_coords_dict[l]['coords']
                if (extra_coord == extra_coord_).all():
                    all_extra_coords_dict[l]['neighbors']['indices'].append(og_ind)

    # replace the duplicated indices in the original dictionary
    # structure the extra coords dictionary to mimic the shapes of the tensors in the original dictionary
    # extracellular atoms with less than num_neighbors neighbors have -1 added to their neighbors list (will be replaced later)
    def find_array_index(arr, arr_list):
        for i, candidate in enumerate(arr_list):
            if np.array_equal(arr, candidate):
                return i
        raise ValueError("Array not found in list.")

    copy_d = copy.deepcopy(d)
    for ec_ind in all_extra_coords_dict.keys():
        for central_atom in all_extra_coords_dict[ec_ind]['neighbors']['indices']:
            ec_coords = all_extra_coords_dict[ec_ind]['coords']
            ec_coords_list = d[central_atom]['neighbors']['coords']
            ind = find_array_index(ec_coords, ec_coords_list)
            copy_d[central_atom]['neighbors']['indices'][ind] = ec_ind
            
            all_extra_coords_dict[ec_ind]['neighbors']['coords'].append(d[central_atom]['coords'])

        for i in range(num_neighbors - len(all_extra_coords_dict[ec_ind]['neighbors']['indices'])):
            all_extra_coords_dict[ec_ind]['neighbors']['coords'].append(np.array([0.,0.,0.]))
            all_extra_coords_dict[ec_ind]['neighbors']['indices'].append(-1)

    # concantenate the two dictionaries
    # return the new extended coordinates array and neighbor inds
    all_extra_coords_dict = dict(all_extra_coords_dict)
    final_dict = copy_d | all_extra_coords_dict

    all_extended_coords = []
    all_extended_neighbor_inds = []
    for central_atom in final_dict.keys():
        all_extended_coords.append(final_dict[central_atom]['coords'])
        all_extended_neighbor_inds.extend(final_dict[central_atom]['neighbors']['indices'])
    all_extended_coords = np.vstack(all_extended_coords)
    
    return all_extended_coords, all_extended_neighbor_inds

def create_extended_adj(all_extended_neighbor_inds, num_neighbors):
    all_extended_neighbor_inds_arr = np.array(all_extended_neighbor_inds).reshape(-1,num_neighbors)
    N, M = all_extended_neighbor_inds_arr.shape
    src = np.arange(N).reshape(-1, 1).repeat(M, axis=1).flatten()
    dst = all_extended_neighbor_inds_arr.flatten()
    indices = np.stack([src, dst], axis=1)
    mask = ~(indices == (N - 1)).any(axis=1)  # True for rows to keep
    edges = indices[mask]
    adj = np.zeros((N, N), dtype=np.float32)
    adj[edges[:, 0], edges[:, 1]] = 1
    return adj

def bin_coords(coords: np.ndarray, bin_width=0.01) -> np.ndarray:
    """
    Bins a Nx3 NumPy array of values in [0,1] into one-hot encodings with right-inclusive bins of width `bin_width`.
    Returns a NumPy array of shape Nx(3 * num_bins).
    """
    N, D = coords.shape
    assert D == 3, "Input must have shape Nx3"

    # Define bin edges for right-inclusive behavior
    bin_edges = np.arange(0, 1 + bin_width, bin_width)  # length = num_bins + 1
    num_bins = len(bin_edges) - 1

    binned_features = []
    for i in range(D):
        col = coords[:, i]
        bin_idx = np.digitize(col, bin_edges, right=True) - 1
        bin_idx = np.clip(bin_idx, 0, num_bins - 1)  # ensure within valid range

        # One-hot encode
        one_hot = np.zeros((N, num_bins))
        one_hot[np.arange(N), bin_idx] = 1.0
        binned_features.append(one_hot)

    return np.concatenate(binned_features, axis=1)  # shape: (N, 3 * num_bins)

def get_unscaled_lattice_params(lattice_params_pred, lattice_params, scaler):
    unscaled_lattice_params_pred = scaler.inverse_transform(lattice_params_pred)
    unscaled_lattice_params = scaler.inverse_transform(lattice_params)
    lattice_lengths, lattice_angles = unscaled_lattice_params[..., :3], unscaled_lattice_params[..., 3:]
    lattice_lengths_pred, lattice_angles_pred = unscaled_lattice_params_pred[..., :3], unscaled_lattice_params_pred[..., 3:]
    return lattice_lengths_pred, lattice_angles_pred, lattice_lengths, lattice_angles

def get_distance_ratios(g, coords_embedding):
    coords = g.ndata['frac_coords'].detach().cpu()
    coords_embedding = coords_embedding.detach().cpu()
    real_atoms_mask = g.ndata['node_class'].detach().cpu().bool().squeeze()
    real_coords, real_embedding = coords[real_atoms_mask], coords_embedding[real_atoms_mask]
    num_real_atoms = torch.sum(real_atoms_mask).item()

    if num_real_atoms > 13: # 13 or less means that at most 12 total other atoms in the unit cell (max neighbors is 12)
        neighbors_inds = [torch.unique(g.successors(i)) for i in range(num_real_atoms)]
        filtered_neighbors_inds = [nbrs[nbrs != i] for i, nbrs in neighbors_inds]
        min_len = min(t.size(0) for t in filtered_neighbors_inds)
        new_neighbors_inds = torch.stack([t[:min_len] for t in filtered_neighbors_inds])
        real_coords_dists = real_coords.unsqueeze(1) - real_coords[new_neighbors_inds]
        real_embedding_dists = real_embedding.unsqueeze(1) - real_embedding[new_neighbors_inds]
    else: 
        real_coords_dists_ = real_coords[:, None, :] - real_coords[None, :, :]
        real_embedding_dists_ = real_embedding[:, None, :] - real_embedding[None, :, :]
        mask = ~torch.eye(real_coords_dists_.size(0), dtype=bool).unsqueeze(-1).expand(-1, -1, real_coords_dists_.size(-1))
        real_coords_dists = real_coords_dists_[mask].view(num_real_atoms, num_real_atoms-1,3)
        real_embedding_dists = real_embedding_dists_[mask].view(num_real_atoms, num_real_atoms-1,3)

    real_coords_dists_ratios = real_coords_dists[:, :, None, :] / real_coords_dists[:, None, :, :]
    real_embedding_dists_ratios = real_embedding_dists[:, :, None, :] / real_embedding_dists[:, None, :, :]
    diff = ((real_embedding_dists_ratios - real_coords_dists_ratios)/real_coords_dists_ratios).view(-1,3)
    
    diff_np = diff.numpy()
    fig, ax = plt.subplots(1, diff_np.shape[-1], figsize=(12, 4))
    axes = ['x', 'y', 'z']
    for i in range(diff_np.shape[-1]):
        col = diff_np[:, i]
        ax[i].hist(col)
        ax[i].set_title("{} axis".format(axes[i]))
        ax[i].set_xlabel("% difference")
        ax[i].set_ylabel("Count")
    fig.suptitle("% difference in distance ratios between fractional coords and embeddings")
    
    return real_coords_dists_ratios, real_embedding_dists_ratios, diff

class StandardScalerTorch:
    def __init__(self, eps=1e-12):
        self.mean = None
        self.std  = None
        self.eps = eps

    def fit(self, X):                 # X: (N,6) tensor on CPU or GPU
        m = X.mean(dim=0)
        s = X.std(dim=0, unbiased=False).clamp_min(self.eps)
        self.mean, self.std = m.detach(), s.detach()

    def to(self, device):
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)
        return self

    def transform(self, X):           # (N,6)
        return (X - self.mean) / self.std

    def inverse_transform(self, Z):   # (N,6)
        return Z * self.std + self.mean

    def state_dict(self):
        return {"mean": self.mean, "std": self.std}

    def load_state_dict(self, sd):
        self.mean, self.std = sd["mean"], sd["std"]