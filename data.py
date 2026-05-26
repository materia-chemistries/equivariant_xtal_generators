import dgl
import torch
from dgl.data import DGLDataset
from typing import List, Tuple, Sequence, Optional
from pymatgen.core import Structure, Composition as PymatgenComposition
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from jarvis.core.atoms import Atoms
from jarvis.core.specie import chem_data, get_node_attributes
from torch.utils.data import Dataset
import numpy as np
from collections import defaultdict
import csv
import copy
import os
import time
import pickle
import psutil
from data_utils import StandardScalerTorch #create_extended_graph, create_extended_adj, bin_coords
from graphs import atom_dgl_multigraph

# def cifs_to_extended_graphs(cif_dir, 
#     coords_type = 'cart_coords', 
#     normalize_coords = False, 
#     binned_coords = False, 
#     num_neighbors = 12, 
#     num_nodes_limit = 1401, 
#     train_cif_ids_list = None, 
#     val_cif_ids_list = None, 
#     load_storage_list=False, 
#     global_std_type = 3,
#     save_dir=None):
#     '''
#     Converts CIFs to appropriate tensor format.
    
#     Inputs: 
#         cif_dir: directory containing CIFs.
#         coords_type: frac_coords or cart_coords.
#         binned_coords: bins continuous coordinate values into discrete bins.
#         num_nodes_limit: will exclude CIF files whose unit cells number of nodes exceeds the given value.
    
#     Returns:
#         atom_coords_lst: list of tensors of shape max_nodesx3, where columns are x,y,z coords.
#         node_feats: list of tensors of shape max_nodesx1 containing 1/0 to denote real/ghost nodes.
#         node_pairs: list of tuples of source/destination node indices for edges. If meshgrid_nodes=True, contains all possible node pairs.
#         edge_feats_lst: If meshgrid_nodes=True, list of tensors containing 1/0 to denote whether edge exists between nodes. Else, None.
#         adj_matxs: list of adjacency matrices.
#     '''
#     data_dict = {'train': defaultdict(list), 'val': defaultdict(list)}
#     graphs = []

#     atom_coords_lst = []
#     atom_coords_extended_lst = []
#     node_feats = []
#     node_pairs = []
#     neighbors_inds = []
#     adj_matxs_extended = []
#     edge_feats_lst = []
#     compositions = []
#     cif_ids = []

#     # used if normalize_coords = True
#     atom_coords_extended_lst_2 = [] # used for normalization
#     normalized_extended_coords_lst = []
#     atom_coords_extended_mean_lst = []
#     global_std_lst = []

#     assert coords_type == 'frac_coords' or coords_type == 'cart_coords'

#     storage_list = []
#     max_nodes = 0
#     if load_storage_list==False:
#         for file in os.listdir(cif_dir):
#             t = time.time()
#             cif_id, file_type = file.split('.')
#             if cif_id == '10428':
#                 continue
#             if file_type == 'cif':
#                 full_dir = os.path.join(cif_dir, file)
#                 structure = Structure.from_file(full_dir)
#                 composition = str(structure.composition)
#                 lattice_mat = structure.lattice.matrix

#                 # Select appropriate atoms
#                 atom_indices = np.array([i for i, site in enumerate(structure)])
#                 frac_coords = structure.frac_coords
#                 cart_coords = structure.cart_coords
#                 # if you want to turn regression into classification
#                 if binned_coords:
#                     frac_coords = bin_coords(frac_coords)
#                 if coords_type == 'cart_coords':
#                     atom_coords = cart_coords
#                 else:
#                     atom_coords = frac_coords

#                 # exclude unit cells with more than threshold number of atoms
#                 num_nodes, width = atom_coords.shape
#                 if num_nodes > num_nodes_limit:
#                     print('too large')
#                     continue

#                 # Build k-NN edges (k=4) based on Euclidean distance
#                 src = []
#                 dst = []
#                 dist_matx = torch.zeros((len(atom_indices), len(atom_indices)))
#                 #edge_pairs = []
#                 for local_idx, i in enumerate(atom_indices):
#                     # get the neighbors for each atom within 8 angstroms
#                     # get_neighbors applies minimum image convention to account for periodic boundary conditions
#                     neighbors = structure.get_neighbors(structure[i], r=8.0)
#                     relevant_neighbors = neighbors
#                     if len(relevant_neighbors) < num_neighbors:
#                         print("Warning: site {i} has <{} neighbors, increase radius".format(num_neighbors))

#                     # rank order neighbors by distance, keep the top 4
#                     sorted_nns = sorted(relevant_neighbors, key=lambda n: n.nn_distance)[:num_neighbors]

#                     for nn in sorted_nns:
#                         j = nn.index
#                         if j in atom_indices:
#                             j_local = atom_indices.tolist().index(j)
#                             src.append(local_idx)
#                             dst.append(j_local)

#                 all_extended_coords, all_extended_neighbor_inds = create_extended_graph(structure, num_neighbors, coords_type)
#                 extended_adj = create_extended_adj(all_extended_neighbor_inds, num_neighbors)
#                 num_nodes_extended = all_extended_coords.shape[0]
#                 all_extended_coords_mean = np.mean(all_extended_coords, axis = 0)

#                 if normalize_coords:
#                     # storage_list.append((src, dst, all_extended_neighbor_inds, atom_coords, all_extended_coords, all_extended_coords_mean, num_nodes, num_nodes_extended, width, dist_matx, composition, cif_id))
#                     storage_list.append((src, dst, all_extended_neighbor_inds, extended_adj, atom_coords, all_extended_coords, all_extended_coords_mean, num_nodes, num_nodes_extended, width, dist_matx, composition, lattice_mat, cif_id))
#                 else:
#                     # storage_list.append((src, dst, all_extended_neighbor_inds, atom_coords, all_extended_coords, num_nodes, num_nodes_extended, width, dist_matx, composition, cif_id))
#                     storage_list.append((src, dst, all_extended_neighbor_inds, extended_adj, atom_coords, all_extended_coords, num_nodes, num_nodes_extended, width, dist_matx, composition, lattice_mat, cif_id))
#                 atom_coords_extended_lst_2.append(all_extended_coords)
#                 if num_nodes_extended > max_nodes:
#                     max_nodes = num_nodes_extended

#         global_std = np.std(np.vstack(atom_coords_extended_lst_2), axis = 0)
#         assert global_std.shape[-1] == 3

#         if save_dir is not None:
#             if os.path.exists(save_dir) == False:
#                 os.makedirs(save_dir)
#             with open(os.path.join(save_dir, 'storage_list.pkl'), 'wb') as f:
#                 pickle.dump(storage_list, f)

#     else:
#         with open(os.path.join(save_dir, 'storage_list.pkl'), 'rb') as f:
#             storage_list = pickle.load(f)
#         for info in storage_list:
#             if normalize_coords:
#                 # src, dst, all_extended_neighbor_inds, atom_coords, all_extended_coords, all_extended_coords_mean, num_nodes, num_nodes_extended, width, dist_matx, composition, cif_id = info
#                 src, dst, all_extended_neighbor_inds, extended_adj, atom_coords, all_extended_coords, all_extended_coords_mean, num_nodes, num_nodes_extended, width, dist_matx, composition, lattice_mat, cif_id = info
#             else:
#                 src, dst, all_extended_neighbor_inds, extended_adj, atom_coords, all_extended_coords, num_nodes, num_nodes_extended, width, dist_matx, composition, lattice_mat, cif_id = info
#             if num_nodes_extended > max_nodes:
#                 max_nodes = num_nodes_extended
#         if normalize_coords:
#             global_std_3 = np.load(os.path.join(save_dir, 'global_std_3.npy'))
#             global_std_1 = np.load(os.path.join(save_dir, 'global_std_1.npy'))

#     print('Num datapoints: {}'.format(len(storage_list)))
#     if global_std_type == 3:
#         global_std = global_std_3
#     else:
#         global_std = global_std_1

#     for idx, info in enumerate(storage_list):
#         if normalize_coords:
#             # src, dst, all_extended_neighbor_inds, atom_coords, all_extended_coords, all_extended_coords_mean, num_nodes, num_nodes_extended, width, dist_matx, composition, cif_id = info
#             src, dst, all_extended_neighbor_inds, extended_adj, atom_coords, all_extended_coords, all_extended_coords_mean, num_nodes, num_nodes_extended, width, dist_matx, composition, lattice_mat, cif_id = info
#         else:
#             # src, dst, all_extended_neighbor_inds, atom_coords, all_extended_coords, num_nodes, num_nodes_extended, width, dist_matx, composition, cif_id = info
#             src, dst, all_extended_neighbor_inds, extended_adj, atom_coords, all_extended_coords, num_nodes, num_nodes_extended, width, dist_matx, composition, lattice_mat, cif_id = info

#         if cif_id == '10428':
#             continue
#         if (idx > 22000) and (idx%1000==0): 
#             print(idx, cif_id)

#         if cif_id in train_cif_ids_list:
#             dataset_type = 'train'
#         elif cif_id in val_cif_ids_list:
#             dataset_type = 'val'

#         ### ORIGINAL CODE - uncomment to return to original
#         atom_coords_shape_before = atom_coords.shape
#         atom_coords = np.vstack([atom_coords, np.zeros((max_nodes+1-num_nodes, width))]) # pad with zeros for ghost nodes
#         atom_coords = torch.tensor(atom_coords, dtype=torch.float)
#         atom_coords_shape_after = atom_coords.shape

#         ### NEW CODE - comment to return to original
#         if normalize_coords:
#             normalized_extended_coords = (all_extended_coords-all_extended_coords_mean)/global_std
#             normalized_extended_coords = np.vstack([normalized_extended_coords, np.zeros((max_nodes+1-num_nodes_extended, width))])
#             data_dict[dataset_type]['normalized_extended_coords_lst'].append(torch.tensor(normalized_extended_coords).float())
#             data_dict[dataset_type]['atom_coords_extended_mean_lst'].append(torch.tensor(all_extended_coords_mean).float())
#             data_dict[dataset_type]['global_std_lst'].append(torch.tensor(global_std).float())
#         if coords_type == 'frac_coords':
#             data_dict[dataset_type]['lattice_mats'].append(torch.tensor(lattice_mat).float())

#         all_extended_coords_shape_before = all_extended_coords.shape
#         all_extended_coords = np.vstack([all_extended_coords, np.zeros((max_nodes+1-num_nodes_extended, width))]) #+1 is to account for the -1 indices in the neighbor matrix
#         all_extended_coords = torch.tensor(all_extended_coords, dtype=torch.float)
#         all_extended_coords_shape_after = all_extended_coords.shape

#         real_node_feats = np.ones((num_nodes, 1)) # add column of 1s to specify that there are atoms
#         non_node_feats = np.zeros((max_nodes+1-num_nodes, 1)) # extracellular and ghost nodes are 0s
#         node_feats_array = torch.tensor(np.vstack([real_node_feats, non_node_feats]))

#         neighbors_matx = np.array(all_extended_neighbor_inds).reshape((-1, num_neighbors))
#         neighbors_matx_shape_before = neighbors_matx.shape
#         neighbors_matx[neighbors_matx == -1] = max_nodes
#         neighbors_matx = np.vstack([neighbors_matx, (np.zeros((max_nodes+1-num_nodes_extended, num_neighbors))+(max_nodes)).astype(int)])
#         neighbors_matx = torch.tensor(neighbors_matx)
#         neighbors_matx_shape_after = neighbors_matx.shape

#         # data_dict[dataset_type]['atom_coords_lst'].append(atom_coords.float())
#         data_dict[dataset_type]['atom_coords_extended_lst'].append(all_extended_coords.float())
#         data_dict[dataset_type]['node_feats'].append(node_feats_array.float()) 
#         # data_dict[dataset_type]['node_pairs'].append((src, dst))
#         data_dict[dataset_type]['neighbors_inds'].append(neighbors_matx)
#         # data_dict[dataset_type]['adj_matxs_extended'].append(extended_adj)
#         # data_dict[dataset_type]['edge_feats_lst'].append(None)
#         data_dict[dataset_type]['compositions'].append(composition)
#         data_dict[dataset_type]['cif_ids'].append(cif_id)

#     return data_dict

def cifs_to_graphs_w_shifts(cif_dir, 
    structure_type = 'pymatgen',
    num_neighbors = 12, 
    radius = 8.0,
    num_nodes_limit = 1401,
    scale_lattice = True, 
    train_cif_ids_list = None, 
    val_cif_ids_list = None, 
    load_storage_list=False, 
    save_dir=None):
    '''
    Converts CIFs to appropriate tensor format.
    
    Inputs: 
        cif_dir: directory containing CIFs.
        coords_type: frac_coords or cart_coords.
        binned_coords: bins continuous coordinate values into discrete bins.
        num_nodes_limit: will exclude CIF files whose unit cells number of nodes exceeds the given value.
    
    Returns:
        atom_coords_lst: list of tensors of shape max_nodesx3, where columns are x,y,z coords.
        node_feats: list of tensors of shape max_nodesx1 containing 1/0 to denote real/ghost nodes.
        node_pairs: list of tuples of source/destination node indices for edges. If meshgrid_nodes=True, contains all possible node pairs.
        edge_feats_lst: If meshgrid_nodes=True, list of tensors containing 1/0 to denote whether edge exists between nodes. Else, None.
        adj_matxs: list of adjacency matrices.
    '''
    assert structure_type in ['jarvis', 'pymatgen']
    data_dict = {'train': defaultdict(list), 'val': defaultdict(list)}
    with open(os.path.join(cif_dir, "id_prop.csv"), "r") as f:
        reader = csv.reader(f)
        dat = [row for row in reader]

    storage_list = []
    max_nodes = 0
    max_atomic_number_all = 0
    t0 = time.time()
    if load_storage_list==False:
        for i, row in enumerate(dat):
            if i%5000==0:
                t1 = time.time()
                print(i, t1-t0)
            cif_id, formation_energy, bandgap = row

            full_dir = os.path.join(cif_dir, cif_id+'.cif')

            if structure_type == 'jarvis':
                structure = Atoms.from_cif(full_dir, use_cif2cell=False)
                jarvis_comp = structure.composition.formula
                pymatgen_comp = PymatgenComposition(jarvis_comp)
                composition = str(pymatgen_comp.reduced_composition)
                lattice_mat = structure.lattice_mat   
            elif structure_type == 'pymatgen':
                s = Structure.from_file(full_dir)
                s_prim = SpacegroupAnalyzer(s, symprec=1e-3, angle_tolerance=5).find_primitive()
                structure = s_prim.get_reduced_structure(reduction_algo="niggli")
                composition = str(structure.composition.reduced_composition)
                lattice_mat = structure.lattice.matrix
                lattice_params = structure.lattice.parameters # contains (a, b, c, alpha, beta, gamma), where alpha, beta, gamma are in degrees

            num_nodes = structure.frac_coords.shape[0]
            targets = torch.tensor([float(formation_energy), float(bandgap)]).float()

            # exclude unit cells with more than threshold number of atoms
            if num_nodes > num_nodes_limit:
                print('too large')
                continue

            #get graph
            g, lg = atom_dgl_multigraph(structure=structure,neighbor_strategy="k-nearest",cutoff=8.0,max_neighbors=num_neighbors,atom_features="cgcnn",
                                id=cif_id,compute_line_graph = True,use_canonize = True,structure_type=structure_type)
            if structure_type == 'jarvis':
                storage_list.append((g, lg, num_nodes, lattice_mat, composition, cif_id, targets))
            elif structure_type == 'pymatgen':
                storage_list.append((g, lg, num_nodes, lattice_mat, lattice_params, composition, cif_id, targets))
            max_atomic_number = torch.max(g.ndata['atomic_numbers']).item()
            if num_nodes > max_nodes:
                max_nodes = num_nodes
            if max_atomic_number > max_atomic_number_all:
                max_atomic_number_all = max_atomic_number

        print('max atomic number: {}'.format(max_atomic_number_all))
        # if save_dir is not None:
        #     if os.path.exists(save_dir) == False:
        #         os.makedirs(save_dir)
        #     with open(os.path.join(save_dir, 'storage_list.pkl'), 'wb') as f:
        #         pickle.dump(storage_list, f)

    else:
        print('Loading storage_list.pkl')
        with open(os.path.join(save_dir, 'storage_list.pkl'), 'rb') as f:
            storage_list = pickle.load(f)
        print('storage_list.pkl loaded')
        for idx, info in enumerate(storage_list):
            if idx%1000==0:
                print('storage_list idx: {}'.format(idx))
            g, lg, num_nodes, lattice_mat, composition, cif_id = info
            if num_nodes > max_nodes:
                max_nodes = num_nodes
            check_ram_usage(idx)
        print('Loaded storage_list.pkl')

    for idx, info in enumerate(storage_list):
        if idx%5000==0:
            print(idx)
        if structure_type == 'jarvis':
            g, lg, num_nodes, lattice_mat, composition, cif_id, targets = info
        elif structure_type == 'pymatgen':
            g, lg, num_nodes, lattice_mat, lattice_params, composition, cif_id, targets = info

        if cif_id in train_cif_ids_list:
            dataset_type = 'train'
        elif cif_id in val_cif_ids_list:
            dataset_type = 'val'

        pad_nodes = max_nodes - num_nodes
        if pad_nodes > 0:
            # Add dummy nodes
            g.add_nodes(pad_nodes)

            # Initialize features for padded nodes directly
            g.ndata['frac_coords'][num_nodes:] = torch.zeros((pad_nodes, g.ndata['frac_coords'].shape[1]),dtype=g.ndata['frac_coords'].dtype)
            g.ndata['cart_coords'][num_nodes:] = torch.zeros((pad_nodes, g.ndata['cart_coords'].shape[1]),dtype=g.ndata['cart_coords'].dtype)
            g.ndata['atom_features'][num_nodes:] = torch.zeros((pad_nodes, g.ndata['atom_features'].shape[1]),dtype=g.ndata['atom_features'].dtype)
            g.ndata['atomic_numbers'][num_nodes:] = torch.zeros(pad_nodes, dtype=g.ndata['atomic_numbers'].dtype)
            g.ndata['node_class'] = torch.cat([torch.ones(num_nodes),torch.zeros(pad_nodes)]).unsqueeze(-1)

        else:
            g.ndata['node_class'] = torch.ones(num_nodes).unsqueeze(-1)

        # g.ndata['frac_coords'] = torch.vstack((g.ndata['frac_coords'], torch.zeros((max_nodes-num_nodes, g.ndata['frac_coords'].shape[1]))))
        # g.ndata['node_class'] = torch.vstack((torch.ones(num_nodes), torch.zeros(max_nodes-num_nodes)))
        # g.ndata['atom_features'] = torch.vstack((g.ndata['atom_features'], torch.zeros((max_nodes-num_nodes, g.ndata['atom_features'].shape[1]))))

        data_dict[dataset_type]['graphs'].append(g)
        data_dict[dataset_type]['line_graphs'].append(lg)
        data_dict[dataset_type]['lattice_mats'].append(torch.tensor(lattice_mat).float())
        if structure_type == 'pymatgen':
            data_dict[dataset_type]['lattice_params'].append(torch.tensor(lattice_params).float())
        data_dict[dataset_type]['compositions'].append(composition)
        data_dict[dataset_type]['cif_ids'].append(cif_id)
        data_dict[dataset_type]['targets'].append(targets)

        check_ram_usage(idx)

    if scale_lattice: 
        scaler = StandardScalerTorch()
        data_dict['train']['lattice_params'] = scale_params_list(data_dict['train']['lattice_params'], scaler, fit=True)
        data_dict['val']['lattice_params'] = scale_params_list(data_dict['val']['lattice_params'], scaler, fit=False)
        state = {"mean": scaler.mean, "std": scaler.std}
        torch.save(state, os.path.join(save_dir, "lattice_scaler.pt"))
        
    return data_dict

def scale_params_list(params_list, scaler, fit=False):
    X = torch.stack(params_list, dim=0)        # (N, 6)
    if fit:                                    # only once on TRAIN set
        scaler.fit(X)
    Xz = scaler.transform(X)                   # standardized (N, 6)
    return list(Xz.unbind(0))  

def check_ram_usage(idx, threshold_percent=95.0):
    """Check RAM usage and return True if usage exceeds threshold."""
    mem = psutil.virtual_memory()
    used_percent = mem.percent

    if used_percent > threshold_percent:
        print("⚠️ RAM usage exceeds threshold! idx: {}".format(idx))
        return True
    return False