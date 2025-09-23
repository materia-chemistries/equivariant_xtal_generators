import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

def distance_matrix_loss(pred_coords, true_coords):
    # Compute pairwise distance matrices
    pred_dists = torch.cdist(pred_coords, pred_coords)
    true_dists = torch.cdist(true_coords, true_coords)
    return F.mse_loss(pred_dists, true_dists)
    
def create_extended_adj_batched(all_extended_neighbor_inds):
    """
    Create batched adjacency matrices from batched neighbor index tensors.

    Args:
        all_extended_neighbor_inds: torch.Tensor of shape (B, N, M), neighbor indices per node.
        max_nodes: int, the index used for padding (ignored in adjacency).

    Returns:
        adj: torch.Tensor of shape (B, N, N), dense adjacency matrices.
    """
    B, N, M = all_extended_neighbor_inds.shape
    device = all_extended_neighbor_inds.device
    src = torch.arange(N, device=device).view(1, N, 1).expand(B, N, M).reshape(B, -1)
    dst = all_extended_neighbor_inds.reshape(B, -1)
    mask = (src != N-1) & (dst != N-1)
    adj = torch.zeros((B, N, N), device=device).float()

    # Scatter ones into adjacency for each batch
    for b in range(B):
        valid_src = src[b][mask[b]]
        valid_dst = dst[b][mask[b]]
        adj[b, valid_src, valid_dst] = 1.0

    return adj

def mae_perc_fn(pred, true, epsilon = 0.01):
    mae = torch.mean(torch.abs(pred-true))
    mae_perc = 100*torch.mean(mae/(true+epsilon))

    zero_mask = (true <= epsilon)
    non_zero_mask = (true > epsilon)

    # Extract zero and non-zero entries
    pred_zeros = pred[zero_mask]
    true_zeros = true[zero_mask]

    pred_non_zeros = pred[non_zero_mask]
    true_non_zeros = true[non_zero_mask]

    mae_zeros = torch.mean(torch.abs(pred_zeros - true_zeros))
    mae_perc_zeros = 100*torch.mean(torch.abs(pred_zeros - true_zeros)/(true_zeros+epsilon))

    mae_non_zeros = torch.mean(torch.abs(pred_non_zeros - true_non_zeros))
    mae_perc_non_zeros = 100*torch.mean(torch.abs(pred_non_zeros - true_non_zeros)/true_non_zeros)

    if torch.isnan(mae_zeros):
        mae_zeros = 0
        mae_perc_zeros = 0

    return mae, mae_perc, mae_zeros, mae_perc_zeros, mae_non_zeros, mae_perc_non_zeros

def classification_rate_onehot(pred_onehot, true_onehot):
    # returns the number of correct predictions given two tensors containing 0/1
    # true_onehot contains onehot encoding of true class, pred_onehot contains binary probabilities
    pred_binary = (pred_onehot>0.5).long()
    num_correct = torch.sum((true_onehot == pred_binary).long()).item()
    numel = torch.numel(true_onehot)
    true_positives = torch.sum((pred_binary == 1) & (true_onehot == 1)).item()
    true_negatives = torch.sum((pred_binary == 0) & (true_onehot == 0)).item()
    total_positives = torch.sum(true_onehot == 1).item()
    total_negatives = torch.sum(true_onehot == 0).item()

    return(num_correct, numel, true_positives, total_positives, true_negatives, total_negatives)

def classification_rate_onehot(pred_onehot, true_onehot):
    # returns the number of correct predictions given two tensors containing 0/1
    # true_onehot contains onehot encoding of true class, pred_onehot contains binary probabilities

    pred_binary = (pred_onehot>0.5).long()
    num_correct = torch.sum((true_onehot == pred_binary).long()).item()
    numel = torch.numel(true_onehot)
    true_positives = torch.sum((pred_binary == 1) & (true_onehot == 1)).item()
    true_negatives = torch.sum((pred_binary == 0) & (true_onehot == 0)).item()
    total_positives = torch.sum(true_onehot == 1).item()
    total_negatives = torch.sum(true_onehot == 0).item()

    return(num_correct, numel, true_positives, total_positives, true_negatives, total_negatives)

def plot_and_save_results_graphs(save_dir, results_dict):

    col_names = []
    best_epochs = []
    best_vals = []
    for metric in results_dict.keys():
        epochs = np.arange(len(results_dict[metric]['Train']))
        plt.figure()
        plt.plot(epochs, results_dict[metric]['Train'], label='Train')
        plt.plot(epochs, results_dict[metric]['Test'], label='Test')
        plt.xlabel('Epochs')
        plt.ylabel(metric)
        plt.title(metric)
        plt.legend()
        plt.grid()
        plt.savefig(os.path.join(save_dir, '{}.png'.format(metric)))
        plt.close()
        col_names.append(metric + ' ' + 'Train')
        col_names.append(metric + ' ' + 'Test')
        if ((metric == 'Atoms Pred Rate') or ('TPR' in metric) or ('TNR' in metric)):
            best_train_val = max(results_dict[metric]['Train'])
            best_train_epoch = results_dict[metric]['Train'].index(max(results_dict[metric]['Train']))
            best_test_val = max(results_dict[metric]['Test'])
            best_test_epoch = results_dict[metric]['Test'].index(max(results_dict[metric]['Test']))
            best_vals.extend([best_train_val, best_test_val])
            best_epochs.extend([best_train_epoch, best_test_epoch])
        else:
            best_train_val = min(results_dict[metric]['Train'])
            best_train_epoch = results_dict[metric]['Train'].index(min(results_dict[metric]['Train']))
            best_test_val = min(results_dict[metric]['Test'])
            best_test_epoch = results_dict[metric]['Test'].index(min(results_dict[metric]['Test']))
            best_vals.extend([best_train_val, best_test_val])
            best_epochs.extend([best_train_epoch, best_test_epoch])

    d = {'Col':col_names, 'Epoch':best_epochs, 'Value':best_vals}
    df = pd.DataFrame.from_dict(d)
    df.to_csv(os.path.join(save_dir, 'best_results.csv'), index=False)

    print(f"Plots saved to {save_dir}")

def plot_cov_matrix_distributions(tensor_list, bin_width=0.01):
    """
    Plot a 3x3 grid of histograms representing the distribution of values
    in the covariance matrices computed from a list of N x 3 tensors.
    
    Args:
        tensor_list (List[Tensor]): List of N x 3 PyTorch tensors.
        bin_width (float): Bin width for the histograms.
    """
    # Store values from each covariance matrix entry
    coords = ['x', 'y', 'z']
    cov_entries = {(i, j): [] for i in coords for j in coords}

    for tensor in tensor_list:
        if tensor.shape[1] != 3:
            raise ValueError("Each tensor must have shape N x 3")
        cov = torch.cov(tensor.T)  # torch.cov expects shape [D x N]
        for i, coord1 in enumerate(coords):
            for j, coord2 in enumerate(coords):
                cov_entries[(coord1, coord2)].append(cov[i, j].item())

    # Plotting
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for i, coord1 in enumerate(coords):
        for j, coord2 in enumerate(coords):
            values = cov_entries[(coord1, coord2)]
            min_val, max_val = min(values), max(values)
            bins = np.arange(min_val, max_val + bin_width, bin_width)
            axes[i, j].hist(values, bins=bins, edgecolor='black', alpha=0.7)
            axes[i, j].set_title("Cov[{},{}]".format(coord1, coord2))
            axes[i, j].set_xlabel("Value")
            axes[i, j].set_ylabel("Frequency")

    plt.tight_layout()
    plt.show()

def plot_coord_vals(all_true_data, all_pred_data, bin_size=0.01):
    for i in range(all_true_data.shape[0]):
        # Define bins with specified bin size from 0 to 1
        true_data = all_true_data[i]
        pred_data = all_pred_data[i]
        bins = torch.arange(0, 1 + bin_size, bin_size).numpy()

        # Plot each column (x, y, z)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        cols = ['x', 'y', 'z']

        for i, col in enumerate(cols):
            axes[i].hist(true_data[:, i].numpy(), bins=bins, alpha=0.6, label='True')
            axes[i].hist(pred_data[:, i].numpy(), bins=bins, alpha=0.6, label='Preds')
            axes[i].set_title(f'Frac Coord - {col} axis')
            axes[i].set_xlabel('Value')
            axes[i].set_ylabel('Frequency')
            axes[i].set_xlim(0, 1)
            axes[i].legend()

        plt.tight_layout()
        plt.show()

def plot_distance_ratios(g, coords_embedding):
    coords = g.ndata['frac_coords'].detach().cpu()
    coords_embedding = coords_embedding.detach().cpu()
    real_atoms_mask = g.ndata['node_class'].detach().cpu().bool().squeeze()
    real_coords, real_embedding = coords[real_atoms_mask], coords_embedding[real_atoms_mask]
    print('real coords: {}, real embedding: {}'.format(real_coords, real_embedding))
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
    print('real_coords_dists: {}, real_embedding_dists: {}'.format(real_coords_dists, real_embedding_dists))
    real_coords_dists_ratios = real_coords_dists[:, :, None, :] / real_coords_dists[:, None, :, :]
    real_embedding_dists_ratios = real_embedding_dists[:, :, None, :] / real_embedding_dists[:, None, :, :]
    diff = ((real_embedding_dists_ratios - real_coords_dists_ratios)/real_coords_dists_ratios).view(-1,3)
    print('diff: {}'.format(diff))
    
    diff_np = diff.numpy()
    fig, ax = plt.subplots(1, diff_np.shape[-1], figsize=(12, 4))
    axes = ['x', 'y', 'z']
    for i in range(diff_np.shape[-1]):
        col = diff_np[:, i]
        ax[i].hist(col, align="left")  # automatic bins
        ax[i].set_title("{} axis".format(axes[i]))
        ax[i].set_xlabel("% difference")
        ax[i].set_ylabel("Count")
    fig.suptitle("% difference in distance ratios between fractional coords and embeddings")
    
    return real_coords_dists_ratios, real_embedding_dists_ratios, diff