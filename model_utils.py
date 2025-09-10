import numpy as np
import torch
from torch import nn
from typing import Optional

def init_weights(m, init_type):
    assert init_type in ['xavier uniform', 'xavier normal', 'kaiming uniform', 'kaiming normal']
    if isinstance(m, nn.Linear):
        if init_type == 'xavier uniform':
            nn.init.xavier_uniform_(m.weight)
        elif init_type == 'xavier normal':
            nn.init.xavier_normal_(m.weight)
        elif init_type == 'kaiming uniform':
            nn.init.kaiming_uniform_(m.weight)
        elif init_type == 'kaiming normal':
            nn.init.kaiming_normal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

def check_weights(model):
    for name, param in model.named_parameters():
        if param is not None:
            try:
                p = param.data
                if torch.isnan(p).any():
                    print(f"NaNs found in: {name}")
                if torch.isinf(p).any():
                    print(f"Infs found in: {name}")
            except Exception as e:
                print(f"Error accessing {name}: {e}")

def check_gradients(model):
    for name, param in model.named_parameters():
        if param.grad is not None:
            if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                print(f"Bad gradient in: {name}")
            else:
                print('{} grad range: {}, {}'.format(name, torch.min(param.grad), torch.max(param.grad)))

def split_nodes(coords, node_mask):
    # Flatten both tensors across batch and node dimensions
    coords_flat = coords.view(-1, 3)       # shape: (B×N, 3)
    mask_bool = node_mask.flatten().bool()
    real_coords = coords_flat[mask_bool]   # shape: (num_real_atoms, 3)
    fake_coords = coords_flat[~mask_bool]
    return real_coords.float(), fake_coords.float()

def select_latent_neighbors(M, mask, k=12, thresh=0.5, fill_val=None, exclude_self=True):
    """
    Batched neighbor selection.

    Args:
        M: similarity/affinity matrix, shape (B, N, N) or (B, N, N, 1), values in [0,1]
        mask: real/fake row mask, shape (B, N), 1=real node, 0=fake node
        k: number of neighbors per row
        thresh: for fake rows, keep columns with M > thresh (then top-k)
        fill_val: index to pad when < k neighbors (default: N-1)
        exclude_self: exclude diagonal when selecting

    Returns:
        neighbors: LongTensor indices of shape (B, N, k)
    """
    # Normalize shapes
    if M.ndim == 4:
        assert M.size(-1) == 1, "If 4D, last dim must be 1."
        M2 = M.squeeze(-1)  # (B, N, N)
    else:
        assert M.ndim == 3, "M must be (B,N,N) or (B,N,N,1)."
        M2 = M

    B, N, _ = M2.shape
    device = M2.device
    mask = mask.to(dtype=torch.bool, device=device)       # (B, N)

    if fill_val is None:
        fill_val = N - 1
    fill_scalar = torch.tensor(fill_val, dtype=torch.long, device=device)

    # Exclude self (diagonal) by setting to -inf (so never selected)
    R = M2.clone()
    if exclude_self:
        diag = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)  # (1, N, N)
        R = R.masked_fill(diag, float('-inf'))

    # -------- Real rows: plain top-k --------
    # (B, N, k) indices of largest values
    idxs_real = torch.topk(R, k=k, dim=-1, largest=True).indices

    # -------- Fake rows: threshold + top-k + pad --------
    valid = (M2 > thresh)
    if exclude_self:
        valid = valid & (~diag)  # (B, N, N)

    # Set invalid to -inf, then top-k
    R_fake = R.masked_fill(~valid, float('-inf'))
    idxs_fake = torch.topk(R_fake, k=k, dim=-1, largest=True).indices  # (B, N, k)

    # Identify which chosen indices are truly valid (> thresh)
    valid_in_topk = torch.gather(valid, dim=-1, index=idxs_fake)  # (B, N, k), bool

    # Replace invalid picks with fill_val
    idxs_fake_padded = torch.where(valid_in_topk, idxs_fake, fill_scalar)

    # -------- Merge real vs fake rows --------
    row_is_real = mask.unsqueeze(-1)             # (B, N, 1) for broadcasting
    neighbors = torch.where(row_is_real, idxs_real, idxs_fake_padded).to(torch.long)

    # Force last row to be all fill_val (per your rule)
    neighbors[:, -1, :] = fill_val

    return neighbors

def select_latent_neighbors_simple(similarity_matrices, threshold=0.5, max_neighbors=12):
    """
    Args:
        similarity_matrices: torch.Tensor of shape (B, N, N)
        threshold: float, threshold for edge existence
        max_neighbors: int, maximum number of neighbors per node

    Returns:
        List of tuples (src_list, dst_list) per batch element
    """
    B, N, _ = similarity_matrices.shape
    edge_lists = []

    for i in range(B):
        sim = similarity_matrices[i]
        src_list = []
        dst_list = []

        for node in range(N):
            # Get neighbors above threshold
            similarities = sim[node]
            valid_neighbors = (similarities > threshold).nonzero(as_tuple=False).squeeze()

            if (valid_neighbors.numel() > 0) and (valid_neighbors.numel() <= max_neighbors):
                src_list.extend([node] * valid_neighbors.numel())
                if valid_neighbors.numel() == 1:
                    dst_list.extend([valid_neighbors.item()])
                else:
                    dst_list.extend(valid_neighbors.tolist())
            elif valid_neighbors.numel() > max_neighbors:
                # Sort by similarity score, descending
                scores = similarities[valid_neighbors]
                topk = torch.topk(scores, max_neighbors)
                selected_neighbors = valid_neighbors[topk.indices]
                src_list.extend([node] * max_neighbors)
                dst_list.extend(selected_neighbors.tolist())

        edge_lists.append((src_list, dst_list))

    return edge_lists

def periodic_mse_loss(pred_frac, true_frac):
    #min distance considering periodic images
    diff = pred_frac - true_frac
    diff = diff - torch.round(diff)
    return torch.mean(diff**2)