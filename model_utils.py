import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from typing import Optional
from graph_utils import create_blended_graphs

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

def apply_spectral_norm(
    model: nn.Module,
    n_power_iterations: int = 1,
    eps: float = 1e-12,
) -> nn.Module:
    """
    Apply spectral normalization to all Linear layers in `model` (in-place).
    This will also hit Linear layers inside MLPLayer, EdgeGatedGraphConv,
    and ALIGNNConv (since named_modules() traverses recursively).

    Args:
        model: your critic (e.g., ALIGNN instance)
        include_convs: if True, also SN Conv1d/2d/3d (usually unnecessary here)
        n_power_iterations: power iterations per forward (1 is standard)
        eps: numerical epsilon used by spectral_norm

    Returns:
        The same model (mutated in-place), for convenience.
    """
    target_types = (nn.Linear,)

    num_wrapped = 0
    for name, m in model.named_modules():
        if isinstance(m, target_types):
            # Avoid double-wrapping:
            # spectral_norm adds attributes like weight_orig / weight_u / weight_v
            if hasattr(m, "weight_orig") or hasattr(m, "weight_u"):
                continue

            spectral_norm(m, n_power_iterations=n_power_iterations, eps=eps)
            num_wrapped += 1

    # Optional: helpful debug print
    # print(f"[SN] Wrapped {num_wrapped} layers with spectral norm.")
    return model

def gradient_penalty(disc, real_data, fake_data, device, lambda_gp=10.0, eps=1e-12):
    g_hat, lg_hat, lattice_params_hat = create_blended_graphs(real_data, fake_data, device)

    # Ensure "hat" inputs require grad
    g_hat = g_hat.local_var()
    lg_hat = lg_hat.local_var()

    x_hat = g_hat.ndata["atom_features"]
    bl_hat = g_hat.edata["bondlength"]
    ang_hat = lg_hat.edata["bond_angle"]

    x_hat = x_hat.requires_grad_(True)
    bl_hat = bl_hat.requires_grad_(True)
    ang_hat = ang_hat.requires_grad_(True)
    lattice_params_hat = lattice_params_hat.requires_grad_(True)

    # Forward
    logits = disc(g_hat, lg_hat, lattice_params_hat)
    if logits.dim() == 2 and logits.size(-1) == 1:
        logits = logits.squeeze(-1)  # (B,)

    # Gradients of summed outputs
    grad_x, grad_bl, grad_ang, grad_lat = torch.autograd.grad(
        outputs=logits.sum(),
        inputs=[x_hat, bl_hat, ang_hat, lattice_params_hat],
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )
    B = g_hat.batch_size

    # --- reduce node grads per graph ---
    n_per_g = g_hat.batch_num_nodes()  # (B,)
    node_gid = torch.repeat_interleave(torch.arange(B, device=device), n_per_g)  # (N_total,)
    node_sq = (grad_x ** 2).sum(dim=1)  # (N_total,)
    node_sq_per_g = torch.zeros(B, device=device).index_add_(0, node_gid, node_sq)

    # --- reduce edge grads (bondlength) per graph ---
    e_per_g = g_hat.batch_num_edges()   # (B,)
    edge_gid = torch.repeat_interleave(torch.arange(B, device=device), e_per_g)  # (E_total,)

    # bondlength might be (E,) or (E,1) or (E,k) -> sum over last dim if needed
    grad_bl_sq = (grad_bl ** 2)
    if grad_bl_sq.dim() > 1:
        grad_bl_sq = grad_bl_sq.sum(dim=-1)
    edge_sq_per_g = torch.zeros(B, device=device).index_add_(0, edge_gid, grad_bl_sq)

    # --- reduce lg edge grads (bond_angle) per graph ---
    elg_per_g = lg_hat.batch_num_edges()  # (B,)
    lg_edge_gid = torch.repeat_interleave(torch.arange(B, device=device), elg_per_g)  # (Elg_total,)

    grad_ang_sq = (grad_ang ** 2)
    if grad_ang_sq.dim() > 1:
        grad_ang_sq = grad_ang_sq.sum(dim=-1)
    lg_edge_sq_per_g = torch.zeros(B, device=device).index_add_(0, lg_edge_gid, grad_ang_sq)

    # --- lattice grads per graph ---
    lat_sq_per_g = (grad_lat ** 2).sum(dim=-1)  # (B,)

    # Total norm per graph
    grad_norm = (node_sq_per_g + edge_sq_per_g + lg_edge_sq_per_g + lat_sq_per_g + eps).sqrt()  # (B,)

    gp = lambda_gp * ((grad_norm - 1.0) ** 2).mean()
    return gp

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

def sample_gumbel(shape, eps=1e-20, device=None):
    # Samples from gumbel distribution (0,1)
    U = torch.rand(shape, device=device) # random samples from Uniform(0,1)
    return -torch.log(-torch.log(U + eps) + eps) # convert uniform to gumbel

def gumbel_softmax(logits, tau=1.0, hard=False, dim=-1):
    """
    logits: [..., K]
    tau: temperature (>0). Lower -> sharper (≈ one-hot)
    hard: if True, use straight-through (hard sample in forward, soft grad in backward)
    """
    g = sample_gumbel(logits.shape, device=logits.device)
    y_soft = F.softmax((logits + g) / tau, dim=dim)

    if not hard:
        return y_soft

    # Straight-through: y_hard has one-hot values in forward,
    # gradients flow through y_soft.
    index = y_soft.max(dim, keepdim=True)[1]
    y_hard = torch.zeros_like(y_soft).scatter_(dim, index, 1.0)
    return y_hard.detach() - y_soft.detach() + y_soft

def lattice_from_parameters_batched(lattice_params, eps=1e-12):
    """
    lengths:  (B,3) = [a,b,c]
    angles:   (B,3) = [alpha,beta,gamma] in degrees
    returns:  (B,3,3) EXACT pymatgen lattice matrices
    """
    a, b, c = lattice_params[:, 0], lattice_params[:, 1], lattice_params[:, 2]

    alpha = torch.deg2rad(lattice_params[:, 3])
    beta  = torch.deg2rad(lattice_params[:, 4])
    gamma = torch.deg2rad(lattice_params[:, 5])

    ca, cb, cg = torch.cos(alpha), torch.cos(beta), torch.cos(gamma)
    sb = torch.sin(beta)

    L = torch.zeros((lattice_params.size(0), 3, 3),
                    device=lattice_params.device,
                    dtype=lattice_params.dtype)

    # a vector
    L[:, 0, 0] = a * sb
    L[:, 0, 2] = a * cb

    # b vector
    bx = b * (cg - ca * cb) / (sb + eps)
    by = b * torch.sqrt(torch.clamp(1 - ca**2 - (bx / b)**2, min=0.0))
    L[:, 1, 0] = bx
    L[:, 1, 1] = by
    L[:, 1, 2] = b * ca

    # c vector
    L[:, 2, 2] = c

    return L

def niggli_params_to_niggli_matrix(params, eps=1e-12):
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