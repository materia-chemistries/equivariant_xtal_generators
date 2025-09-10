import torch
from torch import nn
import torch.nn.functional as F
import pickle as pk
import numpy as np
import time
import os
import json
from functools import partial
from utils import init_weights, distance_matrix_loss, check_weights, check_gradients, mae_perc_fn, split_nodes, create_extended_adj_batched, classification_rate_onehot, plot_and_save_results_graphs

def train_test_egae_normed(model, train_loader, val_loader, return_preds_targs=False, save_dir = None, exp_dict = None):
    """
    Trains and tests EGVAE using fractional coordinates.
    Saves prediction accuracy for atomic composition and coordinates by epoch in line graphs.
    """
    filepath = os.path.dirname(os.path.abspath(__file__))
    if exp_dict is None:
        with open(os.path.join(filepath, 'config.json'), 'r') as file:
            exp_dict = json.load(file)

    criterion_dict = {"coords": {"mse": nn.MSELoss(reduction="mean"), "mae": nn.L1Loss(reduction="mean"), 
                                "huber": nn.HuberLoss(reduction="mean"), "interatomic distance": distance_matrix_loss},
                        "nodes": {"bce": nn.BCELoss()},
                        "adjacency matrix": {"bce": F.binary_cross_entropy}}

    device = torch.device("cuda")
    model.to(device)
    model.node_embedding.apply(partial(init_weights, init_type=exp_dict['Encoder Weight Init']))
    model.encoder.apply(partial(init_weights, init_type=exp_dict['Encoder Weight Init']))
    model.decoder.coords_predictor.apply(partial(init_weights, init_type=exp_dict['Decoder GNN Weight Init']))

    ######## LOSS, OPTIMIZER, SCHEDULER ########
    coords_criterion = criterion_dict['coords'][exp_dict['Coords Loss']]
    node_class_criterion = criterion_dict['nodes'][exp_dict['Node Class Loss']]
    adj_matx_criterion = criterion_dict['adjacency matrix'][exp_dict['Adjacency Matrix Loss']]

    params = model.parameters()
    model_total_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(params, lr=exp_dict['Learning Rate'], weight_decay=1e-5)
    print(f"Number of parameters: {model_total_params}")

    ######## RESULTS AND EXPERIMENTAL DESCRIPTION ########
    results_dict = {
        'Coords Loss': {'Train': [], 'Test': []},
        'Cart Coords MAE': {'Train': [], 'Test': []},
        'Cart Coords MAE Zeros': {'Train': [], 'Test': []},
        'Cart Coords MAE Non-Zeros': {'Train': [], 'Test': []},
        'Cart Coords % MAE Non-Zeros': {'Train': [], 'Test': []},
        'Real Cart Coords MAE': {'Train': [], 'Test': []},
        'Real Cart Coords MAE Zeros': {'Train': [], 'Test': []},
        'Real Cart Coords MAE Non-Zeros': {'Train': [], 'Test': []},
        'Real Cart Coords % MAE Non-Zeros': {'Train': [], 'Test': []},
        'Node Class Loss': {'Train': [], 'Test': []},
        'Node Class TPR': {'Train': [], 'Test': []},
        'Node Class TNR': {'Train': [], 'Test': []},
        'Adjacency Matrix Loss': {'Train': [], 'Test': []},
        'Adjacency Matrix TPR': {'Train': [], 'Test': []},
        'Adjacency Matrix TNR': {'Train': [], 'Test': []},
        'KL Div Loss': {'Train': [], 'Test': []},
        'Total Loss': {'Train': [], 'Test': []}
    }

    num_linear_layers_adj_decoder = 1#0
    # for layer in model.decoder.adj_predictor.net:
    #     if isinstance(layer, nn.Linear):
    #         num_linear_layers_adj_decoder += 1

    exp_dict['Num Train Instances']=len(train_loader.sampler)
    exp_dict['Num Val Instances']=len(val_loader.sampler)
    exp_dict['Num Model Params']=model_total_params
    exp_dict['Num Encoder Conv Layers']=len(model.encoder.convs)
    exp_dict['Num Decoder Conv Layers']=len(model.decoder.coords_predictor.convs)
    exp_dict['Num Decoder Adj Pred Layers']=num_linear_layers_adj_decoder
    exp_dict['Latent Dim']=model.embedding_dim

    ######## OPTIMIZATION LOOP ########
    t0 = time.time()
    for epoch in range(exp_dict['Num Epochs']):
        t = time.time()
        train_init_time = time.time()

        # train
        all_losses_train, all_results_train, all_results_real_train = train_loop_egae_normed(train_loader, model, coords_criterion, node_class_criterion, adj_matx_criterion, optimizer, epoch, device, exp_dict, return_preds_targs=return_preds_targs)
        losses_train, coords_losses_train, node_class_losses_train, adj_matx_losses_train, kl_div_losses_train = all_losses_train
        coords_mae_train, coords_mae_perc_train, coords_zeros_mae_train, coords_mae_perc_zeros_train, coords_non_zeros_mae_train, coords_non_zeros_mae_perc_train, tpr_node_class_train, tnr_node_class_train, tpr_adj_matx_train, tnr_adj_matx_train = all_results_train
        coords_mae_real_train, coords_mae_perc_real_train, coords_zeros_mae_real_train, coords_mae_perc_zeros_real_train, coords_non_zeros_mae_real_train, coords_non_zeros_mae_perc_real_train = all_results_real_train

        # test
        all_losses_test, all_results_test, all_results_real_test = test_loop_egae_normed(val_loader, model, coords_criterion, node_class_criterion, adj_matx_criterion, optimizer, epoch, device, exp_dict, return_preds_targs=return_preds_targs)
        losses_test, coords_losses_test, node_class_losses_test, adj_matx_losses_test, kl_div_losses_test = all_losses_test
        coords_mae_test, coords_mae_perc_test, coords_zeros_mae_test, coords_mae_perc_zeros_test, coords_non_zeros_mae_test, coords_non_zeros_mae_perc_test, tpr_node_class_test, tnr_node_class_test, tpr_adj_matx_test, tnr_adj_matx_test = all_results_test
        coords_mae_real_test, coords_mae_perc_real_test, coords_zeros_mae_real_test, coords_mae_perc_zeros_real_test, coords_non_zeros_mae_real_test, coords_non_zeros_mae_perc_real_test = all_results_real_test

        # store train and test results
        results_dict['Coords Loss']['Train'].append(coords_losses_train)
        results_dict['Coords Loss']['Test'].append(coords_losses_test)
        results_dict['Cart Coords MAE']['Train'].append(coords_mae_train)
        results_dict['Cart Coords MAE']['Test'].append(coords_mae_test)
        results_dict['Cart Coords MAE Zeros']['Train'].append(coords_zeros_mae_train)
        results_dict['Cart Coords MAE Zeros']['Test'].append(coords_zeros_mae_test)
        results_dict['Cart Coords MAE Non-Zeros']['Train'].append(coords_non_zeros_mae_train)
        results_dict['Cart Coords MAE Non-Zeros']['Test'].append(coords_non_zeros_mae_test)
        results_dict['Cart Coords % MAE Non-Zeros']['Train'].append(coords_non_zeros_mae_perc_train)
        results_dict['Cart Coords % MAE Non-Zeros']['Test'].append(coords_non_zeros_mae_perc_test)
        results_dict['Real Cart Coords MAE']['Train'].append(coords_mae_real_train)
        results_dict['Real Cart Coords MAE']['Test'].append(coords_mae_real_test)
        results_dict['Real Cart Coords MAE Zeros']['Train'].append(coords_zeros_mae_real_train)
        results_dict['Real Cart Coords MAE Zeros']['Test'].append(coords_zeros_mae_real_test)
        results_dict['Real Cart Coords MAE Non-Zeros']['Train'].append(coords_non_zeros_mae_real_train)
        results_dict['Real Cart Coords MAE Non-Zeros']['Test'].append(coords_non_zeros_mae_real_test)
        results_dict['Real Cart Coords % MAE Non-Zeros']['Train'].append(coords_non_zeros_mae_perc_real_train)
        results_dict['Real Cart Coords % MAE Non-Zeros']['Test'].append(coords_non_zeros_mae_perc_real_test)
        results_dict['Node Class Loss']['Train'].append(node_class_losses_train)
        results_dict['Node Class Loss']['Test'].append(node_class_losses_test)
        results_dict['Node Class TPR']['Train'].append(tpr_node_class_train)
        results_dict['Node Class TPR']['Test'].append(tpr_node_class_test)
        results_dict['Node Class TNR']['Train'].append(tnr_node_class_train)
        results_dict['Node Class TNR']['Test'].append(tnr_node_class_test)
        results_dict['Adjacency Matrix Loss']['Train'].append(adj_matx_losses_train)
        results_dict['Adjacency Matrix Loss']['Test'].append(adj_matx_losses_test)
        results_dict['Adjacency Matrix TPR']['Train'].append(tpr_adj_matx_train)
        results_dict['Adjacency Matrix TPR']['Test'].append(tpr_adj_matx_test)
        results_dict['Adjacency Matrix TNR']['Train'].append(tnr_adj_matx_train)
        results_dict['Adjacency Matrix TNR']['Test'].append(tnr_adj_matx_test)
        results_dict['KL Div Loss']['Train'].append(kl_div_losses_train)
        results_dict['KL Div Loss']['Test'].append(kl_div_losses_test)
        results_dict['Total Loss']['Train'].append(losses_train)
        results_dict['Total Loss']['Test'].append(losses_test)

        print('#########EPOCH TIME: {}#########'.format(time.time()-t))

        # if ((epoch == 0) or (epoch == (num_epochs-1))):
        #   torch.save(targets_train, os.path.join(save_dir, "targets_train_epoch_{}.pt".format(epoch)))
        #   torch.save(preds_train, os.path.join(save_dir, "preds_train_epoch_{}.pt".format(epoch)))
        #   torch.save(targets_test, os.path.join(save_dir, "targets_test_epoch_{}.pt".format(epoch)))
        #   torch.save(preds_test, os.path.join(save_dir, "preds_test_epoch_{}.pt".format(epoch)))

    if save_dir is not None:
        max_exp = max([int(i.split('_')[-1]) for i in os.listdir(save_dir) if 'exp' in i])
        full_save_dir = os.path.join(save_dir, 'exp_{}'.format(max_exp+1))
        if not os.path.exists(full_save_dir):
            os.makedirs(full_save_dir)
        plot_and_save_results_graphs(full_save_dir, results_dict)
        with open(os.path.join(full_save_dir, 'experimental_metadata.json'), "w") as json_file:
            json.dump(exp_dict, json_file, indent=4)

def train_loop_egae_normed(loader, model, coords_criterion, node_class_criterion, adj_matx_criterion, optimizer, epoch, device, exp_dict, return_preds_targs=False, binned_coords=False):
    coords_losses = []
    node_class_losses = []
    adj_matx_losses = []
    kl_div_losses = []
    losses = []

    coords_maes = []
    coords_mae_percs = []
    coords_zeros_maes = []
    coords_mae_perc_zeross = []
    coords_non_zeros_maes = []
    coords_non_zeros_mae_percs = []

    coords_maes_real = []
    coords_mae_percs_real = []
    coords_zeros_maes_real = []
    coords_mae_perc_zeross_real = []
    coords_non_zeros_maes_real = []
    coords_non_zeros_mae_percs_real = []

    total_true_positives_node_class = 0
    total_total_positives_node_class = 0
    total_true_negatives_node_class = 0
    total_total_negatives_node_class = 0

    total_true_positives_adj_matx = 0
    total_total_positives_adj_matx = 0
    total_true_negatives_adj_matx = 0
    total_total_negatives_adj_matx = 0

    model.train()
    targets = []
    preds = []
    lr = optimizer.param_groups[0]['lr']
    for batch_idx, (normalized_extended_coords, extended_coords_mean, extended_coords_global_std, node_class, neighbor_inds, composition, cif_id) in enumerate(loader):
        # print('BATCH IDX: {}'.format(batch_idx))

        optimizer.zero_grad()
        # print('checking model weights before forward')
        # check_weights(model)

        normalized_extended_coords = normalized_extended_coords.to(device)
        node_class = node_class.to(device)
        extended_coords_mean = extended_coords_mean.to(device)
        extended_coords_global_std = extended_coords_global_std.to(device)
        adj_extended = create_extended_adj_batched(neighbor_inds)
        adj_extended = adj_extended.to(device)

        normalized_extended_coords_recon, node_class_pred, adj_extended_pred, mu, logvar = model(normalized_extended_coords, neighbor_inds)
        # print('checking model weights after forward')
        # check_weights(model)

        normalized_extended_coords_recon_real, normalized_extended_coords_recon_fake = split_nodes(normalized_extended_coords_recon, node_class)
        normalized_extended_coords_real, normalized_extended_coords_fake = split_nodes(normalized_extended_coords, node_class)

        a1 = exp_dict['Alpha1']
        beta = exp_dict['Beta']
        gamma = exp_dict['Gamma']
        a2 = 1-a1
        coords_loss_real = coords_criterion(normalized_extended_coords_recon_real, normalized_extended_coords_real)
        coords_loss_fake = coords_criterion(normalized_extended_coords_recon_fake, normalized_extended_coords_fake)
        coords_loss = a1 * coords_loss_real + a2 * coords_loss_fake
        node_class_loss = node_class_criterion(node_class_pred, node_class)
        adj_loss_weight_matx = torch.ones_like(adj_extended, dtype=torch.float)
        adj_loss_weight_matx[adj_extended == 1] = gamma
        adj_matx_loss = adj_matx_criterion(adj_extended_pred, adj_extended, weight=adj_loss_weight_matx)

        kl_div_loss = beta * -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

        loss = coords_loss+node_class_loss+adj_matx_loss+kl_div_loss
        
        if len(extended_coords_global_std.shape)==2:
            extended_coords_global_std = extended_coords_global_std.unsqueeze(1)
        else:
            extended_coords_global_std = extended_coords_global_std.unsqueeze(1).unsqueeze(1)
        extended_coords_mean = extended_coords_mean.unsqueeze(1)
        coords_extended_recon = normalized_extended_coords_recon * extended_coords_global_std + extended_coords_mean
        coords_extended = normalized_extended_coords * extended_coords_global_std + extended_coords_mean
        coords_extended_recon_real, coords_extended_recon_fake = split_nodes(coords_extended_recon, node_class)
        coords_extended_real, coords_extended_fake = split_nodes(coords_extended, node_class)

        (coords_mae, coords_mae_perc, 
        coords_zeros_mae, coords_mae_perc_zeros, 
        coords_non_zeros_mae, coords_non_zeros_mae_perc) = mae_perc_fn(coords_extended_recon, coords_extended)

        (coords_mae_real, coords_mae_perc_real, 
        coords_zeros_mae_real, coords_mae_perc_zeros_real, 
        coords_non_zeros_mae_real, coords_non_zeros_mae_perc_real) = mae_perc_fn(coords_extended_recon_real, coords_extended_real)

        num_correct_node_class, numel_node_class, true_positives_node_class, total_positives_node_class, true_negatives_node_class, total_negatives_node_class = classification_rate_onehot(node_class_pred, node_class)
        total_true_positives_node_class += true_positives_node_class
        total_total_positives_node_class += total_positives_node_class
        total_true_negatives_node_class += true_negatives_node_class
        total_total_negatives_node_class += total_negatives_node_class

        num_correct_adj_matx, numel_adj_matx, true_positives_adj_matx, total_positives_adj_matx, true_negatives_adj_matx, total_negatives_adj_matx = classification_rate_onehot(adj_extended_pred, adj_extended)
        total_true_positives_adj_matx += true_positives_adj_matx
        total_total_positives_adj_matx += total_positives_adj_matx
        total_true_negatives_adj_matx += true_negatives_adj_matx
        total_total_negatives_adj_matx += total_negatives_adj_matx
        
        coords_losses.append(coords_loss.item())
        kl_div_losses.append(kl_div_loss.item())
        node_class_losses.append(node_class_loss.item())
        adj_matx_losses.append(adj_matx_loss.item())
        losses.append(loss.item())

        coords_maes.append(coords_mae)
        coords_mae_percs.append(coords_mae_perc)
        coords_zeros_maes.append(coords_zeros_mae)
        coords_mae_perc_zeross.append(coords_mae_perc_zeros)
        coords_non_zeros_maes.append(coords_non_zeros_mae)
        coords_non_zeros_mae_percs.append(coords_non_zeros_mae_perc)

        coords_maes_real.append(coords_mae_real)
        coords_mae_percs_real.append(coords_mae_perc_real)
        coords_zeros_maes_real.append(coords_zeros_mae_real)
        coords_mae_perc_zeross_real.append(coords_mae_perc_zeros_real)
        coords_non_zeros_maes_real.append(coords_non_zeros_mae_real)
        coords_non_zeros_mae_percs_real.append(coords_non_zeros_mae_perc_real)

        loss.backward()
        # print('checking model weights after backward')
        # check_weights(model)
        # if batch_idx == 0:
        #     print('checking model gradients after backward')
        #     check_gradients(model)
        # if exp_dict['Clip Gradients']:
        #     torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=exp_dict['Grad Clip Norm'])
        optimizer.step()
        # print('checking model weights after optimizer update')
        # check_weights(model)

    coords_maes = round(torch.mean(torch.tensor(coords_maes)).item(), 4)
    coords_mae_percs = round(torch.mean(torch.tensor(coords_mae_percs)).item(), 4)
    coords_zeros_maes = round(torch.mean(torch.tensor(coords_zeros_maes)).item(), 4)
    coords_mae_perc_zeross = round(torch.mean(torch.tensor(coords_mae_perc_zeross)).item(), 4)
    coords_non_zeros_maes = round(torch.mean(torch.tensor(coords_non_zeros_maes)).item(), 4)
    coords_non_zeros_mae_percs = round(torch.mean(torch.tensor(coords_non_zeros_mae_percs)).item(), 4)

    coords_maes_real = round(torch.mean(torch.tensor(coords_maes_real)).item(), 4)
    coords_mae_percs_real = round(torch.mean(torch.tensor(coords_mae_percs_real)).item(), 4)
    coords_zeros_maes_real = round(torch.mean(torch.tensor(coords_zeros_maes_real)).item(), 4)
    coords_mae_perc_zeross_real = round(torch.mean(torch.tensor(coords_mae_perc_zeross_real)).item(), 4)
    coords_non_zeros_maes_real = round(torch.mean(torch.tensor(coords_non_zeros_maes_real)).item(), 4)
    coords_non_zeros_mae_percs_real = round(torch.mean(torch.tensor(coords_non_zeros_mae_percs_real)).item(), 4)

    tpr_node_class = round(total_true_positives_node_class/total_total_positives_node_class, 4)
    tnr_node_class = round(total_true_negatives_node_class/total_total_negatives_node_class, 4)
    tpr_adj_matx = round(total_true_positives_adj_matx/total_total_positives_adj_matx, 4)
    tnr_adj_matx = round(total_true_negatives_adj_matx/total_total_negatives_adj_matx, 4)
    avg_num_tp_nodes = round(total_true_positives_node_class/len(loader.sampler), 1)
    avg_num_p_nodes = round(total_total_positives_node_class/len(loader.sampler), 1)
    avg_num_tn_nodes = round(total_true_negatives_node_class/len(loader.sampler), 1)
    avg_num_n_nodes = round(total_total_negatives_node_class/len(loader.sampler), 1)
    avg_num_tp_adj = round(total_true_positives_adj_matx/len(loader.sampler), 1)
    avg_num_p_adj = round(total_total_positives_adj_matx/len(loader.sampler), 1)
    avg_num_tn_adj = round(total_true_negatives_adj_matx/len(loader.sampler), 1)
    avg_num_n_adj = round(total_total_negatives_adj_matx/len(loader.sampler), 1)

    coords_losses = round(torch.mean(torch.tensor(coords_losses)).item(), 4)
    node_class_losses = round(torch.mean(torch.tensor(node_class_losses)).item(), 4)
    adj_matx_losses = round(torch.mean(torch.tensor(adj_matx_losses)).item(), 4)
    kl_div_losses = round(torch.mean(torch.tensor(kl_div_losses)).item(), 4)
    losses = round(torch.mean(torch.tensor(losses)).item(), 4)
    
    all_losses = (losses, coords_losses, node_class_losses, adj_matx_losses, kl_div_losses)
    all_results = (coords_maes, coords_mae_percs, coords_zeros_maes, coords_mae_perc_zeross, coords_non_zeros_maes, coords_non_zeros_mae_percs, 
        tpr_node_class, tnr_node_class, tpr_adj_matx, tnr_adj_matx)
    all_results_real = (coords_maes_real, coords_mae_percs_real, coords_zeros_maes_real, coords_mae_perc_zeross_real, coords_non_zeros_maes_real, coords_non_zeros_mae_percs_real)
    # targets = torch.stack(targets, dim=0)
    # preds = torch.stack(preds, dim=0)
    # coords_losses, coords_maes, kl_div_losses = None, None, None

    print('TRAIN - Epoch: {}, LR: {}'.format(epoch, lr))
    print('Loss: {}, Coords Loss: {}, KL Div Loss: {}, Node Class Loss: {}, Adj Matx Loss: {}'.format(losses, coords_losses, kl_div_losses, node_class_losses, adj_matx_losses))
    print('Coords MAE: {}, Real Coords MAE: {}, Real Non-Zero Coords % MAE: {}'.format(coords_maes, coords_maes_real, coords_non_zeros_mae_percs_real))
    print('Node Class TPR: {} ({}/{}), Node Class TNR: {} ({}/{})'.format(tpr_node_class, avg_num_tp_nodes, avg_num_p_nodes, tnr_node_class, avg_num_tn_nodes, avg_num_n_nodes))
    print('Adj Matx TPR: {} ({}/{}), Adj Matx TNR: {} ({}/{})'.format(tpr_adj_matx, avg_num_tp_adj, avg_num_p_adj, tnr_adj_matx, avg_num_tn_adj, avg_num_n_adj))
    print("mu mean:", mu.mean().item(), "mu std:", mu.std().item())
    print("logvar mean:", logvar.mean().item(), "logvar std:", logvar.std().item())
    print('')

    return all_losses, all_results, all_results_real

def test_loop_egae_normed(loader, model, coords_criterion, node_class_criterion, adj_matx_criterion, optimizer, epoch, device, exp_dict, return_preds_targs=False, binned_coords=False):
    coords_losses = []
    node_class_losses = []
    adj_matx_losses = []
    kl_div_losses = []
    losses = []

    coords_maes = []
    coords_mae_percs = []
    coords_zeros_maes = []
    coords_mae_perc_zeross = []
    coords_non_zeros_maes = []
    coords_non_zeros_mae_percs = []

    coords_maes_real = []
    coords_mae_percs_real = []
    coords_zeros_maes_real = []
    coords_mae_perc_zeross_real = []
    coords_non_zeros_maes_real = []
    coords_non_zeros_mae_percs_real = []

    total_true_positives_node_class = 0
    total_total_positives_node_class = 0
    total_true_negatives_node_class = 0
    total_total_negatives_node_class = 0

    total_true_positives_adj_matx = 0
    total_total_positives_adj_matx = 0
    total_true_negatives_adj_matx = 0
    total_total_negatives_adj_matx = 0

    model.eval()
    targets = []
    preds = []
    lr = optimizer.param_groups[0]['lr']
    with torch.no_grad():
        for batch_idx, (normalized_extended_coords, extended_coords_mean, extended_coords_global_std, node_class, neighbor_inds, composition, cif_id) in enumerate(loader):
            # print('BATCH IDX: {}'.format(batch_idx))

            # print('checking model weights before forward')
            # check_weights(model)

            normalized_extended_coords = normalized_extended_coords.to(device)
            node_class = node_class.to(device)
            extended_coords_mean = extended_coords_mean.to(device)
            extended_coords_global_std = extended_coords_global_std.to(device)
            adj_extended = create_extended_adj_batched(neighbor_inds)
            adj_extended = adj_extended.to(device)

            normalized_extended_coords_recon, node_class_pred, adj_extended_pred, mu, logvar = model(normalized_extended_coords, neighbor_inds)
            # print('checking model weights after forward')
            # check_weights(model)

            normalized_extended_coords_recon_real, normalized_extended_coords_recon_fake = split_nodes(normalized_extended_coords_recon, node_class)
            normalized_extended_coords_real, normalized_extended_coords_fake = split_nodes(normalized_extended_coords, node_class)

            a1 = exp_dict['Alpha1']
            beta = exp_dict['Beta']
            gamma = exp_dict['Gamma']
            a2 = 1-a1
            coords_loss_real = coords_criterion(normalized_extended_coords_recon_real, normalized_extended_coords_real)
            coords_loss_fake = coords_criterion(normalized_extended_coords_recon_fake, normalized_extended_coords_fake)
            coords_loss = a1 * coords_loss_real + a2 * coords_loss_fake
            node_class_loss = node_class_criterion(node_class_pred, node_class)
            adj_loss_weight_matx = torch.ones_like(adj_extended, dtype=torch.float)
            adj_loss_weight_matx[adj_extended == 1] = gamma
            adj_matx_loss = adj_matx_criterion(adj_extended_pred, adj_extended, weight=adj_loss_weight_matx)

            kl_div_loss = beta * -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

            loss = coords_loss+node_class_loss+adj_matx_loss+kl_div_loss
            
            if len(extended_coords_global_std.shape)==2:
                extended_coords_global_std = extended_coords_global_std.unsqueeze(1)
            else:
                extended_coords_global_std = extended_coords_global_std.unsqueeze(1).unsqueeze(1)
            extended_coords_mean = extended_coords_mean.unsqueeze(1)
            coords_extended_recon = normalized_extended_coords_recon * extended_coords_global_std + extended_coords_mean
            coords_extended = normalized_extended_coords * extended_coords_global_std + extended_coords_mean
            coords_extended_recon_real, coords_extended_recon_fake = split_nodes(coords_extended_recon, node_class)
            coords_extended_real, coords_extended_fake = split_nodes(coords_extended, node_class)

            (coords_mae, coords_mae_perc, 
            coords_zeros_mae, coords_mae_perc_zeros, 
            coords_non_zeros_mae, coords_non_zeros_mae_perc) = mae_perc_fn(coords_extended_recon, coords_extended)

            (coords_mae_real, coords_mae_perc_real, 
            coords_zeros_mae_real, coords_mae_perc_zeros_real, 
            coords_non_zeros_mae_real, coords_non_zeros_mae_perc_real) = mae_perc_fn(coords_extended_recon_real, coords_extended_real)

            num_correct_node_class, numel_node_class, true_positives_node_class, total_positives_node_class, true_negatives_node_class, total_negatives_node_class = classification_rate_onehot(node_class_pred, node_class)
            total_true_positives_node_class += true_positives_node_class
            total_total_positives_node_class += total_positives_node_class
            total_true_negatives_node_class += true_negatives_node_class
            total_total_negatives_node_class += total_negatives_node_class

            num_correct_adj_matx, numel_adj_matx, true_positives_adj_matx, total_positives_adj_matx, true_negatives_adj_matx, total_negatives_adj_matx = classification_rate_onehot(adj_extended_pred, adj_extended)
            total_true_positives_adj_matx += true_positives_adj_matx
            total_total_positives_adj_matx += total_positives_adj_matx
            total_true_negatives_adj_matx += true_negatives_adj_matx
            total_total_negatives_adj_matx += total_negatives_adj_matx
            
            coords_losses.append(coords_loss.item())
            kl_div_losses.append(kl_div_loss.item())
            node_class_losses.append(node_class_loss.item())
            adj_matx_losses.append(adj_matx_loss.item())
            losses.append(loss.item())

            coords_maes.append(coords_mae)
            coords_mae_percs.append(coords_mae_perc)
            coords_zeros_maes.append(coords_zeros_mae)
            coords_mae_perc_zeross.append(coords_mae_perc_zeros)
            coords_non_zeros_maes.append(coords_non_zeros_mae)
            coords_non_zeros_mae_percs.append(coords_non_zeros_mae_perc)

            coords_maes_real.append(coords_mae_real)
            coords_mae_percs_real.append(coords_mae_perc_real)
            coords_zeros_maes_real.append(coords_zeros_mae_real)
            coords_mae_perc_zeross_real.append(coords_mae_perc_zeros_real)
            coords_non_zeros_maes_real.append(coords_non_zeros_mae_real)
            coords_non_zeros_mae_percs_real.append(coords_non_zeros_mae_perc_real)

        coords_maes = round(torch.mean(torch.tensor(coords_maes)).item(), 4)
        coords_mae_percs = round(torch.mean(torch.tensor(coords_mae_percs)).item(), 4)
        coords_zeros_maes = round(torch.mean(torch.tensor(coords_zeros_maes)).item(), 4)
        coords_mae_perc_zeross = round(torch.mean(torch.tensor(coords_mae_perc_zeross)).item(), 4)
        coords_non_zeros_maes = round(torch.mean(torch.tensor(coords_non_zeros_maes)).item(), 4)
        coords_non_zeros_mae_percs = round(torch.mean(torch.tensor(coords_non_zeros_mae_percs)).item(), 4)

        coords_maes_real = round(torch.mean(torch.tensor(coords_maes_real)).item(), 4)
        coords_mae_percs_real = round(torch.mean(torch.tensor(coords_mae_percs_real)).item(), 4)
        coords_zeros_maes_real = round(torch.mean(torch.tensor(coords_zeros_maes_real)).item(), 4)
        coords_mae_perc_zeross_real = round(torch.mean(torch.tensor(coords_mae_perc_zeross_real)).item(), 4)
        coords_non_zeros_maes_real = round(torch.mean(torch.tensor(coords_non_zeros_maes_real)).item(), 4)
        coords_non_zeros_mae_percs_real = round(torch.mean(torch.tensor(coords_non_zeros_mae_percs_real)).item(), 4)

        tpr_node_class = round(total_true_positives_node_class/total_total_positives_node_class, 4)
        tnr_node_class = round(total_true_negatives_node_class/total_total_negatives_node_class, 4)
        tpr_adj_matx = round(total_true_positives_adj_matx/total_total_positives_adj_matx, 4)
        tnr_adj_matx = round(total_true_negatives_adj_matx/total_total_negatives_adj_matx, 4)
        avg_num_tp_nodes = round(total_true_positives_node_class/len(loader.sampler), 1)
        avg_num_p_nodes = round(total_total_positives_node_class/len(loader.sampler), 1)
        avg_num_tn_nodes = round(total_true_negatives_node_class/len(loader.sampler), 1)
        avg_num_n_nodes = round(total_total_negatives_node_class/len(loader.sampler), 1)
        avg_num_tp_adj = round(total_true_positives_adj_matx/len(loader.sampler), 1)
        avg_num_p_adj = round(total_total_positives_adj_matx/len(loader.sampler), 1)
        avg_num_tn_adj = round(total_true_negatives_adj_matx/len(loader.sampler), 1)
        avg_num_n_adj = round(total_total_negatives_adj_matx/len(loader.sampler), 1)

        coords_losses = round(torch.mean(torch.tensor(coords_losses)).item(), 4)
        node_class_losses = round(torch.mean(torch.tensor(node_class_losses)).item(), 4)
        adj_matx_losses = round(torch.mean(torch.tensor(adj_matx_losses)).item(), 4)
        kl_div_losses = round(torch.mean(torch.tensor(kl_div_losses)).item(), 4)
        losses = round(torch.mean(torch.tensor(losses)).item(), 4)
        
        all_losses = (losses, coords_losses, node_class_losses, adj_matx_losses, kl_div_losses)
        all_results = (coords_maes, coords_mae_percs, coords_zeros_maes, coords_mae_perc_zeross, coords_non_zeros_maes, coords_non_zeros_mae_percs, 
            tpr_node_class, tnr_node_class, tpr_adj_matx, tnr_adj_matx)
        all_results_real = (coords_maes_real, coords_mae_percs_real, coords_zeros_maes_real, coords_mae_perc_zeross_real, coords_non_zeros_maes_real, coords_non_zeros_mae_percs_real)
        # targets = torch.stack(targets, dim=0)
        # preds = torch.stack(preds, dim=0)
        # coords_losses, coords_maes, kl_div_losses = None, None, None

        print('TEST - Epoch: {}, LR: {}'.format(epoch, lr))
        print('Loss: {}, Coords Loss: {}, KL Div Loss: {}, Node Class Loss: {}, Adj Matx Loss: {}'.format(losses, coords_losses, kl_div_losses, node_class_losses, adj_matx_losses))
        print('Coords MAE: {}, Real Coords MAE: {}, Real Non-Zero Coords % MAE: {}'.format(coords_maes, coords_maes_real, coords_non_zeros_mae_percs_real))
        print('Node Class TPR: {} ({}/{}), Node Class TNR: {} ({}/{})'.format(tpr_node_class, avg_num_tp_nodes, avg_num_p_nodes, tnr_node_class, avg_num_tn_nodes, avg_num_n_nodes))
        print('Adj Matx TPR: {} ({}/{}), Adj Matx TNR: {} ({}/{})'.format(tpr_adj_matx, avg_num_tp_adj, avg_num_p_adj, tnr_adj_matx, avg_num_tn_adj, avg_num_n_adj))
        print("mu mean:", mu.mean().item(), "mu std:", mu.std().item())
        print("logvar mean:", logvar.mean().item(), "logvar std:", logvar.std().item())
        print('')

    return all_losses, all_results, all_results_real