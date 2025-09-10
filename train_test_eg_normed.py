import torch
from torch import nn
import torch.nn.functional as F
import pickle as pk
import numpy as np
import time
import os
import json
from functools import partial
from utils import init_weights, distance_matrix_loss, check_weights, check_gradients, mae_perc_fn, split_nodes, classification_rate_onehot, plot_and_save_results_graphs

def train_test_egae_normed(model, train_loader, val_loader, return_preds_targs=False, save_dir = None, exp_dict = None):
    """
    Trains and tests ALIGNN VAE.
    Saves prediction accuracy for atomic composition and coordinates by epoch in line graphs.
    """
    filepath = os.path.dirname(os.path.abspath(__file__))
    if exp_dict is None:
        with open(os.path.join(filepath, 'config.json'), 'r') as file:
            exp_dict = json.load(file)

    criterion_dict = {"coords": {"mse": nn.MSELoss(reduction="mean"), "mae": nn.L1Loss(reduction="mean"), 
                                "huber": nn.HuberLoss(reduction="mean"), "interatomic distance": distance_matrix_loss},
                        "nodes": {"bce": nn.BCELoss()}}

    device = torch.device("cuda")
    model.to(device)
    model.node_embedding.apply(partial(init_weights, init_type=exp_dict['Encoder Weight Init']))
    model.encoder.apply(partial(init_weights, init_type=exp_dict['Encoder Weight Init']))

    ######## LOSS, OPTIMIZER, SCHEDULER ########
    coords_criterion = criterion_dict['coords'][exp_dict['Coords Loss']]
    node_class_criterion = criterion_dict['nodes'][exp_dict['Node Class Loss']]
    params = model.parameters()
    model_total_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(params, lr=exp_dict['Learning Rate'], weight_decay=1e-5)
    print(f"Number of parameters: {model_total_params}")

    ######## RESULTS AND EXPERIMENTAL DESCRIPTION ########
    results_dict = {
        'Cart Coords Loss': {'Train': [], 'Test': []},
        'Cart Coords MAE': {'Train': [], 'Test': []},
        'Cart Coords MAE Zeros': {'Train': [], 'Test': []},
        'Cart Coords MAE Non-Zeros': {'Train': [], 'Test': []},
        'Cart Coords % MAE Non-Zeros': {'Train': [], 'Test': []},
        'Real Cart Coords MAE': {'Train': [], 'Test': []},
        'Real Cart Coords MAE Zeros': {'Train': [], 'Test': []},
        'Real Cart Coords MAE Non-Zeros': {'Train': [], 'Test': []},
        'Real Cart Coords % MAE Non-Zeros': {'Train': [], 'Test': []},
        'Node Class Loss': {'Train': [], 'Test': []},
        'TPR': {'Train': [], 'Test': []},
        'TNR': {'Train': [], 'Test': []},
        'KL Div Loss': {'Train': [], 'Test': []},
        'Total Loss': {'Train': [], 'Test': []}
    }

    num_linear_layers_decoder = 1
    for layer in model.decoder.net:
        if isinstance(layer, nn.Linear):
            num_linear_layers_decoder += 1

    exp_dict['Num Train Instances']=len(train_loader.sampler)
    exp_dict['Num Val Instances']=len(val_loader.sampler)
    exp_dict['Num Model Params']=model_total_params
    exp_dict['Num Encoder Conv Layers']=len(model.encoder.convs)
    exp_dict['Num Decoder Layers']=num_linear_layers_decoder
    exp_dict['Latent Dim']=model.embedding_dim

    ######## OPTIMIZATION LOOP ########
    t0 = time.time()
    for epoch in range(exp_dict['Num Epochs']):
        t = time.time()
        train_init_time = time.time()

        # train
        all_losses_train, all_results_train, all_results_real_train = train_loop_egae_normed(train_loader, model, coords_criterion, node_class_criterion, optimizer, epoch, device, exp_dict, return_preds_targs=return_preds_targs)
        losses_train, coords_losses_train, node_class_losses_train, kl_div_losses_train = all_losses_train
        coords_mae_train, coords_mae_perc_train, coords_zeros_mae_train, coords_mae_perc_zeros_train, coords_non_zeros_mae_train, coords_non_zeros_mae_perc_train, tpr_train, tnr_train = all_results_train
        coords_mae_real_train, coords_mae_perc_real_train, coords_zeros_mae_real_train, coords_mae_perc_zeros_real_train, coords_non_zeros_mae_real_train, coords_non_zeros_mae_perc_real_train = all_results_real_train

        # test
        all_losses_test, all_results_test, all_results_real_test = test_loop_egae_normed(val_loader, model, coords_criterion, node_class_criterion, optimizer, epoch, device, exp_dict, return_preds_targs=return_preds_targs)
        losses_test, coords_losses_test, node_class_losses_test, kl_div_losses_test = all_losses_test
        coords_mae_test, coords_mae_perc_test, coords_zeros_mae_test, coords_mae_perc_zeros_test, coords_non_zeros_mae_test, coords_non_zeros_mae_perc_test, tpr_test, tnr_test = all_results_test
        coords_mae_real_test, coords_mae_perc_real_test, coords_zeros_mae_real_test, coords_mae_perc_zeros_real_test, coords_non_zeros_mae_real_test, coords_non_zeros_mae_perc_real_test = all_results_real_test

        # store train and test results
        results_dict['Cart Coords Loss']['Train'].append(coords_losses_train)
        results_dict['Cart Coords Loss']['Test'].append(coords_losses_test)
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
        results_dict['TPR']['Train'].append(tpr_train)
        results_dict['TPR']['Test'].append(tpr_test)
        results_dict['TNR']['Train'].append(tnr_train)
        results_dict['TNR']['Test'].append(tnr_test)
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

def train_loop_egae_normed(loader, model, coords_criterion, node_class_criterion, optimizer, epoch, device, exp_dict, return_preds_targs=False, binned_coords=False):
    coords_losses = []
    node_class_losses = []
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

    total_true_positives = 0
    total_total_positives = 0
    total_true_negatives = 0
    total_total_negatives = 0

    model.train()
    targets = []
    preds = []
    lr = optimizer.param_groups[0]['lr']
    for batch_idx, (coords, coords_extended, normalized_coords_extended, coords_extended_mean, coords_extended_global_std, node_class, neighbor_inds, composition, cif_id) in enumerate(loader):
        # print('BATCH IDX: {}'.format(batch_idx))

        optimizer.zero_grad()
        # print('checking model weights before forward')
        # check_weights(model)

        coords_extended = coords_extended.to(device)
        normalized_coords_extended = normalized_coords_extended.to(device)
        coords_extended_mean = coords_extended_mean.to(device)
        coords_extended_global_std = coords_extended_global_std.to(device)
        node_class = node_class.to(device)

        normalized_coords_extended_recon, node_class_pred, mu, logvar = model(normalized_coords_extended, neighbor_inds)
        # print('checking model weights after forward')
        # check_weights(model)

        normalized_coords_extended_recon_real, normalized_coords_extended_recon_fake = split_nodes(normalized_coords_extended_recon, node_class)
        normalized_coords_extended_real, normalized_coords_extended_fake = split_nodes(normalized_coords_extended, node_class)

        a1 = exp_dict['Alpha1']
        beta = exp_dict['Beta']
        a2 = 1-a1
        coords_loss_real = coords_criterion(normalized_coords_extended_recon_real, normalized_coords_extended_real)
        coords_loss_fake = coords_criterion(normalized_coords_extended_recon_fake, normalized_coords_extended_fake)
        coords_loss = a1 * coords_loss_real + a2 * coords_loss_fake
        node_class_loss = node_class_criterion(node_class_pred, node_class)
        kl_div_loss = beta * -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        loss = coords_loss+node_class_loss+kl_div_loss
        
        coords_extended_global_std = coords_extended_global_std.unsqueeze(1)
        coords_extended_mean = coords_extended_mean.unsqueeze(1)
        coords_extended_recon = normalized_coords_extended_recon * coords_extended_global_std + coords_extended_mean
        coords_extended_recon_real, coords_extended_recon_fake = split_nodes(coords_extended_recon, node_class)
        coords_extended_real, coords_extended_fake = split_nodes(coords_extended, node_class)

        (coords_mae, coords_mae_perc, 
        coords_zeros_mae, coords_mae_perc_zeros, 
        coords_non_zeros_mae, coords_non_zeros_mae_perc) = mae_perc_fn(coords_extended_recon, coords_extended)

        (coords_mae_real, coords_mae_perc_real, 
        coords_zeros_mae_real, coords_mae_perc_zeros_real, 
        coords_non_zeros_mae_real, coords_non_zeros_mae_perc_real) = mae_perc_fn(coords_extended_recon_real, coords_extended_real)

        num_correct, numel, true_positives, total_positives, true_negatives, total_negatives = classification_rate_onehot(node_class_pred, node_class)
        total_true_positives += true_positives
        total_total_positives += total_positives
        total_true_negatives += true_negatives
        total_total_negatives += total_negatives
        
        coords_losses.append(coords_loss.item())
        kl_div_losses.append(kl_div_loss.item())
        node_class_losses.append(node_class_loss.item())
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

        targets.append(coords_extended)
        preds.append(coords_extended_recon)

        loss.backward()
        # print('checking model weights after backward')
        # check_weights(model)
        if batch_idx == 0:
            print('checking model gradients after backward')
            check_gradients(model)
        if exp_dict['Clip Gradients']:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=exp_dict['Grad Clip Norm'])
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

    tpr = round(total_true_positives/total_total_positives, 4)
    tnr = round(total_true_negatives/total_total_negatives, 4)

    coords_losses = round(torch.mean(torch.tensor(coords_losses)).item(), 4)
    node_class_losses = round(torch.mean(torch.tensor(node_class_losses)).item(), 4)
    kl_div_losses = round(torch.mean(torch.tensor(kl_div_losses)).item(), 4)
    losses = round(torch.mean(torch.tensor(losses)).item(), 4)
    
    all_losses = (losses, coords_losses, node_class_losses, kl_div_losses)
    all_results = (coords_maes, coords_mae_percs, coords_zeros_maes, coords_mae_perc_zeross, coords_non_zeros_maes, coords_non_zeros_mae_percs, tpr, tnr)
    all_results_real = (coords_maes_real, coords_mae_percs_real, coords_zeros_maes_real, coords_mae_perc_zeross_real, coords_non_zeros_maes_real, coords_non_zeros_mae_percs_real)
    # targets = torch.stack(targets, dim=0)
    # preds = torch.stack(preds, dim=0)
    # coords_losses, coords_maes, kl_div_losses = None, None, None
    print('TRAIN - Epoch: {}, LR: {}, Loss: {}, Coords Loss: {}, Coords MAE: {}, Real Coords MAE: {}, KL Div Loss: {}, Node Class Loss: {}, TPR: {} ({}/{}), TNR: {} ({}/{})'
            .format(epoch, lr, losses, coords_losses, coords_maes,  coords_maes_real, kl_div_losses, node_class_losses, tpr, total_true_positives, total_total_positives, tnr, total_true_negatives, total_total_negatives))
    print("mu mean:", mu.mean().item(), "mu std:", mu.std().item())
    print("logvar mean:", logvar.mean().item(), "logvar std:", logvar.std().item())
    # print('TRAIN - Epoch: {}, LR: {}, Loss: {}, Coords Loss: {}, Coords MAE: {}, KL Div Loss: {}'.format(epoch, lr, losses, coords_losses, coords_maes, kl_div_losses))

    if return_preds_targs:
        return all_losses, all_results, targets, preds
    return all_losses, all_results, all_results_real

def test_loop_egae_normed(loader, model, coords_criterion, node_class_criterion, optimizer, epoch, device, exp_dict, return_preds_targs=False, binned_coords=False):
    coords_losses = []
    node_class_losses = []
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

    total_true_positives = 0
    total_total_positives = 0
    total_true_negatives = 0
    total_total_negatives = 0

    model.eval()
    targets = []
    preds = []
    lr = optimizer.param_groups[0]['lr']
    with torch.no_grad():
        for batch_idx, (coords, coords_extended, normalized_coords_extended, coords_extended_mean, coords_extended_global_std, node_class, neighbor_inds, composition, cif_id) in enumerate(loader):
            # print('BATCH IDX: {}'.format(batch_idx))

            coords_extended = coords_extended.to(device)
            normalized_coords_extended = normalized_coords_extended.to(device)
            coords_extended_mean = coords_extended_mean.to(device)
            coords_extended_global_std = coords_extended_global_std.to(device)
            node_class = node_class.to(device)

            normalized_coords_extended_recon, node_class_pred, mu, logvar = model(normalized_coords_extended, neighbor_inds)

            normalized_coords_extended_recon_real, normalized_coords_extended_recon_fake = split_nodes(normalized_coords_extended_recon, node_class)
            normalized_coords_extended_real, normalized_coords_extended_fake = split_nodes(normalized_coords_extended, node_class)

            a1 = exp_dict['Alpha1']
            beta = exp_dict['Beta']
            a2 = 1-a1
            coords_loss_real = coords_criterion(normalized_coords_extended_recon_real, normalized_coords_extended_real)
            coords_loss_fake = coords_criterion(normalized_coords_extended_recon_fake, normalized_coords_extended_fake)
            coords_loss = a1 * coords_loss_real + a2 * coords_loss_fake
            node_class_loss = node_class_criterion(node_class_pred, node_class)
            kl_div_loss = beta * -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = coords_loss+node_class_loss+kl_div_loss
            
            coords_extended_global_std = coords_extended_global_std.unsqueeze(1)
            coords_extended_mean = coords_extended_mean.unsqueeze(1)
            coords_extended_recon = normalized_coords_extended_recon * coords_extended_global_std + coords_extended_mean
            coords_extended_recon_real, coords_extended_recon_fake = split_nodes(coords_extended_recon, node_class)
            coords_extended_real, coords_extended_fake = split_nodes(coords_extended, node_class)

            (coords_mae, coords_mae_perc, 
            coords_zeros_mae, coords_mae_perc_zeros, 
            coords_non_zeros_mae, coords_non_zeros_mae_perc) = mae_perc_fn(coords_extended_recon, coords_extended)

            (coords_mae_real, coords_mae_perc_real, 
            coords_zeros_mae_real, coords_mae_perc_zeros_real, 
            coords_non_zeros_mae_real, coords_non_zeros_mae_perc_real) = mae_perc_fn(coords_extended_recon_real, coords_extended_real)

            num_correct, numel, true_positives, total_positives, true_negatives, total_negatives = classification_rate_onehot(node_class_pred, node_class)
            total_true_positives += true_positives
            total_total_positives += total_positives
            total_true_negatives += true_negatives
            total_total_negatives += total_negatives
            
            coords_losses.append(coords_loss.item())
            kl_div_losses.append(kl_div_loss.item())
            node_class_losses.append(node_class_loss.item())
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

            targets.append(coords_extended)
            preds.append(coords_extended_recon)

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

        tpr = round(total_true_positives/total_total_positives, 4)
        tnr = round(total_true_negatives/total_total_negatives, 4)

        coords_losses = round(torch.mean(torch.tensor(coords_losses)).item(), 4)
        node_class_losses = round(torch.mean(torch.tensor(node_class_losses)).item(), 4)
        kl_div_losses = round(torch.mean(torch.tensor(kl_div_losses)).item(), 4)
        losses = round(torch.mean(torch.tensor(losses)).item(), 4)
        
        all_losses = (losses, coords_losses, node_class_losses, kl_div_losses)
        all_results = (coords_maes, coords_mae_percs, coords_zeros_maes, coords_mae_perc_zeross, coords_non_zeros_maes, coords_non_zeros_mae_percs, tpr, tnr)
        all_results_real = (coords_maes_real, coords_mae_percs_real, coords_zeros_maes_real, coords_mae_perc_zeross_real, coords_non_zeros_maes_real, coords_non_zeros_mae_percs_real)
        # targets = torch.stack(targets, dim=0)
        # preds = torch.stack(preds, dim=0)
        # coords_losses, coords_maes, kl_div_losses = None, None, None
        print('TEST - Epoch: {}, LR: {}, Loss: {}, Coords Loss: {}, Coords MAE: {}, Real Coords MAE: {}, KL Div Loss: {}, Node Class Loss: {}, TPR: {} ({}/{}), TNR: {} ({}/{})'
                .format(epoch, lr, losses, coords_losses, coords_maes, coords_maes_real, kl_div_losses, node_class_losses, tpr, total_true_positives, total_total_positives, tnr, total_true_negatives, total_total_negatives))
        print("mu mean:", mu.mean().item(), "mu std:", mu.std().item())
        print("logvar mean:", logvar.mean().item(), "logvar std:", logvar.std().item())
        # print('TRAIN - Epoch: {}, LR: {}, Loss: {}, Coords Loss: {}, Coords MAE: {}, KL Div Loss: {}'.format(epoch, lr, losses, coords_losses, coords_maes, kl_div_losses))

    if return_preds_targs:
        return all_losses, all_results, targets, preds
    return all_losses, all_results, all_results_real