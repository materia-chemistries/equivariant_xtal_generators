import torch
from torch import nn
import torch.nn.functional as F
import pickle as pk
import numpy as np
import time
import os
import json
from functools import partial
from model_utils import init_weights, split_nodes, check_weights, check_gradients, periodic_mse_loss
from graphs import get_batched_graph_adj
from utils import distance_matrix_loss, mae_perc_fn, classification_rate_onehot, plot_and_save_results_graphs

def train_test_ealignn_vae(model, train_loader, val_loader, config, save_dir = None):
    """
    Trains and tests EGVAE using fractional coordinates.
    Saves prediction accuracy for atomic composition and coordinates by epoch in line graphs.
    """
    filepath = os.path.dirname(os.path.abspath(__file__))
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    device = torch.device("cuda")
    model.to(device)
    model.encoder.apply(partial(init_weights, init_type=config.encoder_weight_init))
    model.decoder.apply(partial(init_weights, init_type=config.decoder_weight_init))

    ######## LOSS, OPTIMIZER, SCHEDULER ########
    criterion_dict = {"coords": {"mse": nn.MSELoss(reduction="mean"), "mae": nn.L1Loss(reduction="mean"), 
                                "huber": nn.HuberLoss(reduction="mean"), "interatomic distance": distance_matrix_loss,
                                "periodic mse": periodic_mse_loss},
                        "nodes": {"bce": nn.BCELoss(), "ce": nn.CrossEntropyLoss()},
                        "adjacency matrix": {"bce": F.binary_cross_entropy},
                        "lattice": {"mse": nn.MSELoss(reduction="mean"), "mae": nn.L1Loss(reduction="mean"), 
                                "huber": nn.HuberLoss(reduction="mean")}}
    coords_criterion = criterion_dict['coords'][config.coords_loss]
    node_class_criterion = criterion_dict['nodes'][config.node_class_loss]
    adj_matx_criterion = criterion_dict['adjacency matrix'][config.adj_matx_loss]
    lattice_criterion = criterion_dict['lattice'][config.lattice_loss]

    params = model.parameters()
    model_total_params = sum(p.numel() for p in model.parameters())
    config.num_model_params = model_total_params
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    print(f"Number of parameters: {model_total_params}")

    config.num_train_instances=len(train_loader.sampler)
    config.num_val_instances=len(val_loader.sampler)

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
        'Atoms Class Loss': {'Train': [], 'Test': []},
        'Atoms Pred Rate': {'Train': [], 'Test': []},
        'Adjacency Matrix Loss': {'Train': [], 'Test': []},
        'Adjacency Matrix TPR': {'Train': [], 'Test': []},
        'Adjacency Matrix TNR': {'Train': [], 'Test': []},
        'Lattice Loss': {'Train': [], 'Test': []},
        'KL Div Loss': {'Train': [], 'Test': []},
        'Total Loss': {'Train': [], 'Test': []}
    }

    ######## OPTIMIZATION LOOP ########
    for epoch in range(config.num_epochs):
        t = time.time()

        # train
        all_losses_train, all_results_train, all_results_real_train = train_loop_ealignn_vae(config, train_loader, model, coords_criterion, node_class_criterion, adj_matx_criterion, lattice_criterion, optimizer, epoch, device, return_preds_targs=config.return_preds_targs)
        losses_train, coords_losses_train, node_class_losses_train, adj_matx_losses_train, lattice_losses_train, kl_div_losses_train = all_losses_train
        coords_mae_train, coords_mae_perc_train, coords_zeros_mae_train, coords_mae_perc_zeros_train, coords_non_zeros_mae_train, coords_non_zeros_mae_perc_train, correct_rate_node_class, tpr_adj_matx_train, tnr_adj_matx_train = all_results_train
        coords_mae_real_train, coords_mae_perc_real_train, coords_zeros_mae_real_train, coords_mae_perc_zeros_real_train, coords_non_zeros_mae_real_train, coords_non_zeros_mae_perc_real_train = all_results_real_train

        # test
        all_losses_test, all_results_test, all_results_real_test = test_loop_ealignn_vae(config, val_loader, model, coords_criterion, node_class_criterion, adj_matx_criterion, lattice_criterion, optimizer, epoch, device, return_preds_targs=config.return_preds_targs)
        losses_test, coords_losses_test, node_class_losses_test, adj_matx_losses_test, lattice_losses_test, kl_div_losses_test = all_losses_test
        coords_mae_test, coords_mae_perc_test, coords_zeros_mae_test, coords_mae_perc_zeros_test, coords_non_zeros_mae_test, coords_non_zeros_mae_perc_test, correct_rate_node_class, tpr_adj_matx_test, tnr_adj_matx_test = all_results_test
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
        results_dict['Atoms Class Loss']['Train'].append(node_class_losses_train)
        results_dict['Atoms Class Loss']['Test'].append(node_class_losses_test)
        results_dict['Atoms Pred Rate']['Train'].append(correct_rate_node_class)
        results_dict['Atoms Pred Rate']['Test'].append(correct_rate_node_class)
        results_dict['Adjacency Matrix Loss']['Train'].append(adj_matx_losses_train)
        results_dict['Adjacency Matrix Loss']['Test'].append(adj_matx_losses_test)
        results_dict['Adjacency Matrix TPR']['Train'].append(tpr_adj_matx_train)
        results_dict['Adjacency Matrix TPR']['Test'].append(tpr_adj_matx_test)
        results_dict['Adjacency Matrix TNR']['Train'].append(tnr_adj_matx_train)
        results_dict['Adjacency Matrix TNR']['Test'].append(tnr_adj_matx_test)
        results_dict['Lattice Loss']['Train'].append(lattice_losses_train)
        results_dict['Lattice Loss']['Test'].append(lattice_losses_test)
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
        with open(os.path.join(full_save_dir, 'train_config.json'), "w") as json_file:
            json.dump(config, json_file, indent=4)

def train_loop_ealignn_vae(config, loader, model, coords_criterion, node_class_criterion, adj_matx_criterion, lattice_criterion, optimizer, epoch, device, return_preds_targs=False):
    coords_losses = []
    node_class_losses = []
    adj_matx_losses = []
    kl_div_losses = []
    lattice_losses = []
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

    total_correct_node_class = 0
    total_numel_node_class = 0

    total_true_positives_adj_matx = 0
    total_total_positives_adj_matx = 0
    total_true_negatives_adj_matx = 0
    total_total_negatives_adj_matx = 0

    model.train()
    targets = []
    preds = []
    lr = optimizer.param_groups[0]['lr']
    for batch_idx, (g, lg, lattice, composition, cif_id, targets) in enumerate(loader):
        # print('BATCH IDX: {}'.format(batch_idx))

        optimizer.zero_grad()
        # print('checking model weights before forward')
        # check_weights(model)

        g, lg, lattice = g.to(device), lg.to(device), lattice.to(device).float()

        atoms_recon_logits, frac_coords_recon, adj_pred, lattice_pred, mu, logvar = model(g, lg, lattice)
        # print('checking model weights after forward')
        # check_weights(model)

        # print("atoms_recon_logits range:", atoms_recon_logits.min().item(), atoms_recon_logits.max().item())
        # print("atoms_recon_logits dtype:", atoms_recon_logits.dtype)
        # print("frac_coords_recon range:", frac_coords_recon.min().item(), frac_coords_recon.max().item())
        # print("frac_coords_recon dtype:", frac_coords_recon.dtype)
        # print("adj_pred range:", adj_pred.min().item(), adj_pred.max().item())
        # print("adj_pred dtype:", adj_pred.dtype)
        # print("lattice_pred range:", lattice_pred.min().item(), lattice_pred.max().item())
        # print("lattice_pred dtype:", lattice_pred.dtype)
        # print("mu range:", mu.min().item(), mu.max().item())
        # print("mu dtype:", mu.dtype)
        # print("logvar range:", logvar.min().item(), logvar.max().item())
        # print("logvar dtype:", logvar.dtype)

        node_class = (g.ndata['atomic_numbers'] != 0).bool().to(device)
        atoms_recon_class = torch.argmax(F.softmax(atoms_recon_logits, dim=-1), dim=-1)
        node_class_loss = (node_class_criterion(atoms_recon_logits, g.ndata['atomic_numbers']))

        adj = get_batched_graph_adj(g).to(device)
        adj_loss_weight_matx = torch.ones_like(adj, dtype=torch.float)
        adj_loss_weight_matx[adj == 1] = config.gamma
        adj_matx_loss = adj_matx_criterion(adj_pred, adj, weight=adj_loss_weight_matx)

        lattice_loss = lattice_criterion(lattice_pred, lattice)

        frac_coords_recon_real, frac_coords_recon_fake = split_nodes(frac_coords_recon, node_class)
        frac_coords_real, frac_coords_fake = split_nodes(g.ndata['frac_coords'].float(), node_class)

        coords_loss_real = coords_criterion(frac_coords_recon_real, frac_coords_real)
        coords_loss_fake = coords_criterion(frac_coords_recon_fake, frac_coords_fake)
        coords_loss = 0.0*(float(config.alpha) * coords_loss_real + float(1-config.alpha) * coords_loss_fake)

        kl_div_loss = config.beta * -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        loss = coords_loss+node_class_loss+adj_matx_loss+lattice_loss+kl_div_loss

        cart_coords_recon = torch.bmm(frac_coords_recon.contiguous().view(config.batch_size, -1, 3).float(), lattice)
        cart_coords = torch.bmm(g.ndata['frac_coords'].contiguous().view(config.batch_size, -1, 3).float(), lattice)
        cart_coords_recon_real, cart_coords_recon_fake = split_nodes(cart_coords_recon, node_class)
        cart_coords_real, cart_coords_fake = split_nodes(cart_coords, node_class)

        (coords_mae, coords_mae_perc, 
        coords_zeros_mae, coords_mae_perc_zeros, 
        coords_non_zeros_mae, coords_non_zeros_mae_perc) = mae_perc_fn(cart_coords_recon, cart_coords)

        (coords_mae_real, coords_mae_perc_real, 
        coords_zeros_mae_real, coords_mae_perc_zeros_real, 
        coords_non_zeros_mae_real, coords_non_zeros_mae_perc_real) = mae_perc_fn(cart_coords_recon_real, cart_coords_real)

        num_correct_node_class = torch.sum(atoms_recon_class==g.ndata['atomic_numbers'])
        numel_node_class = atoms_recon_class.numel()
        total_correct_node_class += num_correct_node_class
        total_numel_node_class += numel_node_class

        (num_correct_adj_matx, numel_adj_matx, 
            true_positives_adj_matx, total_positives_adj_matx, 
            true_negatives_adj_matx, total_negatives_adj_matx) = classification_rate_onehot(adj_pred, adj)
        total_true_positives_adj_matx += true_positives_adj_matx
        total_total_positives_adj_matx += total_positives_adj_matx
        total_true_negatives_adj_matx += true_negatives_adj_matx
        total_total_negatives_adj_matx += total_negatives_adj_matx    

        # print('coords_loss_real: {}'.format(coords_loss_real.item()))
        # print('coords_loss_fake: {}'.format(coords_loss_fake.item()))
        # print('kl_div_loss: {}'.format(kl_div_loss.item()))
        # print('adj_matx_loss: {}'.format(adj_matx_loss.item()))
        # print('node_class_loss: {}'.format(node_class_loss.item()))
        coords_losses.append(coords_loss.item())
        kl_div_losses.append(kl_div_loss.item())
        node_class_losses.append(node_class_loss.item())
        adj_matx_losses.append(adj_matx_loss.item())
        lattice_losses.append(lattice_loss.item())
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

    correct_rate_node_class = round((total_correct_node_class/total_numel_node_class).item(), 4)
    avg_num_correct_nodes = round((total_correct_node_class/len(loader.sampler)).item(), 1)
    avg_num_nodes = round(total_numel_node_class/len(loader.sampler), 1)

    tpr_adj_matx = round(total_true_positives_adj_matx/total_total_positives_adj_matx, 4)
    tnr_adj_matx = round(total_true_negatives_adj_matx/total_total_negatives_adj_matx, 4)
    avg_num_tp_adj = round(total_true_positives_adj_matx/len(loader.sampler), 1)
    avg_num_p_adj = round(total_total_positives_adj_matx/len(loader.sampler), 1)
    avg_num_tn_adj = round(total_true_negatives_adj_matx/len(loader.sampler), 1)
    avg_num_n_adj = round(total_total_negatives_adj_matx/len(loader.sampler), 1)

    coords_losses = round(torch.mean(torch.tensor(coords_losses)).item(), 4)
    node_class_losses = round(torch.mean(torch.tensor(node_class_losses)).item(), 4)
    adj_matx_losses = round(torch.mean(torch.tensor(adj_matx_losses)).item(), 4)
    lattice_losses = round(torch.mean(torch.tensor(lattice_losses)).item(), 4)
    kl_div_losses = round(torch.mean(torch.tensor(kl_div_losses)).item(), 4)
    losses = round(torch.mean(torch.tensor(losses)).item(), 4)
    
    all_losses = (losses, coords_losses, node_class_losses, adj_matx_losses, lattice_losses, kl_div_losses)
    all_results = (coords_maes, coords_mae_percs, coords_zeros_maes, coords_mae_perc_zeross, coords_non_zeros_maes, coords_non_zeros_mae_percs, 
        correct_rate_node_class, tpr_adj_matx, tnr_adj_matx)
    all_results_real = (coords_maes_real, coords_mae_percs_real, coords_zeros_maes_real, coords_mae_perc_zeross_real, coords_non_zeros_maes_real, coords_non_zeros_mae_percs_real)

    print('TRAIN - Epoch: {}, LR: {}'.format(epoch, lr))
    print('Loss: {}, Coords Loss: {}, KL Div Loss: {}, Node Class Loss: {}, Adj Matx Loss: {}, Lattice Loss: {}'.format(losses, coords_losses, kl_div_losses, node_class_losses, adj_matx_losses, lattice_losses))
    print('Coords MAE: {}, Real Coords MAE: {}, Real Non-Zero Coords % MAE: {}'.format(coords_maes, coords_maes_real, coords_non_zeros_mae_percs_real))
    print('Atoms Pred Rate: {} ({}/{})'.format(correct_rate_node_class, avg_num_correct_nodes, avg_num_nodes))
    print('Adj Matx TPR: {} ({}/{}), Adj Matx TNR: {} ({}/{})'.format(tpr_adj_matx, avg_num_tp_adj, avg_num_p_adj, tnr_adj_matx, avg_num_tn_adj, avg_num_n_adj))
    print("mu mean:", mu.mean().item(), "mu std:", mu.std().item())
    print("logvar mean:", logvar.mean().item(), "logvar std:", logvar.std().item())
    print('')

    return all_losses, all_results, all_results_real

def test_loop_ealignn_vae(config, loader, model, coords_criterion, node_class_criterion, adj_matx_criterion, lattice_criterion, optimizer, epoch, device, return_preds_targs=False):
    coords_losses = []
    node_class_losses = []
    adj_matx_losses = []
    kl_div_losses = []
    lattice_losses = []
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

    total_correct_node_class = 0
    total_numel_node_class = 0

    total_true_positives_adj_matx = 0
    total_total_positives_adj_matx = 0
    total_true_negatives_adj_matx = 0
    total_total_negatives_adj_matx = 0

    model.eval()
    targets = []
    preds = []
    lr = optimizer.param_groups[0]['lr']
    with torch.no_grad():
        for batch_idx, (g, lg, lattice, composition, cif_id, targets) in enumerate(loader):

            g, lg, lattice = g.to(device), lg.to(device), lattice.to(device).float()

            atoms_recon_logits, frac_coords_recon, adj_pred, lattice_pred, mu, logvar = model(g, lg, lattice)

            node_class = (g.ndata['atomic_numbers'] != 0).bool().to(device)
            atoms_recon_class = torch.argmax(F.softmax(atoms_recon_logits, dim=-1), dim=-1)
            node_class_loss = (node_class_criterion(atoms_recon_logits, g.ndata['atomic_numbers']))

            adj = get_batched_graph_adj(g).to(device)
            adj_loss_weight_matx = torch.ones_like(adj, dtype=torch.float)
            adj_loss_weight_matx[adj == 1] = config.gamma
            adj_matx_loss = adj_matx_criterion(adj_pred, adj, weight=adj_loss_weight_matx)

            lattice_loss = lattice_criterion(lattice_pred, lattice)

            frac_coords_recon_real, frac_coords_recon_fake = split_nodes(frac_coords_recon, node_class)
            frac_coords_real, frac_coords_fake = split_nodes(g.ndata['frac_coords'].float(), node_class)

            coords_loss_real = coords_criterion(frac_coords_recon_real, frac_coords_real)
            coords_loss_fake = coords_criterion(frac_coords_recon_fake, frac_coords_fake)
            coords_loss = 0.0*(float(config.alpha) * coords_loss_real + float(1-config.alpha) * coords_loss_fake)

            kl_div_loss = config.beta * -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            
            loss = coords_loss+node_class_loss+adj_matx_loss+lattice_loss+kl_div_loss

            cart_coords_recon = torch.bmm(frac_coords_recon.contiguous().view(config.batch_size, -1, 3).float(), lattice)
            cart_coords = torch.bmm(g.ndata['frac_coords'].contiguous().view(config.batch_size, -1, 3).float(), lattice)
            cart_coords_recon_real, cart_coords_recon_fake = split_nodes(cart_coords_recon, node_class)
            cart_coords_real, cart_coords_fake = split_nodes(cart_coords, node_class)

            (coords_mae, coords_mae_perc, 
            coords_zeros_mae, coords_mae_perc_zeros, 
            coords_non_zeros_mae, coords_non_zeros_mae_perc) = mae_perc_fn(cart_coords_recon, cart_coords)

            (coords_mae_real, coords_mae_perc_real, 
            coords_zeros_mae_real, coords_mae_perc_zeros_real, 
            coords_non_zeros_mae_real, coords_non_zeros_mae_perc_real) = mae_perc_fn(cart_coords_recon_real, cart_coords_real)

            num_correct_node_class = torch.sum(atoms_recon_class==g.ndata['atomic_numbers'])
            numel_node_class = atoms_recon_class.numel()
            total_correct_node_class += num_correct_node_class
            total_numel_node_class += numel_node_class

            (num_correct_adj_matx, numel_adj_matx, 
                true_positives_adj_matx, total_positives_adj_matx, 
                true_negatives_adj_matx, total_negatives_adj_matx) = classification_rate_onehot(adj_pred, adj)
            total_true_positives_adj_matx += true_positives_adj_matx
            total_total_positives_adj_matx += total_positives_adj_matx
            total_true_negatives_adj_matx += true_negatives_adj_matx
            total_total_negatives_adj_matx += total_negatives_adj_matx    

            coords_losses.append(coords_loss.item())
            kl_div_losses.append(kl_div_loss.item())
            node_class_losses.append(node_class_loss.item())
            adj_matx_losses.append(adj_matx_loss.item())
            lattice_losses.append(lattice_loss.item())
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

        correct_rate_node_class = round((total_correct_node_class/total_numel_node_class).item(), 4)
        avg_num_correct_nodes = round((total_correct_node_class/len(loader.sampler)).item(), 1)
        avg_num_nodes = round(total_numel_node_class/len(loader.sampler), 1)

        tpr_adj_matx = round(total_true_positives_adj_matx/total_total_positives_adj_matx, 4)
        tnr_adj_matx = round(total_true_negatives_adj_matx/total_total_negatives_adj_matx, 4)
        avg_num_tp_adj = round(total_true_positives_adj_matx/len(loader.sampler), 1)
        avg_num_p_adj = round(total_total_positives_adj_matx/len(loader.sampler), 1)
        avg_num_tn_adj = round(total_true_negatives_adj_matx/len(loader.sampler), 1)
        avg_num_n_adj = round(total_total_negatives_adj_matx/len(loader.sampler), 1)

        coords_losses = round(torch.mean(torch.tensor(coords_losses)).item(), 4)
        node_class_losses = round(torch.mean(torch.tensor(node_class_losses)).item(), 4)
        adj_matx_losses = round(torch.mean(torch.tensor(adj_matx_losses)).item(), 4)
        lattice_losses = round(torch.mean(torch.tensor(lattice_losses)).item(), 4)
        kl_div_losses = round(torch.mean(torch.tensor(kl_div_losses)).item(), 4)
        losses = round(torch.mean(torch.tensor(losses)).item(), 4)
        
        all_losses = (losses, coords_losses, node_class_losses, adj_matx_losses, lattice_losses, kl_div_losses)
        all_results = (coords_maes, coords_mae_percs, coords_zeros_maes, coords_mae_perc_zeross, coords_non_zeros_maes, coords_non_zeros_mae_percs, 
            correct_rate_node_class, tpr_adj_matx, tnr_adj_matx)
        all_results_real = (coords_maes_real, coords_mae_percs_real, coords_zeros_maes_real, coords_mae_perc_zeross_real, coords_non_zeros_maes_real, coords_non_zeros_mae_percs_real)

        print('TEST - Epoch: {}, LR: {}'.format(epoch, lr))
        print('Loss: {}, Coords Loss: {}, KL Div Loss: {}, Node Class Loss: {}, Adj Matx Loss: {}, Lattice Loss: {}'.format(losses, coords_losses, kl_div_losses, node_class_losses, adj_matx_losses, lattice_losses))
        print('Coords MAE: {}, Real Coords MAE: {}, Real Non-Zero Coords % MAE: {}'.format(coords_maes, coords_maes_real, coords_non_zeros_mae_percs_real))
        print('Atoms Pred Rate: {} ({}/{})'.format(correct_rate_node_class, avg_num_correct_nodes, avg_num_nodes))
        print('Adj Matx TPR: {} ({}/{}), Adj Matx TNR: {} ({}/{})'.format(tpr_adj_matx, avg_num_tp_adj, avg_num_p_adj, tnr_adj_matx, avg_num_tn_adj, avg_num_n_adj))
        print("mu mean:", mu.mean().item(), "mu std:", mu.std().item())
        print("logvar mean:", logvar.mean().item(), "logvar std:", logvar.std().item())
        print('')

        return all_losses, all_results, all_results_real