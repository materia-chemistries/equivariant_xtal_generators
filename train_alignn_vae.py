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
from utils import distance_matrix_loss, mae_perc_fn, classification_rate_onehot, plot_and_save_results_graphs, plot_distance_ratios
from data_utils import StandardScalerTorch, get_unscaled_lattice_params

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
                        "atoms": {"bce": nn.BCELoss(), "ce": nn.CrossEntropyLoss()},
                        "node class": {"bce": nn.BCELoss()},
                        "lattice": {"mse": nn.MSELoss(reduction="mean"), "mae": nn.L1Loss(reduction="mean"), 
                                "huber": nn.HuberLoss(reduction="mean")}}
    coords_criterion = criterion_dict['coords'][config.coords_loss]
    atoms_criterion = criterion_dict['atoms'][config.atoms_loss]
    node_class_criterion = criterion_dict['node class'][config.node_class_loss]
    lattice_criterion = criterion_dict['lattice'][config.lattice_loss]

    scaler = StandardScalerTorch()
    scaler_path = "/home/jupyter/equivariant_gnns/graph_objects/niggli_dgl_graphs_with_pbcs/lattice_scaler.pt"
    scaler.load_state_dict(torch.load(scaler_path, map_location=device, weights_only=True))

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
        'Node Class Loss': {'Train': [], 'Test': []},
        'Node Class TPR': {'Train': [], 'Test': []},
        'Node Class TNR': {'Train': [], 'Test': []},
        'Lattice Loss': {'Train': [], 'Test': []},
        'Lattice Lengths % MAE': {'Train': [], 'Test': []},
        'Lattice Angles % MAE': {'Train': [], 'Test': []},
        'KL Div Loss': {'Train': [], 'Test': []},
        'Total Loss': {'Train': [], 'Test': []}
    }

    ######## OPTIMIZATION LOOP ########
    for epoch in range(config.num_epochs):
        t = time.time()

        # train
        all_losses_train, all_results_train, all_results_real_train, r = train_loop_ealignn_vae(config, train_loader, model, coords_criterion, atoms_criterion, node_class_criterion, lattice_criterion, optimizer, epoch, device, lattice_scaler=scaler, return_preds_targs=config.return_preds_targs)
        losses_train, coords_losses_train, node_class_losses_train, node_class_losses_train, lattice_losses_train, kl_div_losses_train = all_losses_train
        coords_mae_train, coords_mae_perc_train, coords_zeros_mae_train, coords_mae_perc_zeros_train, coords_non_zeros_mae_train, coords_non_zeros_mae_perc_train, correct_rate_node_class, tpr_node_class_train, tnr_adj_matx_train, lattice_lengths_mae_train, lattice_angles_mae_train, lattice_lengths_mae_perc_train, lattice_angles_mae_perc_train = all_results_train
        coords_mae_real_train, coords_mae_perc_real_train, coords_zeros_mae_real_train, coords_mae_perc_zeros_real_train, coords_non_zeros_mae_real_train, coords_non_zeros_mae_perc_real_train = all_results_real_train

        # test
        all_losses_test, all_results_test, all_results_real_test = test_loop_ealignn_vae(config, val_loader, model, coords_criterion, atoms_criterion, node_class_criterion, lattice_criterion, optimizer, epoch, device, lattice_scaler=scaler, return_preds_targs=config.return_preds_targs)
        losses_test, coords_losses_test, node_class_losses_test, node_class_losses_test, lattice_losses_test, kl_div_losses_test = all_losses_test
        coords_mae_test, coords_mae_perc_test, coords_zeros_mae_test, coords_mae_perc_zeros_test, coords_non_zeros_mae_test, coords_non_zeros_mae_perc_test, correct_rate_node_class, tpr_node_class_test, tnr_adj_matx_test, lattice_lengths_mae_test, lattice_angles_mae_test, lattice_lengths_mae_perc_test, lattice_angles_mae_perc_test = all_results_test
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
        results_dict['Node Class Loss']['Train'].append(node_class_losses_train)
        results_dict['Node Class Loss']['Test'].append(node_class_losses_test)
        results_dict['Node Class TPR']['Train'].append(tpr_node_class_train)
        results_dict['Node Class TPR']['Test'].append(tpr_node_class_test)
        results_dict['Node Class TNR']['Train'].append(tnr_adj_matx_train)
        results_dict['Node Class TNR']['Test'].append(tnr_adj_matx_test)
        results_dict['Lattice Loss']['Train'].append(lattice_losses_train)
        results_dict['Lattice Loss']['Test'].append(lattice_losses_test)
        results_dict['Lattice Lengths % MAE']['Train'].append(lattice_lengths_mae_perc_train)
        results_dict['Lattice Lengths % MAE']['Test'].append(lattice_lengths_mae_perc_test)
        results_dict['Lattice Angles % MAE']['Train'].append(lattice_angles_mae_perc_train)
        results_dict['Lattice Angles % MAE']['Test'].append(lattice_angles_mae_perc_test)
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

    return r

def train_loop_ealignn_vae(config, loader, model, coords_criterion, atoms_criterion, node_class_criterion, lattice_criterion, optimizer, epoch, device, lattice_scaler=None, return_preds_targs=False):
    coords_losses = []
    atoms_losses = []
    node_class_losses = []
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

    lattice_lengths_maes = []
    lattice_lengths_mae_percs = []
    lattice_angles_maes = []
    lattice_angles_mae_percs = []

    total_correct_atoms = 0
    total_numel_atoms = 0

    total_true_positives_node_class = 0
    total_total_positives_node_class = 0
    total_true_negatives_node_class = 0
    total_total_negatives_node_class = 0

    model.train()
    targets = []
    preds = []
    lr = optimizer.param_groups[0]['lr']
    for batch_idx, (g, lg, lattice, lattice_params, composition, cif_id, targets) in enumerate(loader):
        # print('BATCH IDX: {}'.format(batch_idx))

        optimizer.zero_grad()
        # print('checking model weights before forward')
        # check_weights(model)

        g, lg, lattice, lattice_params = g.to(device), lg.to(device), lattice.to(device).float(), lattice_params.to(device).float()

        atoms_recon_logits, frac_coords_recon, real_atoms_probs, lattice_params_pred, x_mu, x_logvar, coords_mu, coords_logvar, r = model(g, lg, lattice)
        # print('checking model weights after forward')
        # check_weights(model)

        # print("atoms_recon_logits range:", atoms_recon_logits.min().item(), atoms_recon_logits.max().item())
        # print("atoms_recon_logits dtype:", atoms_recon_logits.dtype)
        # print("frac_coords_recon range:", frac_coords_recon.min().item(), frac_coords_recon.max().item())
        # print("frac_coords_recon dtype:", frac_coords_recon.dtype)
        # print("adj_pred range:", adj_pred.min().item(), adj_pred.max().item())
        # print("adj_pred dtype:", adj_pred.dtype)
        # print("lattice_params_pred range:", lattice_params_pred.min().item(), lattice_params_pred.max().item())
        # print("lattice_params_pred dtype:", lattice_params_pred.dtype)
        # print("mu range:", mu.min().item(), mu.max().item())
        # print("mu dtype:", mu.dtype)
        # print("logvar range:", logvar.min().item(), logvar.max().item())
        # print("logvar dtype:", logvar.dtype)

        atoms_recon_class = torch.argmax(F.softmax(atoms_recon_logits, dim=-1), dim=-1)
        atoms_loss = atoms_criterion(atoms_recon_logits, g.ndata['atomic_numbers'].long())

        lattice_loss = lattice_criterion(lattice_params_pred, lattice_params)
        lattice_lengths_pred, lattice_angles_pred, lattice_lengths, lattice_angles = get_unscaled_lattice_params(lattice_params_pred, lattice_params, lattice_scaler)

        (lattice_lengths_mae, lattice_lengths_mae_perc, _, _, _, _) = mae_perc_fn(lattice_lengths_pred, lattice_lengths)
        (lattice_angles_mae, lattice_angles_mae_perc, _, _, _, _) = mae_perc_fn(lattice_angles_pred, lattice_angles)

        node_class = g.ndata['node_class'].flatten()
        real_atoms_probs = real_atoms_probs.flatten()
        node_class_loss = node_class_criterion(real_atoms_probs, node_class)

        frac_coords_recon_real, frac_coords_recon_fake = split_nodes(frac_coords_recon, node_class)
        frac_coords_real, frac_coords_fake = split_nodes(g.ndata['frac_coords'].float(), node_class)
        coords_loss = coords_criterion(frac_coords_recon_real, frac_coords_real)

        kl_div_loss_x = config.beta * -0.5 * torch.sum(1 + x_logvar - x_mu.pow(2) - x_logvar.exp())
        kl_div_loss_coords = config.beta * -0.5 * torch.sum(1 + coords_logvar - coords_mu.pow(2) - coords_logvar.exp())
        kl_div_loss = kl_div_loss_x + kl_div_loss_coords
        
        loss = coords_loss+atoms_loss+node_class_loss+lattice_loss+kl_div_loss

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

        num_correct_atoms = torch.sum(atoms_recon_class==g.ndata['atomic_numbers'])
        numel_atoms = atoms_recon_class.numel()
        total_correct_atoms += num_correct_atoms
        total_numel_atoms += numel_atoms

        (num_correct_node_class, numel_node_class, 
            true_positives_node_class, total_positives_node_class,
            true_negatives_node_class, total_negatives_node_class) = classification_rate_onehot(real_atoms_probs, node_class)
        total_true_positives_node_class += true_positives_node_class
        total_total_positives_node_class += total_positives_node_class
        total_true_negatives_node_class += true_negatives_node_class
        total_total_negatives_node_class += total_negatives_node_class

        # print('coords_loss_real: {}'.format(coords_loss_real.item()))
        # print('coords_loss_fake: {}'.format(coords_loss_fake.item()))
        # print('kl_div_loss: {}'.format(kl_div_loss.item()))
        # print('node_class_loss: {}'.format(node_class_loss.item()))
        # print('node_class_loss: {}'.format(node_class_loss.item()))
        coords_losses.append(coords_loss.item())
        kl_div_losses.append(kl_div_loss.item())
        atoms_losses.append(atoms_loss.item())
        node_class_losses.append(node_class_loss.item())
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

        lattice_lengths_maes.append(lattice_lengths_mae)
        lattice_angles_maes.append(lattice_angles_mae)
        lattice_lengths_mae_percs.append(lattice_lengths_mae_perc)
        lattice_angles_mae_percs.append(lattice_angles_mae_perc)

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

    lattice_lengths_maes = round(torch.mean(torch.tensor(lattice_lengths_maes)).item(), 4)
    lattice_angles_maes = round(torch.mean(torch.tensor(lattice_angles_maes)).item(), 4)
    lattice_lengths_mae_percs = round(torch.mean(torch.tensor(lattice_lengths_mae_percs)).item(), 4)
    lattice_angles_mae_percs = round(torch.mean(torch.tensor(lattice_angles_mae_percs)).item(), 4)

    correct_rate_atoms = round((total_correct_atoms/total_numel_atoms).item(), 4)
    avg_num_correct_atoms = round((total_correct_atoms/len(loader.sampler)).item(), 1)
    avg_num_atoms = round(total_numel_atoms/len(loader.sampler), 1)

    tpr_node_class = round(total_true_positives_node_class/total_total_positives_node_class, 4)
    tnr_node_class = round(total_true_negatives_node_class/total_total_negatives_node_class, 4)
    avg_num_tp_nodes = round(total_true_positives_node_class/len(loader.sampler), 1)
    avg_num_p_nodes = round(total_total_positives_node_class/len(loader.sampler), 1)
    avg_num_tn_nodes = round(total_true_negatives_node_class/len(loader.sampler), 1)
    avg_num_n_nodes = round(total_total_negatives_node_class/len(loader.sampler), 1)

    coords_losses = round(torch.mean(torch.tensor(coords_losses)).item(), 4)
    atoms_losses = round(torch.mean(torch.tensor(atoms_losses)).item(), 4)
    node_class_losses = round(torch.mean(torch.tensor(node_class_losses)).item(), 4)
    lattice_losses = round(torch.mean(torch.tensor(lattice_losses)).item(), 4)
    kl_div_losses = round(torch.mean(torch.tensor(kl_div_losses)).item(), 4)
    losses = round(torch.mean(torch.tensor(losses)).item(), 4)
    
    all_losses = (losses, coords_losses, node_class_losses, node_class_losses, lattice_losses, kl_div_losses)
    all_results = (coords_maes, coords_mae_percs, coords_zeros_maes, coords_mae_perc_zeross, coords_non_zeros_maes, coords_non_zeros_mae_percs, 
        correct_rate_atoms, tpr_node_class, tnr_node_class, lattice_lengths_maes, lattice_angles_maes, lattice_lengths_mae_percs, lattice_angles_mae_percs)
    all_results_real = (coords_maes_real, coords_mae_percs_real, coords_zeros_maes_real, coords_mae_perc_zeross_real, coords_non_zeros_maes_real, coords_non_zeros_mae_percs_real)

    print('TRAIN - Epoch: {}, LR: {}'.format(epoch, lr))
    print('Loss: {}, Coords Loss: {}, KL Div Loss: {}, Atoms Loss: {}, Node Class Loss: {}, Lattice Loss: {}'.format(losses, coords_losses, kl_div_losses, atoms_losses, node_class_losses, lattice_losses))
    print('Coords MAE: {}, Real Coords MAE: {}, Real Non-Zero Coords % MAE: {}'.format(coords_maes, coords_maes_real, coords_non_zeros_mae_percs_real))
    print('Atoms Pred Rate: {} ({}/{})'.format(correct_rate_atoms, avg_num_correct_atoms, avg_num_atoms))
    print('Node Class TPR: {} ({}/{}), Node Class TNR: {} ({}/{})'.format(tpr_node_class, avg_num_tp_nodes, avg_num_p_nodes, tnr_node_class, avg_num_tn_nodes, avg_num_n_nodes))
    print('Lattice Lengths MAE: {}, Lattice Lengths % MAE: {}, Lattice Angles MAE: {}, Lattice Angles % MAE: {}'.format(lattice_lengths_maes, lattice_lengths_mae_percs, lattice_angles_maes, lattice_angles_mae_percs))
    print("x_mu mean:", x_mu.mean().item(), "x_mu std:", x_mu.std().item())
    print("x_logvar mean:", x_logvar.mean().item(), "x_logvar std:", x_logvar.std().item())
    print("coords_mu mean:", coords_mu.mean().item(), "coords_mu std:", coords_mu.std().item())
    print("coords_logvar mean:", coords_logvar.mean().item(), "coords_logvar std:", coords_logvar.std().item())
    print('')

    # real_coords_dists_ratios, real_embedding_dists_ratios, diff = plot_distance_ratios(g, coords_mu)

    return all_losses, all_results, all_results_real, r

def test_loop_ealignn_vae(config, loader, model, coords_criterion, atoms_criterion, node_class_criterion, lattice_criterion, optimizer, epoch, device, lattice_scaler=None, return_preds_targs=False):
    coords_losses = []
    atoms_losses = []
    node_class_losses = []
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

    lattice_lengths_maes = []
    lattice_lengths_mae_percs = []
    lattice_angles_maes = []
    lattice_angles_mae_percs = []

    total_correct_atoms = 0
    total_numel_atoms = 0

    total_true_positives_node_class = 0
    total_total_positives_node_class = 0
    total_true_negatives_node_class = 0
    total_total_negatives_node_class = 0

    model.eval()
    targets = []
    preds = []
    lr = optimizer.param_groups[0]['lr']
    with torch.no_grad():
        for batch_idx, (g, lg, lattice, lattice_params, composition, cif_id, targets) in enumerate(loader):

            g, lg, lattice, lattice_params = g.to(device), lg.to(device), lattice.to(device).float(), lattice_params.to(device).float()

            atoms_recon_logits, frac_coords_recon, real_atoms_probs, lattice_params_pred, x_mu, x_logvar, coords_mu, coords_logvar, r = model(g, lg, lattice)

            atoms_recon_class = torch.argmax(F.softmax(atoms_recon_logits, dim=-1), dim=-1)
            atoms_loss = atoms_criterion(atoms_recon_logits, g.ndata['atomic_numbers'].long())

            lattice_loss = lattice_criterion(lattice_params_pred, lattice_params)
            lattice_lengths_pred, lattice_angles_pred, lattice_lengths, lattice_angles = get_unscaled_lattice_params(lattice_params_pred, lattice_params, lattice_scaler)

            (lattice_lengths_mae, lattice_lengths_mae_perc, _, _, _, _) = mae_perc_fn(lattice_lengths_pred, lattice_lengths)
            (lattice_angles_mae, lattice_angles_mae_perc, _, _, _, _) = mae_perc_fn(lattice_angles_pred, lattice_angles)

            node_class = g.ndata['node_class'].flatten()
            real_atoms_probs = real_atoms_probs.flatten()
            node_class_loss = node_class_criterion(real_atoms_probs, node_class)

            frac_coords_recon_real, frac_coords_recon_fake = split_nodes(frac_coords_recon, node_class)
            frac_coords_real, frac_coords_fake = split_nodes(g.ndata['frac_coords'].float(), node_class)
            coords_loss = coords_criterion(frac_coords_recon_real, frac_coords_real)

            kl_div_loss_x = config.beta * -0.5 * torch.sum(1 + x_logvar - x_mu.pow(2) - x_logvar.exp())
            kl_div_loss_coords = config.beta * -0.5 * torch.sum(1 + coords_logvar - coords_mu.pow(2) - coords_logvar.exp())
            kl_div_loss = kl_div_loss_x + kl_div_loss_coords
            
            loss = coords_loss+atoms_loss+node_class_loss+lattice_loss+kl_div_loss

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

            num_correct_atoms = torch.sum(atoms_recon_class==g.ndata['atomic_numbers'])
            numel_atoms = atoms_recon_class.numel()
            total_correct_atoms += num_correct_atoms
            total_numel_atoms += numel_atoms

            (num_correct_node_class, numel_node_class, 
                true_positives_node_class, total_positives_node_class,
                true_negatives_node_class, total_negatives_node_class) = classification_rate_onehot(real_atoms_probs.flatten(), node_class.flatten())
            total_true_positives_node_class += true_positives_node_class
            total_total_positives_node_class += total_positives_node_class
            total_true_negatives_node_class += true_negatives_node_class
            total_total_negatives_node_class += total_negatives_node_class

            coords_losses.append(coords_loss.item())
            kl_div_losses.append(kl_div_loss.item())
            atoms_losses.append(atoms_loss.item())
            node_class_losses.append(node_class_loss.item())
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

            lattice_lengths_maes.append(lattice_lengths_mae)
            lattice_angles_maes.append(lattice_angles_mae)
            lattice_lengths_mae_percs.append(lattice_lengths_mae_perc)
            lattice_angles_mae_percs.append(lattice_angles_mae_perc)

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

        lattice_lengths_maes = round(torch.mean(torch.tensor(lattice_lengths_maes)).item(), 4)
        lattice_angles_maes = round(torch.mean(torch.tensor(lattice_angles_maes)).item(), 4)
        lattice_lengths_mae_percs = round(torch.mean(torch.tensor(lattice_lengths_mae_percs)).item(), 4)
        lattice_angles_mae_percs = round(torch.mean(torch.tensor(lattice_angles_mae_percs)).item(), 4)

        correct_rate_atoms = round((total_correct_atoms/total_numel_atoms).item(), 4)
        avg_num_correct_atoms = round((total_correct_atoms/len(loader.sampler)).item(), 1)
        avg_num_atoms = round(total_numel_atoms/len(loader.sampler), 1)

        tpr_node_class = round(total_true_positives_node_class/total_total_positives_node_class, 4)
        tnr_node_class = round(total_true_negatives_node_class/total_total_negatives_node_class, 4)
        avg_num_tp_nodes = round(total_true_positives_node_class/len(loader.sampler), 1)
        avg_num_p_nodes = round(total_total_positives_node_class/len(loader.sampler), 1)
        avg_num_tn_nodes = round(total_true_negatives_node_class/len(loader.sampler), 1)
        avg_num_n_nodes = round(total_total_negatives_node_class/len(loader.sampler), 1)

        coords_losses = round(torch.mean(torch.tensor(coords_losses)).item(), 4)
        atoms_losses = round(torch.mean(torch.tensor(atoms_losses)).item(), 4)
        node_class_losses = round(torch.mean(torch.tensor(node_class_losses)).item(), 4)
        lattice_losses = round(torch.mean(torch.tensor(lattice_losses)).item(), 4)
        kl_div_losses = round(torch.mean(torch.tensor(kl_div_losses)).item(), 4)
        losses = round(torch.mean(torch.tensor(losses)).item(), 4)
        
        all_losses = (losses, coords_losses, node_class_losses, node_class_losses, lattice_losses, kl_div_losses)
        all_results = (coords_maes, coords_mae_percs, coords_zeros_maes, coords_mae_perc_zeross, coords_non_zeros_maes, coords_non_zeros_mae_percs, 
            correct_rate_atoms, tpr_node_class, tnr_node_class, lattice_lengths_maes, lattice_angles_maes, lattice_lengths_mae_percs, lattice_angles_mae_percs)
        all_results_real = (coords_maes_real, coords_mae_percs_real, coords_zeros_maes_real, coords_mae_perc_zeross_real, coords_non_zeros_maes_real, coords_non_zeros_mae_percs_real)

        print('TEST - Epoch: {}, LR: {}'.format(epoch, lr))
        print('Loss: {}, Coords Loss: {}, KL Div Loss: {}, Atoms Loss: {}, Node Class Loss: {}, Lattice Loss: {}'.format(losses, coords_losses, kl_div_losses, atoms_losses, node_class_losses, lattice_losses))
        print('Coords MAE: {}, Real Coords MAE: {}, Real Non-Zero Coords % MAE: {}'.format(coords_maes, coords_maes_real, coords_non_zeros_mae_percs_real))
        print('Atoms Pred Rate: {} ({}/{})'.format(correct_rate_atoms, avg_num_correct_atoms, avg_num_atoms))
        print('Node Class TPR: {} ({}/{}), Node Class TNR: {} ({}/{})'.format(tpr_node_class, avg_num_tp_nodes, avg_num_p_nodes, tnr_node_class, avg_num_tn_nodes, avg_num_n_nodes))
        print('Lattice Lengths MAE: {}, Lattice Lengths % MAE: {}, Lattice Angles MAE: {}, Lattice Angles % MAE: {}'.format(lattice_lengths_maes, lattice_lengths_mae_percs, lattice_angles_maes, lattice_angles_mae_percs))
        print("x_mu mean:", x_mu.mean().item(), "x_mu std:", x_mu.std().item())
        print("x_logvar mean:", x_logvar.mean().item(), "x_logvar std:", x_logvar.std().item())
        print("coords_mu mean:", coords_mu.mean().item(), "coords_mu std:", coords_mu.std().item())
        print("coords_logvar mean:", coords_logvar.mean().item(), "coords_logvar std:", coords_logvar.std().item())
        print('')

        return all_losses, all_results, all_results_real