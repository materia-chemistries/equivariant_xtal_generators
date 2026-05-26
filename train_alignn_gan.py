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
from graphs import get_graphs_from_preds
from utils import distance_matrix_loss, mae_perc_fn, classification_rate_onehot, plot_and_save_results_graphs, plot_distance_ratios
from data_utils import StandardScalerTorch, get_unscaled_lattice_params
from model_utils import apply_spectral_norm #gradient_penalty
from graph_utils import detach_graph

def train_test_ealignn_wgan(gen, disc, train_loader, val_loader, config, save_dir = None):
    """
    Trains and tests EGVAE using fractional coordinates.
    Saves prediction accuracy for atomic composition and coordinates by epoch in line graphs.
    """
    filepath = os.path.dirname(os.path.abspath(__file__))

    # use only for error tracking
    # os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    device = torch.device("cuda")
    gen.to(device)
    apply_spectral_norm(disc)
    disc.to(device)

    ######## LOSS, OPTIMIZER, SCHEDULER ########
    scaler = StandardScalerTorch()
    scaler_path = "/home/jupyter/equivariant_gnns/graph_objects/niggli_dgl_graphs_with_pbcs/lattice_scaler.pt"
    scaler.load_state_dict(torch.load(scaler_path, map_location=device, weights_only=True))

    gen_params = gen.parameters()
    disc_params = disc.parameters()
    gen_total_params = sum(p.numel() for p in gen_params)
    disc_total_params = sum(p.numel() for p in disc_params)
    model_total_params = gen_total_params + disc_total_params
    print('Num Gen Params: {}, Num Disc Params: {}, Num Total Params: {}'.format(gen_total_params, disc_total_params, model_total_params))
    config.num_model_params = model_total_params
    # β₁ = memory of gradient direction
    # β₂ = memory of gradient magnitude
    beta1 = 0.0
    beta2 = 0.9

    opt_G = torch.optim.Adam(gen.parameters(), lr=config.learning_rate, betas=(beta1, beta2))
    opt_D = torch.optim.Adam(disc.parameters(), lr=config.learning_rate, betas=(beta1, beta2))

    config.num_train_instances=len(train_loader.sampler)
    config.num_val_instances=len(val_loader.sampler)

    ######## RESULTS AND EXPERIMENTAL DESCRIPTION ########
    results_dict = {
        'Disc Loss': {'Train': [], 'Test': []},
        'Gen Loss': {'Train': [], 'Test': []}
    }

    ######## OPTIMIZATION LOOP ########
    tau = config.tau_max
    tau_step = (config.tau_max-config.tau_min)/config.num_epochs
    for epoch in range(config.num_epochs):
        t = time.time()

        # train
        disc_losses_train, gen_losses_train = train_loop_ealignn_gan(config, train_loader, gen, disc, opt_G, opt_D, tau, epoch, device, lattice_scaler=scaler)

        # test
        disc_losses_test, gen_losses_test = test_loop_ealignn_gan(config, val_loader, gen, disc, tau, epoch, device, lattice_scaler=scaler)

        # store train and test results
        results_dict['Disc Loss']['Train'].append(disc_losses_train)
        results_dict['Disc Loss']['Test'].append(disc_losses_test)
        results_dict['Gen Loss']['Train'].append(gen_losses_train)
        results_dict['Gen Loss']['Test'].append(gen_losses_test)

        # update tau
        tau -= tau_step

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

def train_loop_ealignn_gan(config, loader, gen, disc, opt_G, opt_D, tau, epoch, device, lattice_scaler=None):
    D_losses = []
    G_losses = []
    gen_structs = []

    gen.train()
    disc.train()
    for batch_idx, (g, lg, lattice, lattice_params_scaled, composition, cif_id, targets) in enumerate(loader):
        g, lg, lattice, lattice_params_scaled = g.to(device), lg.to(device), lattice.to(device).float(), lattice_params_scaled.to(device).float()

        # ---------------- Critic step ----------------
        for disc_it in range(config.model.disc_iters):
            z = torch.randn((config.batch_size, config.model.latent_features)).to(device)
            g_fake, lg_fake, lattice_params_fake, target_comp, pred_comp = gen(z, tau)
            g_fake = detach_graph(g_fake); lg_fake = detach_graph(lg_fake)
            lattice_params_fake = lattice_params_fake.detach()
            lattice_params_scaled_fake = lattice_scaler.transform(lattice_params_fake)

            real_scores = disc(g, lg, lattice_params_scaled)                  # (B,)
            fake_scores = disc(g_fake, lg_fake, lattice_params_scaled_fake)   # (B,)

            # Hinge loss
            D_loss = F.relu(1 - real_scores).mean() + F.relu(1 + fake_scores).mean()

            opt_D.zero_grad()
            D_loss.backward()
            opt_D.step()

        D_losses.append(D_loss.item())

        # ---------------- Generator step ----------------
        z = torch.randn((config.batch_size, config.model.latent_features)).to(device)
        g_fake, lg_fake, lattice_params_fake, target_comp, pred_comp = gen(z, tau)
        lattice_params_scaled_fake = lattice_scaler.transform(lattice_params_fake)
        fake_scores = disc(g_fake, lg_fake, lattice_params_scaled_fake)

        G_loss = -fake_scores.mean() + F.mse_loss(target_comp, pred_comp)

        opt_G.zero_grad()
        G_loss.backward()
        opt_G.step()

        G_losses.append(G_loss.item())

    D_losses = round(torch.mean(torch.tensor(D_losses)).item(), 4)
    G_losses = round(torch.mean(torch.tensor(G_losses)).item(), 4)

    print('TRAIN - Epoch: {}, LR: {}, Disc Loss: {}, Gen Loss: {}'.format(epoch, opt_G.param_groups[0]['lr'], D_losses, G_losses))

    return D_losses, G_losses

def test_loop_ealignn_gan(config, loader, gen, disc, tau, epoch, device, lattice_scaler=None):
    D_losses = []
    G_losses = []
    gen_structs = []

    gen.eval()
    disc.eval()
    with torch.no_grad():
        for batch_idx, (g, lg, lattice, lattice_params_scaled, composition, cif_id, targets) in enumerate(loader):
            g, lg, lattice, lattice_params_scaled = g.to(device), lg.to(device), lattice.to(device).float(), lattice_params_scaled.to(device).float()

            # ---------------- Critic step ----------------
            z = torch.randn((config.batch_size, config.model.latent_features)).to(device)
            g_fake, lg_fake, lattice_params_fake, target_comp, pred_comp = gen(z, tau)
            lattice_params_scaled_fake = lattice_scaler.transform(lattice_params_fake)

            real_scores = disc(g, lg, lattice_params_scaled)                    # (B,)
            fake_scores = disc(g_fake, lg_fake, lattice_params_scaled_fake)   # (B,)

            # Basic WGAN loss
            D_loss = F.relu(1 - real_scores).mean() + F.relu(1 + fake_scores).mean()
            D_losses.append(D_loss.item())

            # ---------------- Generator step ----------------
            z = torch.randn((config.batch_size, config.model.latent_features)).to(device)
            g_fake, lg_fake, lattice_params_fake, target_comp, pred_comp = gen(z, tau)
            lattice_params_scaled_fake = lattice_scaler.transform(lattice_params_fake)
            fake_scores = disc(g_fake, lg_fake, lattice_params_scaled_fake)

            G_loss = -fake_scores.mean() + F.mse_loss(target_comp, pred_comp)
            G_losses.append(G_loss.item())

        D_losses = round(torch.mean(torch.tensor(D_losses)).item(), 4)
        G_losses = round(torch.mean(torch.tensor(G_losses)).item(), 4)

        print('TEST - Epoch: {}, Disc Loss: {}, Gen Loss: {}'.format(epoch, D_losses, G_losses))

        return D_losses, G_losses