import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import select_latent_neighbors

###########################
#######E-CGCNN VAE#########
###########################
class BNreshape(nn.Module):
    def __init__(self, dim):
        super(BNreshape, self).__init__()
        self.dim = dim
        self.bn = nn.BatchNorm1d(dim)
    def forward(self, x):
        B, N, F = x.shape
        x = x.view(-1, self.dim)
        x = self.bn(x)
        x = x.view(B, N, F)
        return x

class MLPLayer(nn.Module):
    """Multilayer perceptron layer helper."""

    def __init__(self, input_dim, output_dim):
        """Linear, Batchnorm, SiLU layer."""
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(input_dim, output_dim, bias=False),
            nn.LayerNorm(output_dim),
            nn.Softplus(),
        )

    def forward(self, x):
        """Linear, Batchnorm, silu layer."""
        return self.layer(x)

class VectorReLU(nn.Module):
    def __init__(self, num_nodes):
        super().__init__()
        self.W = nn.Linear(num_nodes, 1)


    def forward(self, x):
        """Linear, Batchnorm, silu layer."""
        x = x.t()
        q = self.W(x)
        k = self.W(x)
        return self.layer(x)

class EquivariantConvLayer(nn.Module):

    """
    Convolutional operation on graphs
    """
    def __init__(self, atom_fea_len, nbr_fea_len, network_type, residual=False):
        """
        Initialize ConvLayer.

        Parameters
        ----------

        atom_fea_len: int
          Number of atom hidden features.
        nbr_fea_len: int
          Number of bond features.
        """
        super(EquivariantConvLayer, self).__init__()
        self.atom_fea_len = atom_fea_len
        self.nbr_fea_len = nbr_fea_len
        self.fc_full = nn.Linear(2*self.atom_fea_len+self.nbr_fea_len, 2*self.atom_fea_len)
        self.sigmoid = nn.Sigmoid()
        self.softplus1 = nn.Softplus()
        self.ln1 = nn.LayerNorm(2*self.atom_fea_len)
        self.ln2 = nn.LayerNorm(self.atom_fea_len)
        self.network_type = network_type
        self.residual = residual

    def forward(self, atom_in_fea, nbr_idx, adj_pred=None):
        """
        Forward pass

        N: Total number of atoms in the batch
        M: Max number of neighbors

        Parameters
        ----------

        atom_in_fea: Variable(torch.Tensor) shape (N, atom_fea_len)
          Atom hidden features before convolution
        nbr_fea: Variable(torch.Tensor) shape (N, M, nbr_fea_len)
          Bond features of each atom's M neighbors
        nbr_idx: torch.LongTensor shape (N, M)
          Indices of M neighbors of each atom

        N: num atoms in crystal
        M: num neighbors used for neighbor feature aggregation

        Returns
        -------

        atom_out_fea: nn.Variable shape (N, atom_fea_len)
          Atom hidden features after convolution

        """
        B, N, M = nbr_idx.shape
        # Extend nbr_idx to match the number of feature dimensions
        batch_indices = torch.arange(B).view(B, 1, 1).expand(B, N, M) #creates B NxM tensors, where all values of the b'th NxM tensor are b
        # Using indexing to fetch neighbor features
        atom_nbr_fea = atom_in_fea[batch_indices, nbr_idx, :] #shape (B,N,M,D)

        # final shape B x N x M x D+D+1 = B x N x M x 
        # the first 3 features are the atom features (coords) of the central atom, the next 3 features are the atom features of the neighbor,
            # the last 1 is the euclidian distance 
        concat_feat = torch.cat([atom_in_fea.unsqueeze(2).expand(B, N, M, self.atom_fea_len), atom_nbr_fea], dim=3) 
        #add bond distances
        dst_coords = concat_feat[..., :self.atom_fea_len]   # shape: B x N x M x D
        src_coords = concat_feat[..., self.atom_fea_len:]   # shape: B x N x M x D
        dist_vect = dst_coords-src_coords
        dist_vect = dist_vect / (torch.norm(dist_vect, dim=-1, keepdim=True) + 1e-8)
        euclidean_dist = torch.norm(dist_vect, dim=-1, keepdim=True) + 1e-5
        total_nbr_fea = torch.cat([concat_feat, euclidean_dist], dim=-1) # shape: B x N x M x (2D+F)

        total_gated_fea = self.fc_full(total_nbr_fea) # # shape: B x N x M x 2D
        total_gated_fea = self.ln1(total_gated_fea) #shape unchanged
        # split transformed features into two equal parts, each shape B x N x M x D
        nbr_filter, nbr_core = total_gated_fea.chunk(2, dim=3)
        # send one half through sigmoid, other half through softplus
        nbr_filter = self.sigmoid(nbr_filter) # shape: B x N x M x D
        nbr_core = self.softplus1(nbr_core) # shape: B x N x M x D
        # EQUIVARIANCE
        # element-wise multiplication , then sum across neighbors - shape B x N x D
        # if encoder, do simple average over neighbors; if decoder, use weighted edges over neighbors
        interaction = dist_vect * nbr_filter * nbr_core
        if self.network_type=='encoder':
            nbr_sumed = torch.sum(interaction, dim=2) # shape: B x N x D
        else:
            batch_indices = torch.arange(B, device=adj_pred.device).view(B, 1, 1).expand(B, N, M)
            src_indices = torch.arange(N, device=adj_pred.device).view(1, N, 1).expand(B, N, M)
            weights = adj_pred[batch_indices, src_indices, nbr_idx]  # shape: (B, N, M)
            interaction_weighted = interaction * weights.unsqueeze(-1)
            nbr_sumed = torch.sum(interaction_weighted, dim=2)# shape: B x N x D
            # nbr_sumed[:,-1,:] = 0 #ensures the last tensor is all 0s
        out = self.ln2(nbr_sumed) # shape unchanged
        # out.retain_grad()
        # self.last_out=out
        if self.residual:
            out += atom_in_fea # residual

        return out

class E_CGCNN(nn.Module):
    """
    Create a crystal graph convolutional neural network for predicting total
    material properties.
    """
    def __init__(self, atom_fea_len, nbr_fea_len, n_conv=3, network_type = 'encoder', orig_atom_fea_len = 3, residual = False):
        """
        Initialize CrystalGraphConvNet.

        Parameters
        ----------

        orig_atom_fea_len: int
          Number of atom features in the input.
        nbr_fea_len: int
          Number of bond features.
        atom_fea_len: int
          Number of hidden atom features in the convolutional layers
        n_conv: int
          Number of convolutional layers
        """
        super(E_CGCNN, self).__init__()
        self.network_type = network_type
        assert network_type in ['encoder', 'decoder'], \
            f"network_type must be either 'encoder' or 'decoder', got '{network_type}'"
        self.convs = nn.ModuleList([EquivariantConvLayer(atom_fea_len=atom_fea_len, 
                                                        nbr_fea_len=nbr_fea_len, 
                                                        network_type=network_type, 
                                                        residual=residual) for _ in range(n_conv)])
        if network_type == 'encoder':
            self.fc_mu = nn.Linear(atom_fea_len, atom_fea_len)
            self.fc_logvar = nn.Linear(atom_fea_len, atom_fea_len)
        else:
            self.fc_coords = nn.Linear(atom_fea_len, orig_atom_fea_len)

    def forward(self, atom_fea, nbr_idx, adj_pred = None):
        """
        Forward pass

        N: Total number of atoms in the batch
        M: Max number of neighbors
        N0: Total number of crystals in the batch

        Parameters
        ----------

        atom_fea: Variable(torch.Tensor) shape (N, orig_atom_fea_len)
          Atom features from atom type
        nbr_fea: Variable(torch.Tensor) shape (N, M, nbr_fea_len)
          Bond features of each atom's M neighbors
        nbr_idx: torch.LongTensor shape (N, M)
          Indices of M neighbors of each atom
        crystal_atom_idx: list of torch.LongTensor of length N0
          Mapping from the crystal idx to atom idx

        Returns
        -------

        prediction: nn.Variable shape (N, )
          Atom hidden features after convolution

        """
        if self.network_type=='encoder':
            for conv_func in self.convs:
                atom_fea = conv_func(atom_fea, nbr_idx)
            mu = self.fc_mu(atom_fea)
            logvar = self.fc_logvar(atom_fea)
            return mu, logvar
        else:
            for conv_func in self.convs:
                atom_fea = conv_func(atom_fea, nbr_idx, adj_pred)
            coords_recon = self.fc_coords(atom_fea)
            return coords_recon

class MLPDecoder(nn.Module):
    def __init__(self, latent_dim, output_dim, num_layers):
        super(MLPDecoder, self).__init__()
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.net = nn.ModuleList()

        # input layer
        if num_layers > 1:
            self.net.append(nn.Linear(self.latent_dim, self.latent_dim))
            # self.net.append(BNreshape(self.latent_dim))
            self.net.append(nn.ReLU())
            # hidden layers
            for i in range(num_layers-2):
                self.net.append(nn.Linear(self.latent_dim, self.latent_dim))
                # self.net.append(BNreshape(self.latent_dim))
                self.net.append(nn.ReLU())
        # coords output layer
        self.coords_output_layer = nn.Linear(self.latent_dim, self.output_dim)
        self.node_class_output_layer = nn.Sequential(nn.Linear(self.latent_dim, 1), nn.Sigmoid())

    def forward(self, x):
        if self.num_layers > 1:
            for i, layer in enumerate(self.net):
                x = layer(x)
        coords_recon = self.coords_output_layer(x)
        node_class_pred = self.node_class_output_layer(x)
        return coords_recon, node_class_pred

class EGVAE(nn.Module):
    def __init__(self, input_dim, embedding_dim, encoder, decoder):
        super(EGVAE, self).__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        
        # self.ln = nn.LayerNorm(input_dim)
        self.node_embedding = nn.Linear(input_dim, embedding_dim)
        self.encoder = encoder
        self.decoder = decoder

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, atom_fea, nbr_idx):
        # atom_fea = self.ln(atom_fea)
        # print('Nans in original atom_fea: {}'.format(torch.isnan(atom_fea).any()))
        atom_in_fea = self.node_embedding(atom_fea)
        # print('Nans in original atom_in_fea embedding: {}'.format(torch.isnan(atom_in_fea).any()))
        mu, logvar = self.encoder(atom_in_fea, nbr_idx)
        z = self.reparameterize(mu, logvar)
        # print('mu scale: {}, {}'.format(torch.min(mu), torch.max(mu)))
        atom_fea_recon, node_class_pred = self.decoder(z)
        # print(node_class_pred)
        return atom_fea_recon, node_class_pred, mu, logvar

class EdgeDecoder(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.1)

    def forward(self, h):
        # h: [B, N, D]
        logits = torch.einsum('bnd,df,bmf->bnm', h, self.W, h)
        return torch.sigmoid(logits)  # [B, N, N]

class MLPEdgeDecoder(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1))

    def forward(self, h):
        B, N, D = h.shape
        hi = h.unsqueeze(2).expand(B, N, N, D)  # [B, N, N, D]
        hj = h.unsqueeze(1).expand(B, N, N, D)  # [B, N, N, D]
        diff = torch.abs(hi - hj)
        prod = hi * hj
        x = torch.cat([hi, hj, diff, prod], dim=-1)  # [B, N, N, 4D]
        logits = self.net(x).squeeze(-1)  # [B, N, N]
        return torch.sigmoid(logits)

class E_CGCNNDecoder(nn.Module):
    def __init__(self, latent_dim, nbr_fea_len = 1, num_conv_layers=2, num_layers_adj_pred = 1, num_neighbors=12):
        super(E_CGCNNDecoder, self).__init__()
        self.node_class_predictor = nn.Sequential(nn.Linear(latent_dim, 1), nn.Sigmoid())
        self.adj_predictor = MLPEdgeDecoder(latent_dim)
        self.coords_predictor = E_CGCNN(latent_dim, nbr_fea_len=nbr_fea_len, n_conv = num_conv_layers, network_type = 'decoder')
        self.num_neighbors = num_neighbors

    def forward(self, z):
        node_class_pred = self.node_class_predictor(z)
        adj_pred = self.adj_predictor(z)
        nbr_idx_pred = select_latent_neighbors(M=adj_pred.squeeze(), mask=node_class_pred.squeeze(), k=self.num_neighbors)
        coords_pred = self.coords_predictor(z, nbr_idx_pred, adj_pred)
        return coords_pred, node_class_pred, adj_pred

class EGVAE___(nn.Module):
    def __init__(self, input_dim, embedding_dim, encoder, decoder):
        super(EGVAE___, self).__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        
        self.node_embedding = nn.Linear(input_dim, embedding_dim)
        self.encoder = encoder
        self.decoder = decoder

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, atom_fea, nbr_idx):
        atom_in_fea = self.node_embedding(atom_fea)
        mu, logvar = self.encoder(atom_in_fea, nbr_idx)
        z = self.reparameterize(mu, logvar)
        atom_fea_recon, node_class_pred, adj_pred = self.decoder(z)
        return atom_fea_recon, node_class_pred, adj_pred, mu, logvar