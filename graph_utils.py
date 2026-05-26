import torch

def cart_to_frac(cart_coords, lattice):
    invA = torch.inverse(lattice)
    frac = cart_coords @ invA.T   # (N,3)
    return frac

def wrap_frac(frac):
    return frac - torch.floor(frac)

def frac_to_cart(frac, lattice):
    return frac @ lattice.T

def wrap_cartesian_coordinates(cart_coords, lattice):
    frac_coords = cart_to_frac(cart_coords, lattice)
    frac_wrapped = wrap_frac(frac_coords)
    cart_wrapped = frac_to_cart(frac_wrapped, lattice)

    return frac_wrapped, cart_wrapped

def compute_bond_cosines_and_cross(edges, eps=1e-12):
    """Compute bond angle cosines from bond displacement vectors."""
    # line graph edge: (a, b), (b, c)
    # `a -> b -> c`
    # use law of cosines to compute angles cosines
    # negate src bond so displacements are like `a <- b -> c`
    # cos(theta) = ba \dot bc / (||ba|| ||bc||)
    r1 = -edges.src["r_cart"]
    r2 = edges.dst["r_cart"]
    n1 = torch.norm(r1, dim=1)
    n2 = torch.norm(r2, dim=1)
    denom = n1 * n2
    dot = (r1 * r2).sum(dim=1)
    mask = denom > eps
    bond_cosine = torch.zeros_like(denom)
    bond_cosine[mask] = dot[mask] / denom[mask]
    bond_cosine = torch.clamp(bond_cosine, -1.0, 1.0)

    cross_prod = torch.cross(r1, r2, dim=-1)
    return {"bond_angle": bond_cosine, "cross_prod": cross_prod}

def create_blended_graphs(real_data, fake_data, device):
    g, lattice_params_real = real_data
    g_fake, lattice_params_fake = fake_data
    g_blended = g.local_var() 

    atom_features_real = g.ndata.pop["atom_features"]
    atom_features_fake = g_fake.ndata.pop["atom_features"]
    cart_coords_real = g.ndata.pop["cart_coords"]
    cart_coords_fake = g_fake.ndata.pop["cart_coords"]
    r_cart_real = g.ndata.pop["r_cart"]
    r_cart_fake = g_fake.ndata.pop["r_cart"]

    #interpolate
    B = batched_g.batch_size  # number of subgraphs in the batch
    n_per_g = g.batch_num_nodes()  # (B,) tensor: nodes per subgraph
    eps_g = torch.rand(B, 1, device=device)          # (B,1) one epsilon per subgraph
    eps_n = eps_g.repeat_interleave(n_per_g, dim=0)  # (N_total,1) aligned with node order

    g_blended["atom_features"] = eps_n*atom_features_real + (1-eps_n)*atom_features_fake
    g_blended["cart_coords"] = eps_n*cart_coords_real + (1-eps_n)*cart_coords_fake
    g_blended["r_cart"] = eps_n*r_cart_real + (1-eps_n)*r_cart_fake
    blended_lattice_params = eps_g*lattice_params_real + (1-eps_g)*lattice_params_fake

    #recalculate bond distances
    g_blended.edata["bondlength"] = torch.linalg.norm(g_blended.edata["r_cart"], dim=-1)
    #calculate interpolated line graph
    lg_blended = g_blended.line_graph(shared=True).to(device)
    lg_blended.apply_edges(compute_bond_cosines_and_cross)

    return g_blended, lg_blended, blended_lattice_params

def detach_graph(g):
    for key in g.ndata:
        g.ndata[key] = g.ndata[key].detach()
    for key in g.edata:
        g.edata[key] = g.edata[key].detach()
    return g