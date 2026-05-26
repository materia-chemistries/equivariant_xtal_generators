from typing import Literal, Optional
from pydantic_settings import BaseSettings as PydanticBaseSettings
from pydantic import model_validator
import torch
import json

class BaseSettings(PydanticBaseSettings):
    """Add configuration to default Pydantic BaseSettings."""

    class Config:
        """Configure BaseSettings behavior."""

        extra = "forbid"
        use_enum_values = True
        env_prefix = "jv_"

class ALIGNNConfig(BaseSettings):
    """Hyperparameter schema for jarvisdgl.models.alignn."""

    gen_alignn_layers: int = 4
    gen_gcn_layers: int = 0
    disc_alignn_layers: int = 4
    disc_gcn_layers: int = 4
    eq_mlp_layers: int = 2
    init_predictor_layers: int = 3
    atom_input_features: int = 92
    edge_input_features: int = 80
    coords_input_features: int = 20
    triplet_input_features: int = 40
    embedding_features: int = 64
    hidden_features: int = 256
    latent_features: int = 64
    num_targets: int = 1
    disc_iters: int = 5

    class Config:
        """Configure model settings behavior."""

        env_prefix = "jv_model"

class TrainingConfig(BaseSettings):

    # training configuration
    #optional
    num_val_instances: Optional[int] = None
    num_test_instances: Optional[int] = None
    num_train_instances: Optional[int] = None
    num_model_params: Optional[int] = None
    cif_ids_dir: Optional[str] = None

    #non-optional
    num_epochs: int = 300
    batch_size: int = 64
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    tau_min: float = 0.1
    tau_max: float = 1.0

    coords_loss: Literal["mse", "mae", "huber", "interatomic distances", "periodic mse"] = "mse"
    atoms_loss: Literal["bce", "ce"] = "ce"
    node_class_loss: str = "bce"
    lattice_loss: Literal["mse", "mae", "huber"] = "mae"

    alpha: float = 0.9
    beta: float = 1e-6
    gamma: int = 100

    encoder_weight_init: Literal["xavier normal", "xavier uniform", "kaiming normal", "kaiming uniform"] = "xavier normal"
    decoder_weight_init: Literal["xavier normal", "xavier uniform", "kaiming normal", "kaiming uniform"] = "xavier normal"

    max_num_atoms: int = 4
    num_atom_types: int = 94
    num_neighbors: int = 12
    max_lattice_length: float = 20.0
    min_lattice_angle: float = 60.0
    max_lattice_angle: float = 120.0
    lattice_type: Literal["matrix", "params", "scaled params"] = "scaled params"

    return_preds_targs: bool = False

    # atom init
    atom_init_path: str = "/home/jupyter/equivariant_gnns/atom_init.json"
    atom_init: torch.Tensor | None = None   # ← declare it
    @model_validator(mode="after")
    def _load_atom_init(self):
        with open(self.atom_init_path, "r") as f:
            d = json.load(f)
        self.atom_init = torch.stack([torch.tensor(v) for v in d.values()]).to(torch.float32)
        return self

    #SGHMC
    # warmup_steps: int = 2000
    # learning_rate_bayes_sampling: float = 1e-5
    # momentum_sghmc: float = 0.9
    # mae_threshold: float = 0.9
    # num_cycles: int = 4
    # models_per_cycle: int = 10
    # steps_between_collection: int = 5
    # scheduler: Literal["onecycle", "none"] = "onecycle"

    # model configuration
    model: ALIGNNConfig = ALIGNNConfig()