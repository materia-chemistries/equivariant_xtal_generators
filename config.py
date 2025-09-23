from typing import Literal, Optional
from pydantic_settings import BaseSettings as PydanticBaseSettings

class BaseSettings(PydanticBaseSettings):
    """Add configuration to default Pydantic BaseSettings."""

    class Config:
        """Configure BaseSettings behavior."""

        extra = "forbid"
        use_enum_values = True
        env_prefix = "jv_"

class ALIGNNConfig(BaseSettings):
    """Hyperparameter schema for jarvisdgl.models.alignn."""

    encoder_alignn_layers: int = 4
    encoder_gcn_layers: int = 4
    decoder_alignn_layers: int = 4
    decoder_gcn_layers: int = 4
    cartesian_radius: bool = True
    lattice_predictor_layers: int = 3
    property_predictor_layers: int = 3
    atom_input_features: int = 92
    edge_input_features: int = 80
    coords_input_features: int = 20
    triplet_input_features: int = 40
    embedding_features: int = 64
    hidden_features: int = 256
    latent_features: int = 64
    num_targets: int = 1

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
    num_atom_types: int = 95
    weight_decay: float = 0
    learning_rate: float = 1e-2
    num_neighbors: int = 12
    lattice_type: Literal["matrix", "params", "scaled params"] = "scaled params"

    return_preds_targs: bool = False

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