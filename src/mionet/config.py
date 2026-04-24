import dataclasses
from flax import nnx
import jax
import optax

@dataclasses.dataclass
class Config:
    random_seed = 0
    data_path = './datasets/dataset.npy'
    train_ratio = 0.8
    num_samples = -1

    nx = 50
    nv = 100
    mlp_num_hidden_layers = 4
    mlp_num_hidden_units = 136
    output_dim = 64

    epochs = 20000
    batch_size = 512
    num_eval = -1
    lr = 1e-4
    model_path = './trained_models/mionet'
    log_path = './training_log/mionet.txt'
    fig_path = './figs/mionet_loss_err.png'

def get_config():
    return Config()
