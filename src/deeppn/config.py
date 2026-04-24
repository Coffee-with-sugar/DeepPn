import dataclasses
from flax import nnx
import jax
import jax.numpy as jnp
import optax

@dataclasses.dataclass
class Config:
    random_seed = 0
    data_path = './datasets/dataset.npy'
    training_ratio = 0.8
    num_samples = -1
    
    n = 29
    nx = 50
    nv = 100
    num_quad = 32
    mlp_num_hidden_layers = 3
    mlp_num_hidden_units = 128
    output_dim = (n + 1) ** 2 * (16 if n == 29 else 32)
    num_freqs = 32
    fourier_scale = 1

    epochs = 20000
    batch_size = 512
    num_eval = -1
    lr = 1e-4
    model_path = './trained_models/deeppn' + f'_p{n}'
    log_path = f'./training_log/deeppn_p{n}.txt'
    fig_path = f'./figs/deeppn_p{n}_loss_err.png'

def get_config(**cfg_dict):
    cfg = Config()
    if cfg_dict:
        for k, v in cfg_dict.items():
            setattr(cfg, k, v)
    return cfg
