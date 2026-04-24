import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from typing import Callable


class MLP(nnx.Module):
    def __init__(
            self,
            input_dim: int,
            num_hidden_layers: int,
            num_hidden_units: int,
            output_dim: int,
            act_fn: Callable[[jax.Array], jax.Array] = nnx.tanh,
            *,
            rngs: nnx.Rngs
    ):
        layers = [
            nnx.Linear(input_dim, num_hidden_units, rngs=rngs),
            act_fn
        ]
        for _ in range(num_hidden_layers):
            layers.append(nnx.Linear(num_hidden_units, num_hidden_units, rngs=rngs))
            layers.append(act_fn)
        layers.append(nnx.Linear(num_hidden_units, output_dim, rngs=rngs))
        self.net = nnx.Sequential(*layers)

    def __call__(self, x):
        return self.net(x)


class MIONet(nnx.Module):
    def __init__(self, cfg):
        num_hidden_layers = cfg.mlp_num_hidden_layers
        num_hidden_units = cfg.mlp_num_hidden_units
        output_dim = cfg.output_dim
        rngs = nnx.Rngs(cfg.random_seed) 
        self.nx = cfg.nx
        self.nv = cfg.nv
        self.x = jnp.linspace(0, 1, cfg.nx)
        self.v, _ = np.polynomial.legendre.leggauss(cfg.nv)

        self.sigma_s_branch_net = MLP(cfg.nx, num_hidden_layers, num_hidden_units, output_dim, rngs=rngs) 
        self.sigma_a_branch_net = MLP(cfg.nx, num_hidden_layers, num_hidden_units, output_dim, rngs=rngs) 
        self.bdy_branch_net = MLP((cfg.nv+1)//2 * 2, num_hidden_layers, num_hidden_units, output_dim, rngs=rngs) 
        self.trunk_net = MLP(2, num_hidden_layers, num_hidden_units, output_dim, rngs=rngs)

    def __call__(self, x, v, sigma_s, sigma_a, fl, fr):
        sigma_s_branch = self.sigma_s_branch_net(sigma_s)
        sigma_a_branch = self.sigma_a_branch_net(sigma_a)
        bdy_branch = self.bdy_branch_net(jnp.concatenate([fl, fr]))
        trunk = self.trunk_net(jnp.stack([x, v]))
        output_dim = jnp.einsum('t, t, t, t -> ', sigma_s_branch, sigma_a_branch, bdy_branch, trunk)
        return output_dim
    
    def get_f_matrix(self, sigma_s, sigma_a, fl, fr):
        x = jnp.repeat(self.x, self.nv) 
        v = jnp.tile(self.v, self.nx) 
        grid_axes = (0, 0, None, None, None, None)
        fn_axes = (None, None, 0, 0, 0, 0)
        def model_op(x, v, sigma_s, sigma_a, fl, fr):
            return self.__call__(x, v, sigma_s, sigma_a, fl, fr)
        
        if len(sigma_s.shape) == 1:
            f_matrix = nnx.vmap(model_op, in_axes=grid_axes)(x, v, sigma_s, sigma_a, fl, fr).reshape(self.nx, self.nv)
        else:
            f_matrix = nnx.vmap(nnx.vmap(model_op, in_axes=grid_axes), in_axes=fn_axes)(x, v, sigma_s, sigma_a, fl, fr).reshape(-1, self.nx, self.nv)
        return f_matrix

def test():
    dataset = np.load('./datasets/dataset.npy', allow_pickle=True).item()
    batches = dataset['batches']
    from mionet.config import get_config
    cfg = get_config()
    model = MIONet(cfg)
    predict = model.get_f_matrix(batches['sigma_s'][0], batches['sigma_a'][0], batches['fl'][0], batches['fr'][0])
    mean_err = jnp.mean(jnp.abs(predict - batches['f'][0]))
    print(mean_err)

if __name__ == '__main__':
    test()