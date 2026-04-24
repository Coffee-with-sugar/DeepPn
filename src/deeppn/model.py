import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from typing import Callable, Literal
from public import utils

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

class FourierEmbedding(nnx.Module):
    def __init__(self, input_dim, num_freqs, scale, *, rngs:nnx.Rngs):
        self.B = jax.random.normal(rngs.next(), (input_dim, num_freqs)) * scale
    
    def __call__(self, x):
        proj = jnp.einsum('a, ab -> b', x, self.B) * 2 * jnp.pi
        output = jnp.concatenate([jnp.sin(proj), jnp.cos(proj)], axis=-1)
        return output

class DeepPn(nnx.Module):
    def __init__(self, cfg):
        num_hidden_layers = cfg.mlp_num_hidden_layers
        num_hidden_units = cfg.mlp_num_hidden_units
        output_dim = cfg.output_dim
        nx = cfg.nx
        rngs = nnx.Rngs(cfg.random_seed) 
        self.n = cfg.n
        
        self._init_constants(cfg.n, cfg.nx, cfg.nv)

        self.sigma_s_branch_net = MLP(nx, num_hidden_layers, num_hidden_units, output_dim, rngs=rngs) 
        self.sigma_a_branch_net = MLP(nx, num_hidden_layers, num_hidden_units, output_dim, rngs=rngs)
        self.trunk_net = MLP(2*cfg.num_freqs, num_hidden_layers, num_hidden_units, output_dim, rngs=rngs)
        self.fourier_embedding = FourierEmbedding(1, cfg.num_freqs, cfg.fourier_scale, rngs=rngs)


    def __call__(self, x, sigma_s, sigma_a, fl, fr):
        sigma_s_branch = self.sigma_s_branch_net(sigma_s)
        sigma_a_branch = self.sigma_a_branch_net(sigma_a)
        x_embedding = self.fourier_embedding(x)
        trunk = self.trunk_net(x_embedding)

        sigma_s_branch = sigma_s_branch.reshape(sigma_s_branch.shape[:-1] + ((self.n+1)**2, -1))
        sigma_a_branch = sigma_a_branch.reshape(sigma_a_branch.shape[:-1] + ((self.n+1)**2, -1))
        trunk = trunk.reshape(trunk.shape[:-1] + ((self.n+1)**2, -1))
                                                              
        inner_product = jnp.einsum('ht, ht, ht -> h', sigma_s_branch, sigma_a_branch, trunk)
        output = self.transfer(inner_product, fl, fr)

        return output

    
    def _init_constants(self, n, nx, nv):
        self.x = jnp.linspace(0, 1, nx)[:, None]

        v, _ = np.polynomial.legendre.leggauss(nv)
        m = (nv + 1) // 2
        
        v_, w_ = np.polynomial.legendre.leggauss(m)
        vl_quad, wl_quad = v_ / 2 + 0.5, w_ / 2
        vr_quad, wr_quad = v_ / 2 - 0.5, w_ / 2
        
        basis = [np.polynomial.Legendre.basis(i) for i in range(n + 1)]
        get_pn = lambda x: jnp.array([b(x) for b in basis])
        
        self.vl, self.vr = jnp.array(v[nv//2:]), jnp.array(v[:m])
        self.vl_quad, self.wl_quad = jnp.array(vl_quad), jnp.array(wl_quad)
        self.vr_quad, self.wr_quad = jnp.array(vr_quad), jnp.array(wr_quad)
        self.pn_matrix = get_pn(v)
        self.pn_matrix_l = get_pn(vl_quad)
        self.pn_matrix_r = get_pn(vr_quad)
  
    def get_bc_vectors(self, fl, fr):
        fl_interp = jnp.interp(self.vl_quad, self.vl, fl)
        fr_interp = jnp.interp(self.vr_quad, self.vr, fr)
        odd_index = jnp.array([2 * i + 1 for i in range((self.n+1)//2)])
        pn_matrix_l_odd = self.pn_matrix_l[odd_index]
        pn_matrix_r_odd = self.pn_matrix_r[odd_index]
        l_array = jnp.einsum('v, pv -> p', fl_interp, pn_matrix_l_odd * self.wl_quad)
        r_array = jnp.einsum('v, pv -> p', fr_interp, pn_matrix_r_odd * self.wr_quad)
        return l_array, r_array

    def transfer(self, inner_product, fl, fr):
        l_array, r_array = self.get_bc_vectors(fl, fr)
        matrix = inner_product.reshape(inner_product.shape[:-1] + (self.n+1, self.n+1))
        bc_array = jnp.concatenate([l_array, r_array], axis=-1)
        net = jnp.einsum('ab, b -> a', matrix, bc_array)
        return net


    def get_f_matrix(self, sigma_s, sigma_a, fl, fr):
        def get_coefficient(x):
            return self.__call__(x, sigma_s, sigma_a, fl, fr) 
        coefficient = nnx.vmap(get_coefficient)(self.x)
        f_matrix = coefficient @ self.pn_matrix
        return f_matrix


def test():
    from config import get_config
    cfg = get_config()
    model = DeepPn(cfg)
    from pathlib import Path
    dataset = np.load(Path('./datasets/dataset.npy').resolve(), allow_pickle=True).item()
    batches = dataset['batches']
    f_matrix = model.get_f_matrix(batches['sigma_s'][0], batches['sigma_a'][0], batches['fl'][0], batches['fr'][0])
    err = jnp.mean(jnp.abs(f_matrix - batches['f'][0]))
    print(err)


if __name__ == '__main__':
    test()

