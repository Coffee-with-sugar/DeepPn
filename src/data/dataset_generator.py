from public.timer import Timer
import function_factory
from sn_sparse_solver import Sn_solver
from typing import TypedDict, Optional
import numpy as np
import matplotlib.pyplot as plt
from pn_marshak_solver import Pn_marshak_solver
from data_config import get_data_config, Data_config

class Dataset_generator:
    def __init__(
            self,
            cfg: Data_config
    ):
        np.random.seed(cfg.random_seed)
        self.cfg = cfg

    def generate_dataset(self):
        cfg = self.cfg
        print(f'start to generate {cfg.num_samples} batches of function arrays')
        timer = Timer()
        timer.tic()
        sigma_s_arrays = self._generate(cfg.nx, cfg.num_samples, cfg.sigma, shuffle=False)
        sigma_a_arrays = self._generate(cfg.nx, cfg.num_samples, cfg.sigma, shuffle=False)
        fl_arrays = self._generate((cfg.nv + 1) // 2, cfg.num_samples, cfg.f_bdy, shuffle=True)
        fr_arrays = self._generate((cfg.nv + 1) // 2, cfg.num_samples, cfg.f_bdy, shuffle=True)
        x_array = np.linspace(0, 1, cfg.nx)
        v_array, _ = np.polynomial.legendre.leggauss(cfg.nv)
        vr_array = v_array[:(cfg.nv+1)//2]
        vl_array = v_array[cfg.nv//2:]
        print(f'function generation completed, taking {timer.toc():.2f}s')

        print('start to solve equations')
        f_arrays = []
        kept_indices = []
        pn_marshak_coefficient_dict = {}
        for n in cfg.n_marshak:
            pn_marshak_coefficient_dict[f'p{n}_marshak_coefficient'] = []
        pn_marshak_solver_list = list(zip([Pn_marshak_solver(n, cfg.nx, cfg.nv, cfg.marshak_nv_integral, cfg.marshak_tol) for n in cfg.n_marshak], cfg.n_marshak))
        sn_solver = Sn_solver(cfg.nx, cfg.nv)
        timer = Timer(cfg.num_samples)

        for i in range(cfg.num_samples):
            timer.start_epoch()
            sigma_s_array = sigma_s_arrays[i]
            sigma_a_array = sigma_a_arrays[i]
            fl_array = fl_arrays[i]
            fr_array = fr_arrays[i]
        
            success_list = []
            for pn_marshak_solver, n in pn_marshak_solver_list:
                success, pn_marshak_coefficient = pn_marshak_solver.solve(sigma_s_array, sigma_a_array, fl_array, fr_array)
                pn_marshak_coefficient_dict[f'p{n}_marshak_coefficient'].append(pn_marshak_coefficient)
                success_list.append(success)
            if not all(success_list):
                timer.end_epoch()
                print(f'processing: {i}/{cfg.num_samples}, pn_marshak quit, time_per_epoch: {timer.time_per_epoch_latest:.2e}s, remaining time: {timer.calculate_remaining_time() / 60:.2f}min')
                continue
            f_array = sn_solver.solve(sigma_s_array, sigma_a_array, fl_array, fr_array)
            f_arrays.append(f_array)
            kept_indices.append(i)
            timer.end_epoch()
            if i % 100 == 0:
                print(f'processing: {i}/{cfg.num_samples}, time_per_epoch: {timer.time_per_epoch_latest:.2e}s, remaining time: {timer.calculate_remaining_time() / 60:.2f}min')

        kept_indices = np.asarray(kept_indices, dtype=np.int64)
        if kept_indices.size == 0:
            raise RuntimeError('No samples were kept. Check solver settings or input distributions.')

        sigma_s_arrays = sigma_s_arrays[kept_indices]
        sigma_a_arrays = sigma_a_arrays[kept_indices]
        sigma_t_arrays = sigma_s_arrays + sigma_a_arrays
        fl_arrays = fl_arrays[kept_indices]
        fr_arrays = fr_arrays[kept_indices]
        f_arrays = np.array(f_arrays)
        
        batches = {
            'sigma_s': sigma_s_arrays,
            'sigma_a': sigma_a_arrays,
            'sigma_t': sigma_t_arrays,
            'fl': fl_arrays,
            'fr': fr_arrays,
            'f': f_arrays,
        }

        for n in cfg.n_marshak:
            pn_marshak_coefficient = np.array(pn_marshak_coefficient_dict[f'p{n}_marshak_coefficient'])
            batches[f'p{n}_marshak_coefficient'] = pn_marshak_coefficient
            batches[f'p{n}_marshak_matrix'] = self.reduce_marshak_batched(self.get_pn_matrix(n, cfg.nv), pn_marshak_coefficient)
        
        grids = {
            'x': x_array,
            'v': v_array
        }
        data_set = {
            'batches': batches,
            'grids': grids
        }
        if cfg.filter_threshold:
            data_set = self.filter_fn(data_set, cfg.filter_threshold)
            num_filtered_sample = self.get_num_sample(data_set)
            print(f'Filtering completed, there are still {num_filtered_sample} samples left')
            
        np.save(cfg.data_path, data_set) # type: ignore
        print(f'dataset has already been saved to dir \'{cfg.data_path}\'')

        
    def _generate(self, num_points:int, num_samples: int, function_dict: dict, shuffle: bool) -> np.ndarray:
        function_list = []
        if function_dict['GRF']['proportion']:
            GRF_generator = function_factory.GRF_generator(
                num_points = num_points,
                l_range= function_dict['GRF']['l_range'],
                scale = function_dict['GRF']['scale'],
            )
            function_list.append(GRF_generator.generate(int(num_samples * function_dict['GRF']['proportion'])))
        
        if function_dict['chebval']['proportion']:
            chebval_generator = function_factory.Chebval_generator(
                num_points = num_points,
                max_degree = function_dict['chebval']['max_degree'],
                max_coeff = function_dict['chebval']['max_coeff'],
                scale = function_dict['chebval']['scale']
            )
            function_list.append(chebval_generator.generate(int(num_samples * function_dict['chebval']['proportion'])))

        if function_dict['piecewise']['proportion']:
            piecewise_generator = function_factory.Piecewise_generator(
                num_points = num_points,
                max_pieces = function_dict['piecewise']['max_pieces'],
                max_value = function_dict['piecewise']['max_value']
            )
            function_list.append(piecewise_generator.generate(int(num_samples * function_dict['piecewise']['proportion'])))

        arrays = np.concatenate(function_list)
        if shuffle:
            np.random.shuffle(arrays)
        return arrays

    def get_pn_matrix(self, n, nv):
        v, _ = np.polynomial.legendre.leggauss(nv)
        pn_list = [np.polynomial.Legendre.basis(i) for i in range(n + 1)]
        pn_matrix = np.array([pn_list[i](v) for i in range(n+1)])
        return pn_matrix
    
    def reduce_marshak_batched(self, pn_matrix, pn_marshak_coefficient_batched):
        marshak_matrix = np.einsum('bxp, pv -> bxv', pn_marshak_coefficient_batched, pn_matrix)
        return marshak_matrix
        
    def filter_fn(self, dataset: dict, threshold: float) -> dict:
        batches = dataset['batches']
        f = batches['f']
        indices = np.where(np.max(np.abs(f), axis=(1, 2)) < threshold)[0]
        new_batches = dict()
        for k, v in batches.items():
            new_batches[k] = v[indices]
        new_dataset = dataset.copy()
        new_dataset['batches'] = new_batches
        return new_dataset

    def get_num_sample(self, dataset:dict):
        sigma_s = dataset['batches']['sigma_s']
        return sigma_s.shape[0]   

def analyze():
    dir_path = './datasets/dataset.npy'
    dataset = np.load(dir_path, allow_pickle=True).item()
    n = (29, 30)
    batches = dataset['batches']
    for k, v in batches.items():
        print(f'{k}:')
        print(f'mean: {np.abs(v).mean()}')
        print(f'max: {np.abs(v).max()}\n')
    
def generate():
    data_cfg = get_data_config()
    dataset_generator = Dataset_generator(data_cfg)
    dataset_generator.generate_dataset()

def plot():
    path = './datasets/dataset.npy'
    dataset = np.load(path, allow_pickle=True).item()
    cfg = get_data_config()
    na = 4
    nb = 2
    f = dataset['batches']['f']
    p15_marshak_matrix = dataset['batches']['p15_marshak_matrix']
    p29_marshak_matrix = dataset['batches']['p29_marshak_matrix']

    x = dataset['grids']['x']
    v = dataset['grids']['v']
    num_sample = f.shape[0]

    index = np.random.choice(num_sample, na * nb, replace=False)
    f = f[index]
    p15_marshak_matrix = p15_marshak_matrix[index]
    p29_marshak_matrix = p29_marshak_matrix[index]

    fig = plt.figure(figsize=(25, 15))
    def surface(ax, matrix, x, v, title=None):
        X, V = np.meshgrid(x, v, indexing='xy')
        ax.plot_surface(X, V, matrix.T, cmap='viridis')
        ax.set_xlabel('x')
        ax.set_ylabel('v')
        ax.set_zlabel('z')
        if title:
            ax.set_title(title)

    for i in range(na * nb):
        n_ = 3
        ax1 = fig.add_subplot(na, n_ * nb, n_ * i + 1, projection='3d')
        ax2 = fig.add_subplot(na, n_ * nb, n_ * i + 2, projection='3d')
        ax3 = fig.add_subplot(na, n_ * nb, n_ * i + 3, projection='3d')

        surface(ax1, f[i], x, v, title='f')
        surface(ax2, p15_marshak_matrix[i], x, v, title='p15_marshak')
        surface(ax3, p29_marshak_matrix[i], x, v, title='p29_marshak')
    plt.show()
      

if __name__ == '__main__':
    generate()
    analyze()
    plot()

