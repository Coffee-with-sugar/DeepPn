import numpy as np
from numpy import ndarray
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.sparse import csr_array
from public.utils import surface_matrix

class Sn_solver:
    def __init__(
            self,
            nx: int,
            nv: int
    ):
        self.nx = nx
        self.nv = nv
        self.v, self.w = np.polynomial.legendre.leggauss(nv)
        self.dx = 1 / (nx - 1)

    def solve(
            self,
            sigma_s: ndarray,
            sigma_a: ndarray,
            fl: ndarray,
            fr: ndarray,
    ) -> ndarray:
        len_sigma_a = sigma_a.shape[0]
        len_sigma_s = sigma_s.shape[0]
        len_fl = fl.shape[0]
        len_fr = fr.shape[0]
        assert len_sigma_a == self.nx, f'the lenth of sigma_a({len_sigma_a}) doesn\'t match the lenth({self.nx})'
        assert len_sigma_s == self.nx, f'the lenth of sigma_s({len_sigma_s}) doesn\'t match the lenth({self.nx})'
        assert len_fl == (self.nv + 1) // 2 , f'the lenth of fl({len_fl}) doesn\'t match the lenth({(self.nv + 1) // 2})'
        assert len_fr == (self.nv + 1) // 2 , f'the lenth of fr({len_fr}) doesn\'t match the lenth({(self.nv + 1) // 2})'
        A, b = self.get_matrix(sigma_s, sigma_a, fl, fr)
        x = spsolve(A, b).reshape(self.nx, self.nv)
        return x # type: ignore
    
    def get_matrix(self, sigma_s:ndarray, sigma_a:ndarray, fl:ndarray, fr:ndarray) -> tuple[csr_array, ndarray]:
        rows_list = []
        cols_list = []
        data_list = []
        v_indices = np.arange(self.nv)
        v_pos_indices = v_indices[self.v >= 0]
        v_neg_indices = v_indices[self.v < 0]
        v_row_indices = np.repeat(v_indices, self.nv)
        v_col_indices = np.tile(v_indices, self.nv)
        sigma_t = sigma_s + sigma_a
        w_tile = np.tile(self.w, self.nv)

        for i in range(self.nx):
            if i != self.nx - 1:
                rows_list.append(v_neg_indices + i * self.nv)
                cols_list.append(v_neg_indices + i * self.nv)
                data_list.append(- self.v[v_neg_indices] / self.dx + sigma_t[i])

                rows_list.append(v_neg_indices + i * self.nv)
                cols_list.append(v_neg_indices + (i + 1) * self.nv)
                data_list.append(self.v[v_neg_indices] / self.dx)

            if i != 0:
                rows_list.append(v_pos_indices + i * self.nv)
                cols_list.append(v_pos_indices + i * self.nv)
                data_list.append(self.v[v_pos_indices] / self.dx + sigma_t[i])

                rows_list.append(v_pos_indices + i * self.nv)
                cols_list.append(v_pos_indices + (i - 1) * self.nv)
                data_list.append(- self.v[v_pos_indices] / self.dx)

            if 0 < i < self.nx - 1:
                rows_list.append(v_row_indices + i * self.nv)
                cols_list.append(v_col_indices + i * self.nv)
                data_list.append(- 0.5 * sigma_s[i] * w_tile)


        rows_list.append(np.repeat(v_neg_indices, self.nv))
        cols_list.append(np.tile(v_indices, len(v_neg_indices)))
        data_list.append(- 0.5 * sigma_s[0] * np.tile(self.w, len(v_neg_indices)))

        rows_list.append(np.repeat(v_pos_indices, self.nv) + (self.nx - 1) * self.nv)
        cols_list.append(np.tile(v_indices, len(v_pos_indices)) + (self.nx - 1) * self.nv)
        data_list.append(- 0.5 * sigma_s[self.nx - 1] * np.tile(self.w, len(v_pos_indices)))

        rows_list.append(v_pos_indices)
        cols_list.append(v_pos_indices)
        data_list.append(np.ones_like(v_pos_indices))

        rows_list.append(v_neg_indices + (self.nx - 1) * self.nv)
        cols_list.append(v_neg_indices + (self.nx - 1) * self.nv)
        data_list.append(np.ones_like(v_neg_indices))

        rows = np.concatenate(rows_list)
        cols = np.concatenate(cols_list)
        data = np.concatenate(data_list)
        A = sparse.coo_matrix((data, (rows, cols)), (self.nx*self.nv, self.nx*self.nv)).tocsr()

        b = np.zeros(self.nx * self.nv)
        if self.nv % 2 == 1:
            fr = fr[:-1]
        b[v_pos_indices] = fl
        b[v_neg_indices + (self.nx - 1) * self.nv] = fr

        return A, b

def test():

    def sigma_a(x):
        return np.zeros_like(x)
    
    def sigma_s(x):
        return np.ones_like(x)
    
    def fl(v):
        return 5 * np.sin(v)
    
    def fr(v):
        return np.zeros_like(v) 
    
    nx = 50
    nv = 100
    v, _ = np.polynomial.legendre.leggauss(nv)
    x = np.linspace(0, 1, nx)
    vr = v[:(nv+1)//2]
    vl = v[nv//2:]
    solver = Sn_solver(nx, nv)
    z = solver.solve(sigma_s(x), sigma_a(x), fl(vl), fr(vr))
    surface_matrix(z)

if __name__ == '__main__':
    test()
    