import numpy as np
import scipy
from typing import Optional

class Pn_marshak_solver:
    def __init__(
            self,
            n: int,
            nx: int,
            nv: int = 100,
            nv_integral: int = 50,
            tol: float = 1e-6,
            max_nodes: int = 1000,
    ):
        self.n = n
        self.x = np.linspace(0, 1, nx)
        self.tol = tol
        self.max_nodes = max_nodes
        self.y_gauss = np.ones((n+1, nx))
        self.nv_integral = nv_integral
        v, _ = np.polynomial.legendre.leggauss(nv)
        self.vl = v[nv//2:]
        self.vr = v[:(nv+1)//2]
        self.pn_matrix = self.get_pn_matrix(n, v)
        self.pn_matrix_l, self.pn_matrix_r = self.get_pn_matrix_bdy(n, nv_integral)
        self.A_matrix = self.get_A_matrix(n)
        self.vl_quad, self.wl_quad = self.get_quad_points_weights(0, 1, nv_integral)
        self.vr_quad, self.wr_quad = self.get_quad_points_weights(-1, 0, nv_integral)

    def solve(
            self,
            sigma_s: np.ndarray,
            sigma_a: np.ndarray,
            fl: np.ndarray,
            fr: np.ndarray,
    ) -> tuple[bool, np.ndarray]:
        l_matrix, l_array, r_matrix, r_array = self.get_bc_arrays(fl, fr)
        fun = self.get_fun(self.A_matrix, self.x, sigma_s, sigma_a)
        bc = self.get_bc(l_matrix, l_array, r_matrix, r_array)
        sol = scipy.integrate.solve_bvp(fun, bc, x=self.x, y=self.y_gauss, tol=self.tol, max_nodes=self.max_nodes)
        pn_coeffs = sol.sol(self.x).T
        return sol.success, pn_coeffs


    def get_A_matrix(self, n: int) -> np.ndarray:
        A = np.zeros((n+1, n+1))
        A[0, 1] = 1/3
        for i in range(1, n):
            A[i, i-1] = i/(2*i-1)
            A[i, i+1] = (i+1)/(2*i+3)
        A[n, n-1] = n/(2*n-1)
        return A
    
    def get_bc_arrays(
            self, 
            fl: np.ndarray,
            fr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        fl_interp = np.interp(self.vl_quad, self.vl, fl)
        fr_interp = np.interp(self.vr_quad, self.vr, fr)
        odd_index = [2 * i + 1 for i in range((self.n+1)//2)]
        pn_matrix_l_odd = self.pn_matrix_l[odd_index]
        pn_matrix_r_odd = self.pn_matrix_r[odd_index]
        l_array = np.einsum('v, pv -> p', fl_interp * self.wl_quad, pn_matrix_l_odd)
        r_array = np.einsum('v, pv -> p', fr_interp * self.wr_quad, pn_matrix_r_odd)
        l_matrix = np.einsum('av, bv -> ab', pn_matrix_l_odd * self.wl_quad, self.pn_matrix_l)
        r_matrix = np.einsum('av, bv -> ab', pn_matrix_r_odd * self.wr_quad, self.pn_matrix_r)
        return l_matrix, l_array, r_matrix, r_array


    def get_pn_matrix_bdy(self, n: int, nv_integral: int) -> tuple[np.ndarray, np.ndarray]:
        pn_list = [np.polynomial.Legendre.basis(i) for i in range(n+1)]
        vl, wl = self.get_quad_points_weights(0, 1, nv_integral)
        vr, wr = self.get_quad_points_weights(-1, 0, nv_integral)
        pn_matrix_l = np.array([pn_list[i](vl) for i in range(n+1)])
        pn_matrix_r = np.array([pn_list[i](vr) for i in range(n+1)])
        return pn_matrix_l, pn_matrix_r

    def get_quad_points_weights(self, a, b, n_integral) -> tuple[np.ndarray, np.ndarray]:
        v_, w_ = np.polynomial.legendre.leggauss(n_integral)
        v = (b - a) / 2 * v_ + (b + a) / 2
        w = (b - a) / 2 * w_
        return v, w
    
    def get_fun(self, A_matrix:np.ndarray, x:np.ndarray, sigma_s:np.ndarray, sigma_a:np.ndarray):
        A_inv = np.linalg.inv(A_matrix)
        sigma_s_f = lambda k: np.interp(k, x, sigma_s)
        sigma_a_f = lambda k: np.interp(k, x, sigma_a)
        sigma_t_f = lambda k: sigma_s_f(k) + sigma_a_f(k)
        def fun(x, y):
            sa = -sigma_a_f(x)  
            st = -sigma_t_f(x)  
            b = np.vstack([sa[None, :], np.tile(st[None, :], (self.n, 1))])
            return A_inv @ (b * y)
        return fun
    
    def get_bc(self, l_matrix, l_array, r_matrix, r_array):
        def bc(ya, yb):
            l = l_matrix @ ya - l_array
            r = r_matrix @ yb - r_array
            return np.concatenate([l, r])
        return bc
    
    def get_pn_matrix(self, n, v):
        pn_list = [np.polynomial.Legendre.basis(i) for i in range(n+1)]
        pn_matrix = np.array([pn_list[i](v) for i in range(n+1)])
        return pn_matrix
    
    def get_f_matrix(
            self,
            sigma_s: np.ndarray,
            sigma_a: np.ndarray,
            fl: np.ndarray,
            fr: np.ndarray,
    ) -> tuple[bool, np.ndarray]:
        success, pn_marshak_coefficient = self.solve(sigma_s, sigma_a, fl, fr)
        f_matrix = np.einsum('xp, pv -> xv', pn_marshak_coefficient, self.pn_matrix)
        return success, f_matrix



def test0():
    def sigma_s(x):
        return np.ones_like(x)
    
    def sigma_a(x):
        return np.zeros_like(x)
    
    def fl(v):
        return 5 * np.sin(v)
    
    def fr(v):
        return np.zeros_like(v)
    
    n = 49
    nx = 50
    nv = 100

    x = np.linspace(0, 1, nx)
    v, w = np.polynomial.legendre.leggauss(nv)
    vl = v[nv//2:]
    vr = v[:(nv+1)//2]

    pn_marshak_solver = Pn_marshak_solver(
        n = n,
        nx = nx,
        nv = nv, 
        tol = 1e-6,
    )
    success, f_matrix = pn_marshak_solver.get_f_matrix(sigma_s(x), sigma_a(x), fl(vl), fr(vr))
    print(f'success flag: {success}')

    from public.utils import surface_matrix
    surface_matrix(f_matrix)

if __name__ == '__main__':
    test0()