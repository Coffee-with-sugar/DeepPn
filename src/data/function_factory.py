import numpy as np
from public.timer import Timer
from numpy.polynomial.chebyshev import chebval
from abc import ABC, abstractmethod
import matplotlib.pyplot as plt

class Generator(ABC):
    def __init__(
            self, 
            num_points: int = 100,
            interval: tuple = (0, 1),
            positive_only: bool = True
    ):
        self.num_points = num_points
        self.interval = interval
        self.positive_only = positive_only

    @abstractmethod
    def generate(self, num_samples:int=1) -> np.ndarray:
        pass

    @staticmethod
    def _softplus(x: np.ndarray) -> np.ndarray:
        # Numerically stable softplus.
        # softplus(x) = log(1 + exp(x)) = log1p(exp(-|x|)) + max(x, 0)
        return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)

    def _to_positive(self, arrays: np.ndarray) -> np.ndarray:
        if not self.positive_only:
            return arrays
        out = self._softplus(arrays)
        return out

    def time_consuming(self, avg_num:int=100) -> float:
        timer = Timer()
        timer.tic()
        self.generate(num_samples=avg_num)
        t = timer.toc()
        return t / avg_num
    
    def plot(self, num_samples:int=1):
        if plt is None:
            raise ModuleNotFoundError('matplotlib is required for plotting')
        arrays = self.generate(num_samples)
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.linspace(*self.interval, self.num_points) # type: ignore
        for array in arrays:
            ax.plot(x, array)
        plt.show()
    
    
class GRF_generator(Generator):
    def __init__(
            self,
            num_points: int = 100,
            interval: tuple = (0, 1),
            l_range: tuple = (0.01, 1),
            scale: float = 2,
            positive_only: bool = True
    ):
        super().__init__(num_points, interval, positive_only)
        self.l_range = l_range
        self.scale = scale

    def generate(self, num_samples:int=1) -> np.ndarray:
        samples = []
        x = np.linspace(*self.interval, self.num_points) # type: ignore
        scaled_eye_matrix = np.eye(self.num_points) * 1e-6
        for i in range(num_samples):
            l = np.random.uniform(*self.l_range)
            X1, X2 = np.meshgrid(x, x)
            Cov = np.exp(-0.5 * (X1 - X2)**2 / l**2)
            L = np.linalg.cholesky(Cov + scaled_eye_matrix)
            u = np.random.randn(self.num_points)
            grf = np.dot(L, u)
            samples.append(grf)
        
        arrays = np.array(samples) * self.scale

        return self._to_positive(arrays)
    
class Chebval_generator(Generator):
    def __init__(
            self,
            num_points: int = 100,
            interval: tuple = (-1, 1),
            max_degree: int = 7,
            max_coeff: float = 1,
            scale: float = 2,
            positive_only: bool = True
    ):
        super().__init__(num_points, interval, positive_only)
        self.max_degree = max_degree
        self.max_coeff = abs(max_coeff)
        self.scale = scale
        self.interval = interval

    def generate(self, num_samples:int=1) -> np.ndarray:
        if num_samples <= 0:
            return np.empty((0, self.num_points), dtype=np.float64)
        samples = []
        x = np.linspace(*self.interval, self.num_points) # type: ignore
        degrees = np.random.randint(1, self.max_degree+1, num_samples)

        for i in range(num_samples):
            degree = degrees[i]
            coeff = np.random.uniform(-self.max_coeff, self.max_coeff, degree+1)
            y = chebval(x, coeff)
            samples.append(y)
        
        arrays = np.array(samples) * self.scale

        return self._to_positive(arrays)


class Piecewise_generator(Generator):
    def __init__(
            self,
            num_points: int = 100,
            interval: tuple = (0, 1),
            max_pieces: int = 3, # number of piecewise points
            max_value: float = 2,
            positive_only: bool = True
    ):
        super().__init__(num_points, interval, positive_only)
        self.max_pieces = max_pieces
        self.max_value = abs(max_value)

    def generate(self, num_samples: int = 1) -> np.ndarray:
        if num_samples <= 0:
            return np.empty((0, self.num_points), dtype=np.float64)
        samples = []
        x = np.linspace(*self.interval, self.num_points) # type: ignore
        num_pieces = np.random.randint(1, self.max_pieces+1, num_samples)

        for i in range(num_samples):
            num_piece = num_pieces[i]
            discontinuity_points = np.sort(np.random.uniform(*self.interval, num_piece)) # type: ignore
            values = np.random.uniform(-self.max_value, self.max_value, num_piece+1)
            index = np.searchsorted(discontinuity_points, x)
            y = values[index]
            samples.append(y)

        arrays = np.array(samples)

        if self.positive_only:
            return np.abs(arrays)

        return arrays
    
def test():
    g = GRF_generator()
    c = Chebval_generator()
    p = Piecewise_generator()
    n = 5
    g.plot(n)
    c.plot(n)
    p.plot(n)

if __name__ == '__main__':
    test()