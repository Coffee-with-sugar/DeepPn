import numpy as np
import jax
import jax.numpy as jnp
from typing import Literal
import pathlib

class Dataloader:
    def __init__(
            self,
            data:str|dict,
            training_ratio: float = 0.8,
            num_samples: int = -1,
            normalize: bool = False,
    ):
        self.dataset = self.get_dataset(data, num_samples=num_samples)
        self.num_samples_total = self.dataset['batches']['sigma_s'].shape[0]
        self.num_samples = self.num_samples_total if num_samples == -1 else num_samples
        self.training_dataset, self.test_dataset = self.split_dataset(self.dataset, training_ratio)
        if normalize:
            self.statistic = self.normalize()

    def get_dataset(self, data:str|dict, num_samples: int) -> dict:
        if type(data) == str:
            abspath = pathlib.Path(data).resolve()
            dataset = np.load(abspath, allow_pickle=True).item()
        else:
            dataset = data
        if num_samples != -1:
            num_samples_total = dataset['batches']['sigma_s'].shape[0] # type: ignore
            indices = np.random.choice(num_samples_total, num_samples, replace=False)
            dataset = self.sample_batch(dataset, indices) # type: ignore
        return dataset # type: ignore
    
    def split_dataset(self, dataset:dict, training_ratio:float) -> tuple[dict, dict]:
        training_num = int(self.num_samples * training_ratio)
        test_num = self.num_samples - training_num
        index = np.random.choice(self.num_samples, self.num_samples, replace=False)
        training_index = index[:training_num]
        test_index = index[training_num:]
        training_dataset = dataset.copy()
        test_dataset = dataset.copy()
        training_dataset['batches'] = {}
        test_dataset['batches'] = {}
        for k, v in dataset['batches'].items():
            training_dataset['batches'][k] = v[training_index]
            test_dataset['batches'][k] = v[test_index]
        return training_dataset, test_dataset

    def get_pipeline(self, batch_size:int, type:Literal['train', 'test'], to_jnp:bool=True):
        if type == 'train':
            dataset = self.training_dataset
        if type == 'test':
            dataset = self.test_dataset
        pipeline = Pipeline(dataset, batch_size, to_jnp) # type: ignore
        return iter(pipeline)
    
    def sample_batch(self, dataset:dict, indices: np.ndarray):
        next_batch = dataset.copy()
        next_batch['batches'] = {}
        for k, v in dataset['batches'].items():
            next_batch['batches'][k] = v[indices]
        return next_batch
    
    def get_statistic(self, dataset):
        statistic = {}
        for k, v in dataset['batches'].items():
            statistic[k] = {}
            if k in ['pn_coefficient', 'pn_marshak_coefficient']:
                statistic[k]['mean'] = np.mean(v, axis=(0, 1))
                statistic[k]['val'] = np.std(v, axis=(0, 1))
            else:
                statistic[k]['mean'] = np.mean(v)
                statistic[k]['val'] = np.std(v)
        return statistic
    
    def normalize(self):
        statistic = self.get_statistic(self.training_dataset)
        for k, v in statistic.items():
            training = self.training_dataset['batches'][k]
            test = self.test_dataset['batches'][k]
            if k in ['pn_coefficient', 'pn_marshak_coefficient']:
                self.training_dataset['batches'][k] = (training - v['mean']) / v['val']

            if k in ['sigma_s', 'sigma_a']:
                self.training_dataset['batches'][k] = (training - v['mean']) / v['val']
                self.test_dataset['batches'][k] = (test - v['mean']) / v['val']
        return statistic

class Pipeline:
    def __init__(
            self,
            dataset: dict,
            batch_size: int,
            to_jnp: bool = True
    ):
        if to_jnp:
            self.dataset = jax.tree_util.tree_map(lambda x: jnp.array(x), dataset)
        else:
            self.dataset = dataset
        self.batch_size = batch_size
        self.num_samples = self.dataset['batches']['sigma_s'].shape[0] 
        self.index_a = 0
        self.indices = np.random.choice(self.num_samples, self.num_samples, replace=False)

    def get_next_batch(self, dataset:dict, indices: np.ndarray):
        next_batch = dataset.copy()
        next_batch['batches'] = {}
        for k, v in dataset['batches'].items():
            next_batch['batches'][k] = v[indices]
        return next_batch

    def __iter__(self):
        return self
    
    def __next__(self):
        if self.batch_size == -1:
            return self.dataset

        if self.index_a + self.batch_size > self.num_samples:
            self.indices = np.random.choice(self.num_samples, self.num_samples, replace=False)
            self.index_a = 0
        self.index_b = self.index_a + self.batch_size
        next_indices = self.indices[self.index_a: self.index_b]
        next_batch = self.get_next_batch(self.dataset, next_indices)
        self.index_a = self.index_b
        return next_batch


def test():
    data_dir = './datasets/dataset.npy'
    dataloader = Dataloader(data_dir)
    pipeline = dataloader.get_pipeline(128, 'train')
    batch = next(pipeline)
    print(batch['batches'].keys())
    
if __name__ == '__main__':
    test()