import time
from typing import Optional

class Timer:
    def __init__(
            self,
            epochs: Optional[int] | bool = None
    ):
        self.time = time.time()
        if epochs:
            self.epochs = epochs
            self.epoch = 0
            self.cumulative_epoch_time = 0

    def tic(self):
        self.time = time.time()

    def toc(self):
        elapsed_time = time.time() - self.time
        self.latest_elapsed_time = elapsed_time
        return elapsed_time
    
    def start_epoch(self):
        self.time_epoch_start = time.time()

    def end_epoch(self):
        time_per_epoch = time.time() - self.time_epoch_start
        self.epoch += 1
        self.time_per_epoch_latest = time_per_epoch
        self.cumulative_epoch_time += time_per_epoch if self.epochs != 1 else 0
        self.time_per_epoch_avg = self.cumulative_epoch_time / self.epoch

    def calculate_total_time(self):
        assert self.epochs, 'parameters \'epochs\' didn\'t be given when Timer was created'
        assert self.time_per_epoch_avg, 'method \'start_epoch()\' and \'end_epoch()\' should be used before method \'calculate_total_time()\''
        total_time = self.time_per_epoch_avg * self.epochs
        self.total_time = total_time
        return total_time
    
    def calculate_remaining_time(self):
        assert self.epochs, 'parameters \'epochs\' didn\'t be given when Timer was created'
        assert self.time_per_epoch_avg, 'method \'start_epoch()\' and \'end_epoch()\' should be used before method \'calculate_total_time()\''
        remaining_time = (self.epochs - self.epoch) * self.time_per_epoch_avg
        return remaining_time

    def __enter__(self):
        self.time = time.time()
        return self

    def __exit__(self, *args):
        print(f'elapsed time: {time.time() - self.time:.4e}s')

def test():
    def f(x, y):
        time.sleep(0.01)
        return x + y
    
    epochs = 1000
    timer = Timer(epochs)
    for epoch in range(epochs):
        timer.start_epoch()
        f(1, 2)
        timer.end_epoch()
        if epoch % 100 == 0:
            print(f'total_time: {timer.calculate_total_time():.4e}, remaining time: {timer.calculate_remaining_time():.4e}, epoch_time_latest: {timer.time_per_epoch_latest:.4e}')

if __name__ == '__main__':
    test()