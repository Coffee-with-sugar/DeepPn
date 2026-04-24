from pathlib import Path

class TrainingLogger:
    def __init__(self, *attrs):
        self.attrs_list = list(attrs)
        for attr in attrs:
            setattr(self, attr, [])

    def update(self, attr_dict: dict):
        assert set(self.attrs_list) == set(attr_dict.keys()), 'The keys of attributes_dict is inconsistent with the attributes of TrainingLogger when updating'
        for k, v in attr_dict.items():
            getattr(self, k).append(v)
            
    def save_log(self, path):
        folder_path = Path('./training_log')
        folder_path.mkdir(exist_ok=True)

        interval = 15
        lines = []
        lines.append(''.join(f'{k:<{interval}}' for k in self.attrs_list))
        cols = [getattr(self, k) for k in self.attrs_list]
        for row_vals in zip(*cols):
            row_str = ''
            for k, v in zip(self.attrs_list, row_vals):
                if k == 'epoch':
                    row_str += f'{int(v):<{interval}}'
                else:
                    row_str += f'{v:<{interval}.4e}'
            lines.append(row_str)
        Path(path).write_text('\n'.join(lines) + '\n')

def test():
    traininglogger = TrainingLogger('epoch', 'loss', 'rel_l2_err')
    import numpy as np
    for i in range(100):
        attr_dict = {'epoch':i, 'loss': np.random.rand(), 'rel_l2_err':np.random.rand()}
        traininglogger.update(attr_dict)
    path = './training_log/test.txt'
    traininglogger.save_log(path)

if __name__ == '__main__':
    test()

        