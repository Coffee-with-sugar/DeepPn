import dataclasses

@dataclasses.dataclass
class Data_config:
    random_seed = 0

    nx = 50
    nv = 100
    n_marshak = (15, 29)
    marshak_nv_integral = max(50, max(n_marshak) + 1)
    marshak_tol = 1e-5
    num_samples = 5000
    filter_threshold = None
    data_path = './datasets/' + f'dataset'

    sigma = dict(
        GRF = dict(
            proportion = None,
            l_range = (0.2, 0.8),
            scale = 2,
        ),
        chebval = dict(
            proportion = None,
            max_degree = 4,
            max_coeff = 2.0,
            scale = 2
        ),
        piecewise = dict(
            proportion = 1.,
            max_pieces = 1, # number of interruption
            max_value = 1
        )
    )

    f_bdy = dict(
        GRF = dict(
            proportion = 0.6,
            l_range = (0.2, 0.8),
            scale = 2,
        ),
        chebval = dict(
            proportion = 0.3,
            max_degree = 4,
            max_coeff = 1.5,
            scale = 2
        ),
        piecewise = dict(
            proportion = 0.1,
            max_pieces = 1,
            max_value = 2
        )
    )

def get_data_config():
    cfg = Data_config()
    sigma_proportion_list = [cfg.sigma[k]['proportion'] for k in ['GRF', 'chebval', 'piecewise'] if cfg.sigma[k]['proportion'] is not None]
    f_bdy_proportion_list = [cfg.f_bdy[k]['proportion'] for k in ['GRF', 'chebval', 'piecewise'] if cfg.f_bdy[k]['proportion'] is not None]
    assert abs(sum(sigma_proportion_list) - 1) < 1e-6, 'the summation of the propotion of sigma function type must be equal to 1' # type: ignore

    assert abs(sum(f_bdy_proportion_list) - 1) < 1e-6, 'the summation of the propotion of boundary function type must be equal to 1' # type: ignore
    return cfg

