from deeppn.config import get_config
from deeppn.model import DeepPn
import jax
import jax.numpy as jnp
from flax import nnx
import numpy as np
import optax
from public.timer import Timer
import matplotlib.pyplot as plt
from public import utils
from public.dataloader import Dataloader
from public.traininglogger import TrainingLogger

def run_train():
    cfg = get_config()
    np.random.seed(cfg.random_seed)

    timer = Timer(epochs=cfg.epochs)
    dataloader = Dataloader(cfg.data_path, cfg.training_ratio, cfg.num_samples)
    pipeline_train = dataloader.get_pipeline(cfg.batch_size, 'train') 
    pipeline_test = dataloader.get_pipeline(cfg.num_eval, 'test')
    loss_traininglogger = TrainingLogger('epoch', 'loss')
    eval_traininglogger = TrainingLogger('epoch', 'loss', 'train_l2', 'test_l2', 'train_m_l2', 'test_m_l2')
    
    def loss_fn(model, batch):
        x = batch['grids']['x'][:, None]
        batches = batch['batches']
        pn_coeff = batches[f'p{cfg.n}_marshak_coefficient']
        def model_op(x, sigma_s, sigma_a, fl, fr):
            return model(x, sigma_s, sigma_a, fl, fr)
        predict = nnx.vmap(nnx.vmap(model_op, in_axes=(0, None, None, None, None)), in_axes=(None, 0, 0, 0, 0))(x, batches['sigma_s'], batches['sigma_a'], batches['fl'], batches['fr'])
        residual = jnp.mean((predict - pn_coeff) ** 2)
        return residual

    @nnx.jit
    def eval_fn(model, batch):
        batches = batch['batches']

        def model_op(sigma_s, sigma_a, fl, fr):
            return model.get_f_matrix(sigma_s, sigma_a, fl, fr)
        
        f_predict = nnx.vmap(model_op)(batches['sigma_s'], batches['sigma_a'], batches['fl'], batches['fr'])

        def get_rel_l2_err(predict, label):
            rel_l2_err = jnp.mean(jnp.sqrt(jnp.mean((predict - label)**2, axis=(1, 2))) / jnp.sqrt(jnp.mean(label**2, axis=(1, 2))))
            return rel_l2_err
        
        rel_l2_err = get_rel_l2_err(f_predict, batches['f'])
        rel_l2_marshak = get_rel_l2_err(f_predict, batches[f'p{cfg.n}_marshak_matrix'])
    
        return rel_l2_err, rel_l2_marshak

    @nnx.jit
    def train_step(model, batch, optimizer):
        loss, grad = nnx.value_and_grad(loss_fn)(model, batch)
        optimizer.update(model, grad)
        return loss
    
    def train():
        model = DeepPn(cfg)
        optimizer = nnx.Optimizer(model, optax.adamw(learning_rate=cfg.lr), wrt=nnx.Param)
        print(f'Strat training DeepPn(P{cfg.n})')
        for epoch in range(cfg.epochs + 1):
            timer.start_epoch()
            batch = next(pipeline_train)
            loss = train_step(model, batch, optimizer)
            timer.end_epoch()

            if epoch % 100 == 0:
                loss_traininglogger.update({'epoch': epoch, 'loss': loss})

            if epoch % 1000 == 0:
                eval_batch = next(pipeline_test)
                train_l2, train_m_l2 = eval_fn(model,batch)
                test_l2, test_m_l2 = eval_fn(model, eval_batch)
                eval_traininglogger.update({
                        'epoch':epoch,
                        'loss': loss,
                        'train_l2': train_l2,
                        'test_l2': test_l2,
                        'train_m_l2': train_m_l2,
                        'test_m_l2': test_m_l2
                    })
                print(f'epoch: {epoch}, loss: {loss:.4e}, train_l2: {train_l2:.4e}, test_l2: {test_l2:.4e}, train_m_l2: {train_m_l2:.4e}, test_m_l2: {test_m_l2:.4e}, time_per_epoch: {timer.time_per_epoch_latest:.4e}, remaining_time: {timer.calculate_remaining_time()/60:.2f}min')

            if epoch % 10000 == 0 and epoch != 0:
                jax.clear_caches()
        return model

    model = train()
    utils.save_model(model, cfg.model_path)
    eval_traininglogger.save_log(cfg.log_path)
    utils.plot_loss_err(
        getattr(loss_traininglogger, 'epoch'),
        getattr(loss_traininglogger, 'loss'),
        getattr(eval_traininglogger, 'epoch')[1:],
        getattr(eval_traininglogger, 'train_l2')[1:],
        getattr(eval_traininglogger, 'test_l2')[1:],
        getattr(eval_traininglogger, 'train_m_l2')[1:],
        getattr(eval_traininglogger, 'test_m_l2')[1:],
        cfg.fig_path
    ) 

if __name__ == '__main__':
    run_train()






            
