from mionet.config import get_config
from mionet.model import MIONet
import jax
import jax.numpy as jnp
from flax import nnx
import numpy as np
import optax
from public.timer import Timer
from public import utils
from public.dataloader import Dataloader
from public.traininglogger import TrainingLogger

def run_train():
    cfg = get_config()
    np.random.seed(cfg.random_seed)
    timer = Timer(epochs=cfg.epochs) 
    dataloader = Dataloader(cfg.data_path, training_ratio=cfg.train_ratio, num_samples=cfg.num_samples)
    pipeline_train = dataloader.get_pipeline(cfg.batch_size, 'train')
    pipeline_test = dataloader.get_pipeline(cfg.num_eval, 'test')
    loss_traininglogger = TrainingLogger('epoch', 'loss')
    eval_traininglogger = TrainingLogger('epoch', 'loss', 'train_l2', 'test_l2')

    def loss_fn(model, batch):
        batches = batch['batches']
        predict = model.get_f_matrix(batches['sigma_s'], batches['sigma_a'], batches['fl'], batches['fr'])
        residual = jnp.mean((predict - batches['f']) ** 2)
        return residual
    
    @nnx.jit
    def train_step(model, batch, optimizer):
        loss, grad = nnx.value_and_grad(loss_fn)(model, batch)
        optimizer.update(model, grad)
        return loss
    
    @nnx.jit
    def eval_fn(model, batch):
        batches = batch['batches']
        f_predict = model.get_f_matrix(batches['sigma_s'], batches['sigma_a'], batches['fl'], batches['fr'])
        rel_l2_err = jnp.mean(jnp.sqrt(jnp.mean((f_predict - batches['f'])**2, axis=(1, 2))) / jnp.sqrt(jnp.mean(batches['f']**2, axis=(1, 2))))
        return rel_l2_err
        

    def train():
        model = MIONet(cfg)
        optimizer = nnx.Optimizer(model, optax.adamw(learning_rate=cfg.lr), wrt=nnx.Param)
        print('Start training MIONet')
        for epoch in range(cfg.epochs + 1):
            timer.start_epoch()
            batch = next(pipeline_train)
            loss = train_step(model, batch, optimizer)
            timer.end_epoch()
            if epoch % 100 == 0:
                loss_traininglogger.update({'epoch':epoch, 'loss':loss})

            if epoch % 1000 == 0:
                train_l2 = eval_fn(model, batch)
                test_l2 = eval_fn(model, next(pipeline_test))

                eval_traininglogger.update({
                    'epoch': epoch,
                    'loss': loss,
                    'train_l2': train_l2,
                    'test_l2': test_l2
                })

                print(f'epoch: {epoch}, loss: {loss:.4e}, train_l2: {train_l2:.4e}, test_l2: {test_l2:.4e}, time_per_epoch: {timer.time_per_epoch_latest:.4e}, remaining_time: {timer.calculate_remaining_time()/60:.2f}min')
            if epoch % 5000 == 0 and epoch != 0:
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
        path = cfg.fig_path
    )
    
if __name__ == '__main__':
    run_train()






            
