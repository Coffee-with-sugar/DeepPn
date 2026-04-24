import numpy as np
import jax
import jax.numpy as jnp
from typing import Callable, Any
import pathlib
import orbax.checkpoint as ocp
from flax import nnx
import shutil
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, MultipleLocator

def save_model(model, path):
    folder_path = pathlib.Path('./trained_models')
    folder_path.mkdir(exist_ok=True)
    abs_path = pathlib.Path(path).resolve()
    if abs_path.exists():
        shutil.rmtree(abs_path)
    ckpt = ocp.StandardCheckpointer()
    state = nnx.state(model)
    ckpt.save(abs_path, state)
    ckpt.wait_until_finished()
    print(f'model has been saved to path: {path}')

def load_model(path, model):
    path = pathlib.Path(path).resolve()
    ckpt = ocp.StandardCheckpointer()
    state = ckpt.restore(path, target=nnx.state(model))
    nnx.update(model, state)
    print(f'model has been restored from path: {path}')
    return model

def surface_matrix(
        z: np.ndarray,
        x: tuple = (0, 1),
        y: tuple = (-1, 1)
):
    
    shape = z.shape
    nx = shape[0]
    ny = shape[1]
    x = np.linspace(x[0], x[1], nx)
    y = np.linspace(y[0], y[1], ny)
    X, Y = np.meshgrid(x, y, indexing='xy')
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, z.T, cmap='viridis')
    fig.colorbar(surf)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    plt.show()

def plot_loss_err(loss_epochs, loss_ls, eval_epochs, training_rel_l2, test_rel_l2, train_marshak_rel_l2=None, test_marshak_rel_l2=None, path=None):
    fig = plt.figure(figsize=(8, 3), dpi=300)
    ax1 = fig.add_subplot(1, 2, 1)
    color1 = "#00C8FF"
    color2 = "#FF00FF"
    color3 = '#00FF00'
    color4 = '#FF8000'

    ax1.semilogy(loss_epochs, loss_ls, color=color1, linewidth=0.8, label='loss', zorder=3)
    ax1.yaxis.set_major_formatter(LogFormatterMathtext())
    ax1.xaxis.set_major_locator(MultipleLocator(5000)) 
    ax1.set_xlabel('epoch')
    ax1.set_ylabel('loss (Log Scale)')
    ax1.tick_params(axis='both', which='major', direction='in', length=5, width=0.8, color='#666', labelsize=11)
    ax1.tick_params(axis='both', which='minor', direction='in', length=2.5, width=0.5, color='#999')
    ax1.legend(frameon=False, loc='upper right', fontsize=11)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(eval_epochs, training_rel_l2, color=color2, linewidth=0.8, marker='s', markersize=2, label='training_sn')
    ax2.plot(eval_epochs, test_rel_l2, color=color1, linewidth=0.8, marker='D', markersize=2, label='test_sn')
    if train_marshak_rel_l2 is not None and test_marshak_rel_l2 is not None:
        ax2.plot(eval_epochs, train_marshak_rel_l2, color=color4, linewidth=0.8, marker='s', markersize=2, label='train_pn')
        ax2.plot(eval_epochs, test_marshak_rel_l2, color=color3, linewidth=0.8, marker='D', markersize=2, label='test_pn')
    ax2.xaxis.set_major_locator(MultipleLocator(5000))
    ax2.set_xlabel('epoch')
    ax2.set_ylabel('relative l2 error')
    ax2.tick_params(axis='both', which='major', direction='in', length=5, width=0.8, color='#666', labelsize=11)
    ax2.tick_params(axis='both', which='minor', direction='in', length=2.5, width=0.5, color='#999')
    ax2.legend(frameon=False, loc='upper right', fontsize=11)

    plt.tight_layout()
    if path:
        folder_path = pathlib.Path('./figs')
        folder_path.mkdir(exist_ok=True)
        fig.savefig(path)

    plt.show()

def test0():
    # 1. 设置参数
    total_epochs = 20000
    start_loss = 1.0
    end_loss = 5e-5
    
    # 2. 生成 Epoch 数据
    epochs = np.arange(1, total_epochs + 1)
    
    # 3. 模拟 Loss 曲线
    decay_factor = (end_loss / start_loss) ** (epochs / total_epochs)
    noise = np.random.lognormal(mean=0, sigma=0.05, size=total_epochs)
    loss_ls = start_loss * decay_factor * noise
    loss_ls = np.clip(loss_ls, 1e-10, None)

    # 4. 模拟评估数据 (每 100 epoch)
    eval_interval = 100
    eval_epochs = np.arange(eval_interval, total_epochs + 1, eval_interval)
    eval_indices = eval_epochs - 1 
    base_error = loss_ls[eval_indices]
    
    # --- 生成 SN 数据 (原有) ---
    training_rel_l2 = base_error * np.random.lognormal(mean=-0.1, sigma=0.05, size=len(eval_epochs))
    test_rel_l2 = base_error * 1.2 * np.random.lognormal(mean=0, sigma=0.08, size=len(eval_epochs))

    # --- 生成 Marshak (PN) 数据 (新增) ---
    # 假设 PN 方法的误差趋势与 SN 相似，但基准值略高 (例如高 30%)
    # 你可以调整 mean_offset 来改变两条新线的相对位置
    pn_offset = 1.3  # PN 误差比 SN 高 30%
    
    # 训练集 (PN)
    train_marshak_rel_l2 = base_error * pn_offset * np.random.lognormal(mean=-0.1, sigma=0.06, size=len(eval_epochs))
    
    # 测试集 (PN) - 泛化间隙更大一点
    test_marshak_rel_l2 = base_error * pn_offset * 1.25 * np.random.lognormal(mean=0, sigma=0.09, size=len(eval_epochs))

    # 5. 调用绘图函数
    print(f"生成数据完成：")
    print(f"  - 训练轮次: {total_epochs}")
    print(f"  - Loss 范围: {loss_ls[0]:.4f} -> {loss_ls[-1]:.4e}")
    print(f"  - 评估点数: {len(eval_epochs)}")
    print(f"  - 包含线条: Train(SN), Test(SN), Train(PN), Test(PN)")
    
    # 确保路径合法，这里保存到当前目录下的 figs 文件夹
    plot_loss_err(
        epochs, 
        loss_ls, 
        eval_epochs, 
        training_rel_l2, 
        test_rel_l2, 
        train_marshak_rel_l2, 
        test_marshak_rel_l2, 
        path='./figs/test0_4lines.png'
    )

if __name__ == '__main__':
    test0()