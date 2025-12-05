import os
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
# 【关键修改 1】导入 Monitor 包装器
from stable_baselines3.common.monitor import Monitor

# 导入环境 (假设文件名是 env_cable_pull_oneshot.py)
# 注意：你需要确保 env_cable_pull_oneshot.py 在同一目录下
try:
    from env_cable_pull_oneshot import CablePullEnvOneShot
except ImportError:
    print("错误：找不到 env_cable_pull_oneshot.py，请确保该文件在当前目录下。")
    exit()

# XML 路径
XML_PATH = "neu_rope.xml"

class CablePullLogCallback(BaseCallback):
    """
    记录 '成功率' 和 '距离误差' 的回调函数。
    """
    def __init__(self, verbose=0):
        super(CablePullLogCallback, self).__init__(verbose)
        self.success_buffer = []
        self.dist_buffer = []

    def _on_step(self) -> bool:
        for info in self.locals['infos']:
            if 'success' in info:
                self.success_buffer.append(info['success'])
            if 'dist' in info:
                self.dist_buffer.append(info['dist'])
        return True

    def _on_rollout_end(self) -> None:
        if len(self.success_buffer) > 0:
            success_rate = np.mean(self.success_buffer)
            mean_dist = np.mean(self.dist_buffer)
            self.logger.record("custom/success_rate", success_rate)
            self.logger.record("custom/mean_dist", mean_dist)
            self.success_buffer = []
            self.dist_buffer = []

def make_env():
    def _init():
        # 创建环境实例
        env = CablePullEnvOneShot(xml_path=XML_PATH, render_mode=None)
        
        # 【关键修改 2】用 Monitor 包裹环境
        # 这会自动统计 episode_reward 和 episode_length 并发送给 TensorBoard
        # 如果你想保存训练日志到文件，可以传入 filename 参数，例如 Monitor(env, "./logs/env_log")
        env = Monitor(env) 
        
        return env
    return _init

def evaluate_model(model, n_eval_episodes=10):
    # 评估时也建议加上 Monitor，虽然这里只是为了打印，不影响训练日志
    eval_env = CablePullEnvOneShot(xml_path=XML_PATH, render_mode=None)
    success_flags = []
    final_dists = []

    print("\n----- 正在评估模型表现 -----")
    for ep in range(n_eval_episodes):
        obs, info = eval_env.reset()
        done = False
        last_info = {}

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
            last_info = info

        success = bool(last_info.get("success", False))
        dist = float(last_info.get("dist", 100.0))
        success_flags.append(1.0 if success else 0.0)
        final_dists.append(dist)
        
        if ep < 3:
            print(f"Eval Ep {ep}: 距离={dist:.4f}m, 成功={success}")

    eval_env.close()
    
    avg_success = np.mean(success_flags)
    avg_dist = np.mean(final_dists)
    print(f"评估总结: 平均成功率 {avg_success*100:.1f}%, 平均距离 {avg_dist:.4f}m")
    print("---------------------------\n")


if __name__ == "__main__":
    # 创建日志目录（可选，如果你想让 Monitor 保存 CSV 数据）
    os.makedirs("./logs/", exist_ok=True)

    # 1. 创建环境 (现在包含了 Monitor)
    env = DummyVecEnv([make_env()])

    # 2. 初始化 Callback
    callback = CablePullLogCallback()

    # 3. 定义模型
    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        learning_rate=0.0005,
        n_steps=256,        
        batch_size=64,       
        tensorboard_log="./ppo_cable_oneshot_tb",
        device="auto"
    )

    # 4. 开始训练
    print("开始训练 One-Shot 模型 (包含奖励曲线记录)...")
    # 注意：新的运行会在 tensorboard 中产生一个新的文件夹（如 PPO_2, PPO_3...）
    model.learn(total_timesteps=100_000, callback=callback)

    # 5. 保存模型
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "ppo_cable_oneshot_monitored")
    model.save(model_path)
    print(f"训练完成！模型已保存到: {model_path}")

    # 6. 训练后评估
    evaluate_model(model, n_eval_episodes=20)
