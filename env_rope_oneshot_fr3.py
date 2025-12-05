import os
import functools
import jax
import jax.numpy as jnp
from datetime import datetime

# Brax & MJX Imports
from brax import envs
from brax.envs import State
from brax.training.agents.ppo import train as ppo
from brax.training.agents.ppo import networks as ppo_networks
from brax.io import model as brax_model
from brax.io import mjcf
import mujoco
from mujoco import mjx

# ==========================================
# 1. 环境定义 (One-Shot + 相对坐标)
# ==========================================
class Fr3CablePull(envs.Env):
    def __init__(self, physics_steps=1000): 
        # ⭐ physics_steps=1000: 
        # 核心逻辑：每次调用 step()，物理引擎会自动跑 1000 步 (2秒)
        # 保证了 "One-Shot" 的特性：一次决策，长时执行
        
        super().__init__()
        # 请确保 xml 文件路径正确
        self.xml_path = "fr3_rope.xml" 
        
        # 加载 MuJoCo 模型
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.model.opt.timestep = 0.002
        
        # 创建 MJX 系统 (将模型转为 JAX 兼容格式)
        self.sys = mjcf.load_model(self.model)
        
        self.physics_steps = physics_steps
        
        # 缓存 Body ID (确保你的 XML 里有这些名字)
        self.box_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box")
        # 假设末端执行器是第7个连杆 (fr3_link7)
        self.ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "fr3_link7")

    def reset(self, rng: jax.Array) -> State:
        # --- 随机初始化逻辑 ---
        # 保持基座不动，随机生成箱子和目标点
        
        rng, key_box = jax.random.split(rng)
        
        # 1. 随机 Box 位置 (基座前方 0.3 - 0.7m 范围)
        box_x = jax.random.uniform(key_box, minval=0.3, maxval=0.7)
        box_y = jax.random.uniform(key_box, minval=-0.3, maxval=0.3)
        
        # 2. 设定目标 Target (相对于 Box 的位置)
        # 例如：任务是把箱子向后拉 0.3 米
        # target_pos = [box_x - 0.3, box_y, 0.05]
        target_pos = jnp.array([box_x - 0.3, box_y, 0.05]) 
        
        # 3. 设置系统初始状态
        qpos = self.sys.qpos0
        qvel = jnp.zeros(self.sys.nv)

        # 修改 Box 的初始位置
        # 注意：你需要确认 box 在 qpos 中的索引位置
        # 这里假设 box 是 XML 中的第二个物体 (紧跟在 7轴机械臂之后)
        # 机械臂(7) -> Box(7, freejoint) -> qpos idx start = 7
        box_qpos_idx = 7 
        initial_box_pos = jnp.array([box_x, box_y, 0.05])
        
        # 将 box 位置写入 qpos
        qpos = qpos.at[box_qpos_idx:box_qpos_idx+3].set(initial_box_pos)

        # 初始化 MJX Pipeline
        data = self.pipeline_init(qpos, qvel)

        # 计算观测
        obs = self._get_obs(data, target_pos)
        
        reward, done = jnp.zeros(2)
        metrics = {
            'dist': 0.0,
            'success': 0.0,
        }
        
        # 将 target_pos 存入 info，以便在 step 中使用
        info = {'target_pos': target_pos}

        return State(data, obs, reward, done, metrics, info)

    def step(self, state: State, action: jax.Array) -> State:
        # --- One-Shot 核心执行 ---
        
        # 1. 动作映射 (-1~1 -> 实际控制范围)
        ctrl_min = self.sys.actuator_ctrlrange[:, 0]
        ctrl_max = self.sys.actuator_ctrlrange[:, 1]
        action = jnp.clip(action, -1.0, 1.0)
        ctrl = ctrl_min + (action + 1.0) * 0.5 * (ctrl_max - ctrl_min)
        
        # 2. 执行物理模拟 (Running 1000 physics steps!)
        # 这里会自动利用 GPU 并行计算
        data = self.pipeline_step(state.pipeline_state, ctrl)
        
        # --- 结算 ---
        target_pos = state.info['target_pos']
        
        # 获取最终 Box 位置
        box_pos = data.xpos[self.box_body_id]
        
        # 计算距离
        final_dist = jnp.linalg.norm(box_pos - target_pos)
        
        # --- 奖励函数 (Reward Shaping) ---
        # 1. 距离奖励 (距离越小，奖励越大)
        reward_dist = 1.0 / (1.0 + 10.0 * final_dist)
        
        # 2. 成功奖励 (阈值 10cm)
        success = jnp.where(final_dist < 0.1, 1.0, 0.0)
        reward_success = success * 10.0 # 成功给大奖
        
        # 3. 惩罚 (可选：动作幅度惩罚，防止乱甩)
        reward_ctrl = -0.01 * jnp.sum(jnp.square(action))
        
        total_reward = reward_dist + reward_success + reward_ctrl

        # 计算下一步观测 (虽然 One-Shot 结束了，但格式上需要返回)
        obs = self._get_obs(data, target_pos)
        
        # ⭐ One-Shot 任务结束标志
        # 设置 done=1.0，告诉 PPO 这个 Episode 结束了，Brax 会自动 Reset
        done = jnp.float32(1.0)

        metrics = {
            'dist': final_dist,
            'success': success,
        }
        
        return state.replace(
            pipeline_state=data, obs=obs, reward=total_reward, done=done, metrics=metrics
        )

    def _get_obs(self, data, target_pos):
        """
        计算观测值 (相对坐标系)
        """
        qpos = data.qpos[:7] # 机械臂关节
        qvel = data.qvel[:7] # 机械臂速度
        
        box_pos = data.xpos[self.box_body_id]
        ee_pos = data.xpos[self.ee_body_id]
        
        # 向量 A: 手 -> 箱子 (Hand to Box)
        vec_ee_to_box = box_pos - ee_pos
        
        # 向量 B: 箱子 -> 目标 (Box to Target)
        vec_box_to_target = target_pos - box_pos
        
        # 拼接 (20维)
        return jnp.concatenate([
            qpos,            # [7]
            qvel,            # [7]
            vec_ee_to_box,   # [3]
            vec_box_to_target# [3]
        ])
    
    @property
    def observation_size(self):
        return 20 # 7+7+3+3

    @property
    def action_size(self):
        return 7
        # ==========================================
# 2. 训练配置 & 主函数 (包含并行训练逻辑)
# ==========================================

# 注册环境
# 注意：physics_steps=1000 在这里被传入
envs.register_environment('fr3_cable', lambda: Fr3CablePull(physics_steps=1000))

def train():
    # 打印设备信息 (确保是用 GPU)
    print(f"🔥 Training on Devices: {jax.devices()}")

    # 定义训练参数
    train_fn = functools.partial(
        ppo.train,
        num_timesteps=100_000_000,      # 总训练步数
        num_evals=20,                   # 评估次数
        reward_scaling=1,               # 奖励缩放
        episode_length=1,               # ⭐ One-Shot: 每个 Episode 只有 1 步
        normalize_observations=True,    # 开启观察值标准化 (非常重要!)
        action_repeat=1,                
        unroll_length=5,                # 每次更新收集 5 个数据点
        num_minibatches=32,             
        num_updates_per_batch=4,        # PPO epoch
        discounting=0.99,
        learning_rate=3e-4,
        entropy_cost=1e-2,              # 熵正则化，鼓励探索
        
        # ⭐⭐⭐ 并行训练核心配置 ⭐⭐⭐
        num_envs=2048,                  # 并行环境数：同时运行 2048 个机械臂!
        batch_size=1024,                # 批次大小
        seed=42
    )

    print("🚀 开始并行训练 (One-Shot Mode)...")
    
    # 进度回调函数
    def progress(num_steps, metrics):
        print(f"Step: {num_steps}, Reward: {metrics['eval/episode_reward']:.3f}, Success: {metrics['eval/episode_success']:.3f}")

    # 开始训练
    # 这里的 make_inference_fn 会自动处理 params 的保存结构
    make_inference_fn, params, _ = train_fn(
        environment=envs.get_environment('fr3_cable'),
        progress_fn=progress
    )

    print("✅ 训练完成!")

    # 保存模型参数
    model_path = "mjx_ppo_params"
    print(f"💾 保存参数到: {model_path}")
    brax_model.save_params(model_path, params)
    
    return make_inference_fn, params

if __name__ == "__main__":
    train()
