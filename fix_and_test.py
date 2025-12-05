import os

# ==========================================
# 1. 显卡配置 (火力全开 + 防死锁)
# ==========================================
# ❌ [关键] 删除了禁用 autotune 的代码，让显卡全速运行
# os.environ['XLA_FLAGS'] = ... 

# ✅ 保留显存优化，防止 OOM
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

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
import mujoco
from mujoco import mjx

# ✅ 强制使用 float32，避免 RTX 30系列在自动调优时死锁
jax.config.update("jax_default_matmul_precision", "float32")

# ==========================================
# 2. 环境定义 (Fr3 拉箱子)
# ==========================================
class Fr3CablePull(envs.Env):
    def __init__(self, physics_steps=50): 
        # ⭐ 技巧：这里只跑 50 步 (0.1秒)
        # 我们会在训练配置里用 action_repeat=20 来凑齐 1000 步 (2秒)
        # 这样编译极其快，运行也不会卡顿
        super().__init__()
        self.xml_path = "fr3_rope.xml" 
        
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.model.opt.timestep = 0.002
        self.sys = mjx.put_model(self.model)
        self.physics_steps = physics_steps
        
        self.box_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box")
        self.ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "fr3_link7")
        self.base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")

    @property
    def backend(self) -> str:
        return 'mujoco'

    def pipeline_init(self, qpos, qvel):
        data = mjx.make_data(self.sys)
        data = data.replace(qpos=qpos, qvel=qvel)
        return mjx.kinematics(self.sys, data)

    def pipeline_step(self, data, ctrl):
        data = data.replace(ctrl=ctrl)
        def f(data, _):
            return mjx.step(self.sys, data), None
        # 这里只跑 50 步，显卡毫无压力
        data, _ = jax.lax.scan(f, data, None, self.physics_steps)
        return data

    def reset(self, rng: jax.Array) -> State:
        rng, key_box = jax.random.split(rng)
        
        # 随机箱子位置 [1.0, 2.0] -> 刚性连杆长度自适应
        box_x = jax.random.uniform(key_box, minval=1.0, maxval=2.0)
        box_y = jax.random.uniform(key_box, minval=-0.5, maxval=0.5)
        
        base_pos = jnp.array([0.0, 0.0]) 
        box_pos = jnp.array([box_x, box_y, 0.15])
        # 任务目标：相对于箱子初始位置，向前 0.8 米
        target_pos = box_pos + jnp.array([0.8, 0.0, 0.0])
        
        qpos = self.sys.qpos0
        qvel = jnp.zeros(self.sys.nv)
        qpos = qpos.at[0].set(base_pos[0])
        qpos = qpos.at[1].set(base_pos[1])
        
        box_qpos_idx = 9
        qpos = qpos.at[box_qpos_idx:box_qpos_idx+3].set(box_pos)

        data = self.pipeline_init(qpos, qvel)
        obs = self._get_obs(data, target_pos)
        
        reward, done = jnp.zeros(2)
        metrics = {'dist': 0.0, 'success': 0.0}
        info = {'target_pos': target_pos}

        return State(data, obs, reward, done, metrics, info)

    def step(self, state: State, action: jax.Array) -> State:
        ctrl_min = self.sys.actuator_ctrlrange[:, 0]
        ctrl_max = self.sys.actuator_ctrlrange[:, 1]
        action = jnp.clip(action, -1.0, 1.0)
        ctrl = ctrl_min + (action + 1.0) * 0.5 * (ctrl_max - ctrl_min)
        
        # 物理模拟 (50步)
        data = self.pipeline_step(state.pipeline_state, ctrl)
        
        target_pos = state.info['target_pos']
        box_pos = data.xpos[self.box_body_id]
        final_dist = jnp.linalg.norm(box_pos - target_pos)
        
        reward_dist = jnp.exp(-2.0 * final_dist)
        success = jnp.where(final_dist < 0.15, 1.0, 0.0)
        reward_ctrl = -0.001 * jnp.sum(jnp.square(action))
        
        total_reward = reward_dist + (success * 20.0) + reward_ctrl

        obs = self._get_obs(data, target_pos)
        
        # ⭐ 注意：这里 done=0，让 Brax 接管循环
        # 因为我们用了 action_repeat=20，Brax 会自动帮我们把 reward 累加起来
        # 这比直接一步到位不仅更稳定，还能提供更密集的奖励信号（Dense Reward）
        done = jnp.float32(0.0)

        metrics = state.metrics
        metrics['dist'] = final_dist
        metrics['success'] = success
        
        return state.replace(
            pipeline_state=data, obs=obs, reward=total_reward, done=done, metrics=metrics
        )

    def _get_obs(self, data, target_pos):
        qpos_arm = data.qpos[2:9] 
        qvel_arm = data.qvel[2:9]
        box_pos = data.xpos[self.box_body_id]
        ee_pos = data.xpos[self.ee_body_id]
        base_pos = jnp.array([data.qpos[0], data.qpos[1], 0.0])
        
        return jnp.concatenate([
            qpos_arm, qvel_arm, 
            box_pos - ee_pos, 
            target_pos - box_pos, 
            box_pos - base_pos
        ])
    
    @property
    def observation_size(self): return 23 
    @property
    def action_size(self): return 7

# ==========================================
# 3. 训练配置 (黄金参数)
# ==========================================

if 'fr3_cable' in envs._envs:
    del envs._envs['fr3_cable']
# 注册环境：每次只跑 50 步
envs.register_environment('fr3_cable', lambda: Fr3CablePull(physics_steps=50))

def train():
    print(f"🔥 Training on Devices: {jax.devices()}")

    train_fn = functools.partial(
        ppo.train,
        # 增加总步数：动力学任务需要较多样本，5000万步起步
        num_timesteps=50_000_000,      
        num_evals=20,
        reward_scaling=1,
        
        # ⭐⭐ 核心魔法：动作重复 ⭐⭐
        # 逻辑上：Episode长度 = 1 (One-Shot)
        # 物理上：20次重复 * 50步物理 = 1000步物理 (2秒)
        # 效果等同于 One-Shot，但避开了 1000 步的大编译，且利用了 Dense Reward
        episode_length=1,              
        action_repeat=20, 
        
        normalize_observations=True,    
        # Batch 对齐计算: 128env * 8unroll / 4mini = 256
        unroll_length=8, 
        num_minibatches=4,
        num_updates_per_batch=4,
        discounting=0.99,
        learning_rate=3e-4,
        entropy_cost=1e-2,
        
        num_envs=128,                   
        batch_size=256,
        seed=42
    )

    print("🚀 开始训练 (Smart One-Shot: Autotune ON, 50 steps x 20 repeats)...")
    
    def progress(num_steps, metrics):
        print(f"Step: {num_steps}, Reward: {metrics['eval/episode_reward']:.3f}, Success: {metrics['eval/episode_success']:.3f}")

    make_inference_fn, params, _ = train_fn(
        environment=envs.get_environment('fr3_cable'),
        progress_fn=progress
    )

    print("✅ 训练完成!")
    brax_model.save_params("mjx_ppo_params", params)
    return make_inference_fn, params

if __name__ == "__main__":
    train()

