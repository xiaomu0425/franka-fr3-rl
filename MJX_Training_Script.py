import os
import functools
import jax
import jax.numpy as jnp
from datetime import datetime

# Brax & MJX Imports
from brax import envs
from brax.envs import State
from brax.training.agents.ppo import train as ppo
from brax.io import model as brax_model
import mujoco
from mujoco import mjx

# ==========================================
# 0. 环境配置 (GPU强制设置)
# ==========================================
os.environ['JAX_PLATFORM_NAME'] = 'gpu'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['XLA_FLAGS'] = (
    '--xla_gpu_autotune_level=0 ' 
    '--xla_gpu_enable_cudnn_fmha=false ' 
    '--xla_gpu_strict_conv_algorithm_picker=false'
)

# ==========================================
# 1. 环境定义 (Fr3 拉箱子 - 稳定版)
# ==========================================
class Fr3CablePull(envs.Env):
    def __init__(self, physics_steps=300): 
        super().__init__()
        self.xml_path = "fr3_rope.xml" 
        
        # 加载模型
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.model.opt.timestep = 0.002
        
        # [优化] 增加物理求解器迭代次数，提高刚性约束的稳定性
        self.model.opt.iterations = 30 
        self.model.opt.ls_iterations = 6

        self.sys = mjx.put_model(self.model)
        self.physics_steps = physics_steps
        
        # 缓存 Body ID
        self.box_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box")
        self.ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "fr3_link7")
        self.base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")

    @property
    def backend(self) -> str:
        return 'mujoco'

    # [核心修复 1] 物理预热 (Warmup)
    # 初始化时先跑一段，消化掉巨大的初始约束力
    def pipeline_init(self, qpos, qvel):
        data = mjx.make_data(self.sys)
        data = data.replace(qpos=qpos, qvel=qvel)
        data = mjx.kinematics(self.sys, data)
        
        # 定义一个空动作的 step 函数
        def warmup_step(data, _):
            return mjx.step(self.sys, data), None

        # 预热 50 步，让物体自然下落/弹回到约束位置
        # 此时不计算 Reward，仅仅为了物理稳定
        data, _ = jax.lax.scan(warmup_step, data, None, 50)
        return data

    def pipeline_step(self, data, ctrl):
        data = data.replace(ctrl=ctrl)
        def f(data, _):
            return mjx.step(self.sys, data), None
        data, _ = jax.lax.scan(f, data, None, self.physics_steps)
        return data

    def reset(self, rng: jax.Array) -> State:
        rng, key_box = jax.random.split(rng)
        
        # --- 随机初始化 ---
        box_x = jax.random.uniform(key_box, minval=1.0, maxval=2.0)
        box_y = jax.random.uniform(key_box, minval=-0.5, maxval=0.5)
        
        base_pos = jnp.array([0.0, 0.0]) 
        
        # [核心修复 2] 抬高初始高度
        # 防止 0.15 的高度导致箱子一半卡在地里 (假设箱子高0.2m, 中心就是0.1m)
        # 抬高到 0.3m 让它自然掉落，避免穿模爆炸
        box_pos = jnp.array([box_x, box_y, 0.3]) 
        
        target_pos = box_pos + jnp.array([0.8, 0.0, 0.0])
        
        # --- 设置 qpos ---
        qpos = self.sys.qpos0
        qvel = jnp.zeros(self.sys.nv)
        
        # 设置基座
        qpos = qpos.at[0].set(base_pos[0])
        qpos = qpos.at[1].set(base_pos[1])
        
        # 设置箱子 (假设 joint 类型是 free，占用 7 个数，或者 slide 占用 3 个数，这里按你的代码逻辑)
        # 警告：如果箱子是 free joint，qpos 应该是 [pos(3), quat(4)] 共 7 位
        # 这里假设你的 xml 里箱子是 slide/hinge 组合或者只有 pos
        box_qpos_idx = 9 
        qpos = qpos.at[box_qpos_idx:box_qpos_idx+3].set(box_pos)

        # 物理初始化 (包含 Warmup)
        data = self.pipeline_init(qpos, qvel)

        obs = self._get_obs(data, target_pos)
        
        reward, done = jnp.zeros(2)
        metrics = {'dist': 0.0, 'success': 0.0}
        info = {'target_pos': target_pos}

        return State(data, obs, reward, done, metrics, info)

    def step(self, state: State, action: jax.Array) -> State:
        # 1. 动作映射
        ctrl_min = self.sys.actuator_ctrlrange[:, 0]
        ctrl_max = self.sys.actuator_ctrlrange[:, 1]
        action = jnp.clip(action, -1.0, 1.0)
        ctrl = ctrl_min + (action + 1.0) * 0.5 * (ctrl_max - ctrl_min)
        
        # 2. 物理模拟
        data = self.pipeline_step(state.pipeline_state, ctrl)
        
        # --- 结算 ---
        target_pos = state.info['target_pos']
        box_pos = data.xpos[self.box_body_id]
        
        # 计算距离
        final_dist = jnp.linalg.norm(box_pos - target_pos)
        
        # 奖励设计
        reward_dist = jnp.exp(-2.0 * final_dist)
        success = jnp.where(final_dist < 0.15, 1.0, 0.0)
        reward_success = success * 20.0
        reward_ctrl = -0.001 * jnp.sum(jnp.square(action))
        
        total_reward = reward_dist + reward_success + reward_ctrl

        # [核心修复 3] NaN 熔断机制
        # 检查 qpos 是否包含 NaN (物理爆炸)
        is_nan = jnp.any(jnp.isnan(data.qpos))
        
        # 如果炸了：Obs 置零，Reward 给惩罚，Done 置 1
        # 这样 PPO 收到的是一个很差的负分，而不是 NaN，从而可以继续更新梯度
        obs = self._get_obs(data, target_pos)
        obs = jnp.where(jnp.isnan(obs), 0.0, obs)
        
        total_reward = jnp.where(is_nan, -100.0, total_reward)
        done = jnp.where(is_nan, 1.0, 1.0) # One-shot 总是 done
        
        # Metrics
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
        
        vec_ee_to_box = box_pos - ee_pos
        vec_box_to_target = target_pos - box_pos
        vec_base_to_box = box_pos - base_pos

        return jnp.concatenate([
            qpos_arm,          # [7]
            qvel_arm,          # [7]
            vec_ee_to_box,     # [3]
            vec_box_to_target, # [3]
            vec_base_to_box    # [3]
        ])
    
    @property
    def observation_size(self):
        return 23 

    @property
    def action_size(self):
        return 7

# ==========================================
# 2. 注册与训练
# ==========================================

if 'fr3_cable' in envs._envs:
    del envs._envs['fr3_cable']
envs.register_environment('fr3_cable', lambda: Fr3CablePull(physics_steps=300))

def train():
    print(f"🔥 Training on Devices: {jax.devices()}")

    # 计算 Batch Size
    # Total Buffer = num_envs (64) * unroll_length (8) = 512
    # Batch Size = 512 / num_minibatches (4) = 128
    
    train_fn = functools.partial(
        ppo.train,
        num_timesteps=200_000,      
        num_evals=20,
        reward_scaling=1,
        episode_length=1, 
        normalize_observations=True,    
        action_repeat=1,
        
        unroll_length=8,               
        num_minibatches=4,             
        
        num_updates_per_batch=4,
        discounting=0.99,
        learning_rate=3e-4,
        entropy_cost=1e-2,
        
        num_envs=64,                   
        batch_size=128,  # (64 * 8) / 4 = 128，必须匹配
        seed=42
    )

    print("🚀 开始并行训练 (Batch Size: 128)...")
    
    def progress(num_steps, metrics):
        # 这里的 reward 如果是 nan 会很难看，但现在有保护机制应该不会了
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
