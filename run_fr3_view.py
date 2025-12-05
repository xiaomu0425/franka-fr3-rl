import os
import time

# 保证 JAX 用 GPU（和训练时一样）
os.environ['JAX_PLATFORM_NAME'] = 'gpu'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import mujoco
from mujoco import mjx
import jax
import jax.numpy as jnp
from brax import envs
from brax.training.agents.ppo import networks as ppo_networks
from brax.io import model as brax_io_model

from MJX_Training_Script import Fr3CablePull   # ⭐ 引入你刚才的环境类

def make_env():
    # 保证和训练时注册方式一致
    if 'fr3_cable' in envs._envs:
        del envs._envs['fr3_cable']
    envs.register_environment('fr3_cable', lambda: Fr3CablePull(physics_steps=50))
    return envs.get_environment('fr3_cable')

def build_policy(env, params):
    """用和训练时相同的网络结构，构造推理函数"""
    obs_size = env.observation_size
    action_size = env.action_size

    # 和训练里一样的网络工厂
    net_factory = ppo_networks.make_ppo_networks
    networks = net_factory(
        observation_size=obs_size,
        action_size=action_size
    )

    # 训练时 ppo.train 返回的 make_inference_fn 其实就是这个结构：
    # make_inference_fn(params, obs, rng) -> (action, extra)
    def inference_fn(obs, rng):
        # 这里用 deterministic policy（均值动作）
        policy = networks.policy_network
        dist_params = policy.apply(params.policy, obs)
        action = networks.sample_action(dist_params, rng)  # 也可以用均值
        return action

    # jit 包一层
    jit_infer = jax.jit(inference_fn)
    return jit_infer

def main():
    print("🔄 创建环境...")
    env = make_env()

    print("📥 加载训练好的参数...")
    params = brax_io_model.load_params('mjx_ppo_params')  # 你训练时保存的

    print("🧠 构建推理网络...")
    jit_inference_fn = build_policy(env, params)

    # === 准备一个原生 MuJoCo 模型 + viewer，用来可视化 ===
    # 注意：这里要用和环境里同一个 xml
    xml_path = "fr3_rope.xml"
    mj_model = mujoco.MjModel.from_xml_path(xml_path)
    mj_data = mujoco.MjData(mj_model)

    # MJX 系统（和 env.sys 一致）
    mjx_sys = env.sys

    # 重置环境
    rng = jax.random.PRNGKey(42)
    state = env.reset(rng)

    # 初始化 MuJoCo data 的状态和 env 的 pipeline 对齐
    # 把 mjx 的 qpos / qvel 复制到原生 mujoco data 里
    mj_data.qpos[:] = jax.device_get(state.pipeline_state.qpos)
    mj_data.qvel[:] = jax.device_get(state.pipeline_state.qvel)
    mujoco.mj_forward(mj_model, mj_data)

    print("🖥  启动 MuJoCo viewer...")
    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        step = 0
        max_steps = 50   # 可视化 50 个 env step（每个里面有 50 个 physics step）

        while viewer.is_running() and step < max_steps:
            step += 1

            # 生成动作
            rng, act_rng = jax.random.split(rng)
            # state.obs 的 shape 必须是 (23,)
            action = jit_inference_fn(state.obs, act_rng)

            # env step（MJX）
            state = env.step(state, action)

            # 同步到原生 mujoco data 里用于渲染
            mj_data.qpos[:] = jax.device_get(state.pipeline_state.qpos)
            mj_data.qvel[:] = jax.device_get(state.pipeline_state.qvel)
            mj_data.ctrl[:] = jax.device_get(state.pipeline_state.ctrl)
            mujoco.mj_forward(mj_model, mj_data)

            viewer.sync()   # 更新画面
            time.sleep(0.03)   # 控制播放速度

    print("✅ 演示结束")

if __name__ == "__main__":
    main()

