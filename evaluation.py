import time
import jax
import jax.numpy as jnp
from brax import envs
from brax.io import model as brax_model
from brax.training.agents.ppo import networks as ppo_networks
import warnings

# 忽略一些不影响运行的警告
warnings.simplefilter(action='ignore', category=FutureWarning)

# ⭐ 确保你的目录下有这个文件
from MJX_Training_Script import Fr3CablePull

# ----------- 1. 构建环境 -----------
def make_env():
    env_name = 'fr3_cable'
    if env_name in envs._envs:
        del envs._envs[env_name]
    
    # 注意: physics_steps 必须和训练时保持一致
    envs.register_environment(env_name, lambda: Fr3CablePull(physics_steps=50))
    return envs.get_environment(env_name)

# ----------- 2. 构建推理网络 (已修复参数问题) -----------
def build_inference_fn(env, params_tuple):
    # 解包参数: (标准化参数, 策略参数, 价值参数)
    normalizer_params, policy_params, value_params = params_tuple

    net_factory = ppo_networks.make_ppo_networks
    networks = net_factory(
        observation_size=env.observation_size,
        action_size=env.action_size
    )

    def infer(obs, rng):
        # -------------------------------------------------------
        # ⭐ 核心修复：直接传 3 个参数
        # (normalizer_params, policy_params, obs)
        # Brax 网络内部会自动处理标准化: (obs - mean) / std
        # -------------------------------------------------------
        dist_params = networks.policy_network.apply(
            normalizer_params, 
            policy_params, 
            obs
        )
        
        # 使用确定性策略 (Mode)，去除随机噪声，展示最优表现
        action = networks.parametric_action_distribution.mode(dist_params)
        return action

    # 对推理函数进行 JIT 编译
    return jax.jit(infer)

# ----------- 3. 评估循环 (已优化速度) -----------
def evaluate(env, params_tuple, inference_fn, episodes=20):
    print(f"🚀 准备评估 {episodes} 个 Episode...")
    
    successes = []
    distances = []
    rng = jax.random.PRNGKey(42)

    # ⭐⭐ 关键优化：预先 JIT 编译环境的 step 函数 ⭐⭐
    # 这会将物理引擎编译成 GPU Kernel，速度提升 100-1000 倍
    print("⚡ 正在 JIT 编译物理引擎 (首次运行可能需要 15-30秒，请耐心等待)...")
    jit_env_step = jax.jit(env.step)
    jit_env_reset = jax.jit(env.reset)

    # --- 预热 (Warmup) ---
    # 先跑一步假数据来触发编译，避免计入正式评估时间
    print("⏳ 编译中...")
    warmup_key = jax.random.PRNGKey(0)
    warmup_state = jit_env_reset(warmup_key)
    _ = inference_fn(warmup_state.obs, warmup_key)
    _ = jit_env_step(warmup_state, jnp.zeros(env.action_size))
    print("✅ 编译完成！开始极速评估。")
    # ---------------------

    start_time = time.time()

    for i in range(episodes):
        rng, key = jax.random.split(rng)
        
        # 使用 JIT 过的 reset
        state = jit_env_reset(key)
        
        episode_success = 0.0
        min_dist = 100.0 
        
        # 给予足够的时间步数 (100步 * 50 physics_step * 0.002s = 10秒)
        for t in range(100): 
            rng, sub = jax.random.split(rng)
            
            # 1. 推理 (已JIT)
            action = inference_fn(state.obs, sub)
            
            # 2. 物理模拟 (已JIT)
            state = jit_env_step(state, action)
            
            # 获取指标 (将 GPU 数据转回 CPU float)
            current_dist = float(state.metrics.get("dist", 0.0))
            is_success = float(state.metrics.get("success", 0.0))
            
            if current_dist < min_dist:
                min_dist = current_dist
            if is_success > 0.5:
                episode_success = 1.0
        
        successes.append(episode_success)
        distances.append(min_dist)
        
        print(f"  Episode {i+1}/{episodes} | 成功: {'✅' if episode_success else '❌'} | 最小距离: {min_dist:.4f}")

    total_time = time.time() - start_time
    avg_success = float(jnp.mean(jnp.array(successes)))
    avg_dist = float(jnp.mean(jnp.array(distances)))

    print("\n" + "="*40)
    print("📊 最终评估报告")
    print("="*40)
    print(f"⏱️  耗时: {total_time:.2f} 秒")
    print(f"✅ 平均成功率: {avg_success * 100:.2f}%")
    print(f"📏 平均最小距离: {avg_dist:.4f}")
    print("="*40)

# ----------- 4. 主函数 -----------
def main():
    # 1. 创建环境
    print("🛠️  正在构建环境...")
    env = make_env()
    
    # 2. 加载模型
    model_path = "mjx_ppo_params"
    print(f"📂 正在加载参数: {model_path} ...")
    try:
        params_tuple = brax_model.load_params(model_path)
    except FileNotFoundError:
        print(f"❌ 错误: 找不到文件 '{model_path}'。")
        return

    # 3. 构建推理函数
    print("🧠 准备推理网络...")
    inference_fn = build_inference_fn(env, params_tuple)
    
    # 4. 开始评估
    evaluate(env, params_tuple, inference_fn, episodes=20)

if __name__ == "__main__":
    main()

