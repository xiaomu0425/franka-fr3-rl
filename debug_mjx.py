from brax import envs
import jax
import jax.numpy as jnp

env = envs.get_environment('fr3_cable')

rng = jax.random.PRNGKey(0)
state = env.reset(rng)

for i in range(50):
    rng, key = jax.random.split(rng)
    action = jax.random.uniform(key, (env.action_size,), minval=-1, maxval=1)
    state = env.step(state, action)

    # 检查 obs / reward / qpos 是否是有限数
    bad_obs = ~jnp.isfinite(state.obs).all()
    bad_rew = ~jnp.isfinite(state.reward).all()
    bad_qpos = ~jnp.isfinite(state.pipeline_state.qpos).all()

    print(i, "reward=", state.reward,
          " bad_obs=", bad_obs,
          " bad_qpos=", bad_qpos)

    if bad_obs | bad_rew | bad_qpos:
        print("⚠️ 这里开始出现 NaN 了，step =", i)
        break

