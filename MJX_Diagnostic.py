import mujoco
from mujoco import mjx
import jax
import time

print("1. 检查 GPU...")
print(f"   设备: {jax.devices()}")

print("2. 加载模型...")
xml_path = "fr3_rope.xml"
try:
    mj_model = mujoco.MjModel.from_xml_path(xml_path)
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    exit()

print("3. 转换为 MJX 模型 (Put Model)...")
mjx_model = mjx.put_model(mj_model)

print("4. 创建数据 (Make Data)...")
mjx_data = mjx.make_data(mjx_model)

print("5. 定义 JIT 编译函数 (最关键的一步)...")
# 我们只编译“一步”物理计算，看看能不能过
@jax.jit
def step_fn(m, d):
    return mjx.step(m, d)

print("6. 开始首次运行 (触发编译，请等待 10-30 秒)...")
start = time.time()
try:
    # 这一行会触发编译
    mjx_data = step_fn(mjx_model, mjx_data)
    # 强制同步以确保计算完成
    mjx_data.qpos.block_until_ready()
    end = time.time()
    print(f"✅ 编译并运行成功！耗时: {end - start:.2f} 秒")
except Exception as e:
    print(f"❌ 运行失败: {e}")

print("7. 测试连续运行...")
start = time.time()
for _ in range(1000):
    mjx_data = step_fn(mjx_model, mjx_data)
mjx_data.qpos.block_until_ready()
print(f"✅ 1000步物理计算完成！耗时: {time.time() - start:.2f} 秒")
