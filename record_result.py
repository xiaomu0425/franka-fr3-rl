import imageio
import numpy as np
from stable_baselines3 import PPO
from env_cable_pull_oneshot import CablePullEnvOneShot
import os

# 1. 设置路径
XML_PATH = "fr3_rope.xml"
MODEL_PATH = "models/ppo_cable_oneshot_monitored"

# 2. 创建环境 (指定 render_mode="rgb_array")
print("正在初始化环境...")
env = CablePullEnvOneShot(xml_path=XML_PATH, render_mode="rgb_array")

# 3. 加载模型
print(f"正在加载模型: {MODEL_PATH} ...")
# 自动补全 .zip 后缀检查，防止报错
if not os.path.exists(MODEL_PATH) and not os.path.exists(MODEL_PATH + ".zip"):
    print(f"错误：找不到模型文件 {MODEL_PATH}.zip")
    print("请先运行 python oneshot_train.py 进行训练！")
    exit()

model = PPO.load(MODEL_PATH)

# 4. 运行一次演示
print("开始运行 One-Shot 演示 (约需几秒钟)...")
obs, _ = env.reset()

# 预测动作
action, _ = model.predict(obs, deterministic=True)

# 执行 (环境内部会自动录制每一帧到 env.frames)
obs, reward, terminated, truncated, info = env.step(action)

print("-" * 30)
print(f"演示结束!")
print(f"最终距离: {info['dist']:.4f} m")
print(f"是否成功: {info['success']}")
print("-" * 30)

# 5. 保存视频和动图
if len(env.frames) > 0:
    # 保存 GIF (Linux 推荐，因为不需要解码器)
    gif_path = "result.gif"
    print(f"正在生成 GIF 动图 (result.gif)...")
    imageio.mimsave(gif_path, env.frames, fps=25)
    print(f"✅ GIF 已保存: {os.path.abspath(gif_path)}")
    print("提示：你可以直接用浏览器打开这个 GIF 查看。")

    # 尝试保存 MP4
    mp4_path = "result.mp4"
    try:
        imageio.mimsave(mp4_path, env.frames, fps=25)
        print(f"✅ MP4 已保存: {os.path.abspath(mp4_path)}")
    except Exception as e:
        print(f"MP4 保存跳过 (可能缺少ffmpeg插件)，请查看GIF即可。")

else:
    print("❌ 错误：没有录制到任何帧。")

env.close()
