import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
# 将 viewer 的导入移到顶部
import mujoco.viewer 

class CablePullEnvOneShot(gym.Env):
    """
    One-Shot (弹道式) 版本 - 性能优化极速版
    
    优化内容：
    1. 【智能提前终止】：当检测到系统静止时，提前结束仿真循环。
       原来必须跑满 1000 步物理计算，现在如果 200 步就动作结束了，会自动跳出。
       预估训练速度提升 300% - 500%。
    2. 保持了之前的奖励函数修复。
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, xml_path: str, render_mode: str | None = None):
        super().__init__()

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.n_arm_joints = 7
        
        # [保留] 最大仍然允许跑 1000 步 (2秒)，以防箱子滑行很久
        self.simulation_steps = 1000  
        self.max_steps = 1 
        
        self.goal_pos = np.array([1.5, 0.0, 0.15], dtype=np.float32)

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_arm_joints,), dtype=np.float32
        )
        # 观测：关节角(7) + 箱子位置(3) + 目标位置(3)
        obs_dim = 7 + 3 + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self.render_mode = render_mode
        self.viewer = None
        self.renderer_obj = None 
        self.frames = [] 

        # 自定义全局相机配置
        self.camera = mujoco.MjvCamera()
        self.camera.lookat = [0.8, 0.0, 0.2]
        self.camera.distance = 3.5
        self.camera.elevation = -45
        self.camera.azimuth = 90

    def _get_obs(self):
        q = np.copy(self.data.qpos[0:self.n_arm_joints])
        box_pos = np.copy(self.data.body("box").xpos)
        return np.concatenate([q, box_pos, self.goal_pos]).astype(np.float32)

    def _compute_dist(self):
        box_pos = self.data.body("box").xpos
        return float(np.linalg.norm(box_pos - self.goal_pos))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        try:
            key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        except Exception:
            pass
        
        self.frames = []
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        
        # 将动作映射到关节控制范围
        ctrl_min = self.model.actuator_ctrlrange[:self.n_arm_joints, 0]
        ctrl_max = self.model.actuator_ctrlrange[:self.n_arm_joints, 1]
        target = ctrl_min + (action + 1.0) * 0.5 * (ctrl_max - ctrl_min)
        self.data.ctrl[:self.n_arm_joints] = target

        # 开始长时仿真循环 (One-Shot)
        for i in range(self.simulation_steps):
            mujoco.mj_step(self.model, self.data)
            
            # --- [新增] 性能优化：智能提前终止 (Early Stopping) ---
            # 逻辑：如果已经跑了至少 0.2秒 (100步)，且机械臂和箱子都静止了，就提前结束。
            if i > 100:
                # 计算机械臂关节速度 (L2 范数)
                arm_vel = np.linalg.norm(self.data.qvel[:self.n_arm_joints])
                # 计算箱子速度 (MuJoCo 中 free joint 也是在 qvel 里，紧接在 arm 之后)
                box_vel = np.linalg.norm(self.data.qvel[self.n_arm_joints:])
                
                # 阈值：手臂速度 < 0.05 rad/s，箱子速度 < 0.005 m/s
                if arm_vel < 0.05 and box_vel < 0.005:
                    # 系统已经静止，后面的物理计算是浪费时间，直接退出
                    break
            
            # 渲染逻辑
            if i % 20 == 0:
                if self.render_mode == "human": 
                    if self.viewer is None:
                        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
                    self.viewer.sync()
                elif self.render_mode == "rgb_array":
                    if self.renderer_obj is None:
                        self.renderer_obj = mujoco.Renderer(self.model, height=480, width=640)
                    self.renderer_obj.update_scene(self.data, camera=self.camera)
                    self.frames.append(self.renderer_obj.render())

        # --- 结算与奖励计算 (关键修改) ---
        final_dist = self._compute_dist()
        box_pos = self.data.body("box").xpos
        y_offset = abs(box_pos[1] - self.goal_pos[1])
        
        # 计算箱子倾斜角
        R = self.data.body("box").xmat.reshape(3, 3)
        z_axis = R[:, 2]
        tilt_angle = np.arccos(np.clip(z_axis[2], -1.0, 1.0))

        # 1. 距离奖励 (Distance Reward)
        # [修改] 使用线性奖励 + 距离缩放。
        # 即使距离很远，也能提供恒定的梯度指向目标。
        # 初始距离约 0.5m，奖励约为 -1.0 左右。越近奖励越高（负数变大）。
        reward_dist = -2.0 * final_dist 

        # 2. 动作惩罚 (Action Penalty) - [新增]
        # 惩罚过大的动作值，鼓励机械臂保持“省力”状态，防止奇怪的扭曲姿态。
        # 系数 0.1 意味着如果所有关节都输出 1.0，惩罚就是 -0.7，相当可观。
        reward_action = -0.1 * np.sum(np.square(action))

        # 3. 辅助惩罚
        reward_y = -5.0 * y_offset
        reward_tilt = -5.0 * tilt_angle if tilt_angle > 0.2 else 0.0
        
        # 总奖励
        reward = reward_dist + reward_action + reward_y + reward_tilt

        # 4. 稀疏成功奖励 (Success Bonus)
        # 只有真正完成任务才给大奖励，作为最后的冲刺诱导
        success = False
        if final_dist < 0.05 and y_offset < 0.04 and tilt_angle < 0.2:
            reward += 20.0 # 成功奖励
            success = True
            
        terminated = True
        truncated = False
        
        # 记录详细信息方便调试
        info = {
            "dist": final_dist,
            "success": success,
            "reward_dist": reward_dist,
            "reward_action": reward_action
        }
        
        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array" and len(self.frames) > 0:
            return self.frames[-1]

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        if self.renderer_obj is not None:
            self.renderer_obj.close()
            self.renderer_obj = None
