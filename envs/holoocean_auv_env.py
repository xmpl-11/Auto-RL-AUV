import gym
import numpy as np

class AutoTuningAUVEnv(gym.Env):
    def __init__(self):
        super(AutoTuningAUVEnv, self).__init__()
        # 定义动作空间 (4个推进器) 和 状态空间 (模拟256维CNN特征)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(256,), dtype=np.float32)
        
        # 初始奖励权重字典
        self.reward_weights = {
            "w_pose": 1.0,      # 位姿误差权重
            "w_fov": 0.5,       # 视野约束惩罚权重
            "w_smooth": 0.1     # 动作平滑惩罚权重
        }
        self.last_action = np.zeros(4)

    def update_reward_weights(self, new_weights: dict):
        """暴露给 Agent 的热更新接口"""
        print("\n" + "="*50)
        for k, v in new_weights.items():
            if k in self.reward_weights:
                self.reward_weights[k] = v
                print(f"[环境热更新] 权重 {k} 已动态调整为 -> {v}")
        print("="*50 + "\n")

    def step(self, action):
        state = np.random.rand(256).astype(np.float32)
        
        # 模拟物理现象：这里故意制造一个随机震荡指标，测试 Agent 是否能捕捉到
        pose_error = float(np.random.uniform(0.1, 0.6))
        is_target_in_fov = True
        action_jerk = float(np.linalg.norm(action - self.last_action) * np.random.uniform(0.5, 1.5))
        self.last_action = action

        # 组合复合奖励
        r_pose = -pose_error * self.reward_weights["w_pose"]
        r_fov = 0 if is_target_in_fov else -10.0 * self.reward_weights["w_fov"]
        r_smooth = -action_jerk * self.reward_weights["w_smooth"]
        total_reward = float(r_pose + r_fov + r_smooth)
        
        done = False
        truncated = False
        info = {
            "pose_error": pose_error,
            "action_jerk": action_jerk
        }
        return state, total_reward, done, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.last_action = np.zeros(4)
        return np.random.rand(256).astype(np.float32), {}