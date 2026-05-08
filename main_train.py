from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from envs.holoocean_auv_env import AutoTuningAUVEnv
from agents.rl_tuning_agent import RLTuningAgent
from monitor.training_callback import EventDrivenMonitorCallback

def main():
    print(">>> 启动 Auto-RL-AUV 自动化物理闭环系统 <<<")
    
    # 1. 挂载强化学习环境
    env = AutoTuningAUVEnv()
    check_env(env)
    
    # 2. 实例化 Agent
    tuning_agent = RLTuningAgent()
    
    # 3. 配置事件监听器（每隔 100 步检查一次震荡）
    monitor_callback = EventDrivenMonitorCallback(tuning_agent=tuning_agent, check_freq=100)
    
    # 4. 初始化 PPO 算法
    print(">>> 初始化 PPO 控制器与时序网络模拟 <<<")
    model = PPO("MlpPolicy", env, verbose=0, learning_rate=3e-4)
    
    # 5. 启动训练循环
    print(">>> 启动训练，Agent 已接管监控流水线...\n")
    model.learn(total_timesteps=1000, callback=monitor_callback)
    
    print("\n>>> 闭环训练完成，准备执行虚实迁移 (Sim-to-Real) <<<")

if __name__ == "__main__":
    main()