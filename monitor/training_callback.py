from stable_baselines3.common.callbacks import BaseCallback
import numpy as np

class EventDrivenMonitorCallback(BaseCallback):
    def __init__(self, tuning_agent, check_freq=100, verbose=1):
        super(EventDrivenMonitorCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.tuning_agent = tuning_agent
        self.action_jerk_history = []

    def _on_step(self) -> bool:
        info = self.locals['infos'][0]
        if "action_jerk" in info:
            self.action_jerk_history.append(info["action_jerk"])

        if self.n_calls > 0 and self.n_calls % self.check_freq == 0:
            avg_jerk = np.mean(self.action_jerk_history[-self.check_freq:])
            
            # 事件触发：当推力输出剧烈震荡时（模拟大惯性未补偿）
            if avg_jerk > 0.6: 
                print(f"\n[监控告警] 第 {self.n_calls} 步：检测到 AUV 推进器高频震荡! (平均 Jerk: {avg_jerk:.3f})")
                
                # 获取当前环境对象
                current_env = self.training_env.envs[0].unwrapped
                current_weights = current_env.reward_weights
                
                # 触发多智能体调优
                new_weights = self.tuning_agent.analyze_and_adjust(
                    symptom="The AUV is exhibiting high-frequency oscillations in its thruster outputs. The trajectory is highly unstable.",
                    current_weights=current_weights,
                    metrics={"avg_jerk": avg_jerk}
                )
                
                if new_weights:
                    current_env.update_reward_weights(new_weights)
                    
            self.action_jerk_history = [] 

        return True