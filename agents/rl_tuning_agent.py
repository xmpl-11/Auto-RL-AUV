import json
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv() # 加载 .env 文件中的环境变量

class RLTuningAgent:
    def __init__(self):
        # 默认使用 OpenAI，你可以替换 base_url 接入 DeepSeek 或其他模型
        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", "your-api-key-here")
        )

    def analyze_and_adjust(self, symptom: str, current_weights: dict, metrics: dict) -> dict:
        print("[Agent 思考中] 正在接入 LLM 进行水动力学与 RL 奖惩长链推理...")
        
        prompt = f"""
        You are an expert in underwater robotics, AUV hydrodynamics, and reinforcement learning.
        
        System State:
        - Symptom: {symptom}
        - Metrics: {json.dumps(metrics)}
        - Current Reward Weights: {json.dumps(current_weights)}
        
        Reasoning:
        The AUV has large inertia and added mass. High jerk means the agent is outputting unsmooth actions. We MUST penalize unsmooth actions more heavily. Increase 'w_smooth' slightly to force the PPO agent to learn smoother thrust allocation.
        
        Output Requirements:
        Output ONLY a valid JSON dictionary with updated weights. NO markdown formatting, NO explanation.
        Example: {{"w_pose": 1.0, "w_fov": 0.5, "w_smooth": 0.5}}
        """

        try:
            # 注意：请确保本地网络可访问对应的 API
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo", # 如果使用 DeepSeek，改为 "deepseek-chat"
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            result_str = response.choices[0].message.content.strip()
            if result_str.startswith("```json"):
                result_str = result_str[7:-3]
            elif result_str.startswith("```"):
                result_str = result_str[3:-3]
                
            new_weights = json.loads(result_str)
            print(f"[Agent 决策输出] {new_weights}")
            return new_weights
            
        except Exception as e:
            print(f"[Agent 错误] 推理失败 (请检查 API Key 和网络): {e}")
            return None