# Auto-RL-AUV

基于事件驱动架构的水下航行器强化学习全自动调优与物理闭环多智能体系统。

## 核心亮点
- **动态热更新**: 允许大模型 Agent 在不中断 RL 训练（PPO）的情况下，热更新复合奖励函数权重。
- **物理闭环推理**: 结合水下附加质量与流体阻力理论，长链推理并解决大惯性系统的控制震荡问题。

## 快速启动
1. 安装依赖: `pip install -r requirements.txt`
2. 配置环境变量: `export OPENAI_API_KEY="your-api-key"` (或写入 .env 文件)
3. 运行闭环训练: `python main_train.py`
