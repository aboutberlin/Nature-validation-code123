import numpy as np
import matplotlib.pyplot as plt
import os

# 文件路径
base_dir = "/home/joe/Desktop/ExoGym/reward/junxi_training/rewardtest7/"
human_reward_path = os.path.join(base_dir, "episode_reward_human.npy")
exo_reward_path = os.path.join(base_dir, "episode_reward_exo.npy")
effort_reward_path = os.path.join(base_dir, "episode_reward_effort.npy")

# 加载
rewards_exo = np.load(exo_reward_path)
rewards_human = np.load(human_reward_path)
rewards_effort = np.load(effort_reward_path)
print(rewards_exo)

rewards_effort /= 20.0
rewards_human *= 2.0
# 横轴为 iteration
iterations = np.arange(len(rewards_exo))

# 绘图
plt.figure(figsize=(10, 5))
plt.plot(iterations, rewards_human, label="Human Reward (Σrh)")
plt.plot(iterations, rewards_exo, label="Exo Reward (Σre)")
plt.plot(iterations, rewards_effort, label="Effort Reward (Σrm)")
plt.xlabel("Training Iteration")
plt.ylabel("Episode Reward")
plt.title("Reward Over Iterations, Exo Policy and Human Control Policy Training Simulantaneously, No Muscle")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



# # 加载数据
# human_rewards = np.load(human_reward_path)
# exo_rewards = np.load(exo_reward_path)

# # 推断 effort reward
# effort_rewards = (exo_rewards - 0.7 * human_rewards) / 0.2

# # 保存结果
# np.save(effort_reward_path, effort_rewards)

# # 绘图
# plt.figure(figsize=(10, 5))
# plt.plot(human_rewards, label="Human Reward (Σ𝑟ₕ)")
# plt.plot(exo_rewards, label="Exo Reward (Σ𝑟ₑ)")
# plt.plot(effort_rewards, label="Effort Reward (Σ𝑟ₘ)")
# plt.xlabel("Episode")
# plt.ylabel("Reward")
# plt.title("Reward Comparison Over Episodes")
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()
