import gym
from stable_baselines3 import PPO

# Create a test environment
env = gym.make("CartPole-v1")

# Initialize a PPO model with the environment
model = PPO("MlpPolicy", env, verbose=1)

# Train the model for a few timesteps (to test functionality)
model.learn(total_timesteps=1000)

# Test the trained policy
obs = env.reset()
for _ in range(100):
    action, _ = model.predict(obs)
    obs, reward, done, info = env.step(action)
    env.render()
    if done:
        obs = env.reset()

env.close()