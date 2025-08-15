import gym
from gym import spaces
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env


class MyExoGymEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(low=-1, high=1, shape=(4,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        obs = np.zeros(4, dtype=np.float32)
        info = {}
        return obs, info      

    def step(self, action):
        obs = np.random.uniform(-1, 1, size=4).astype(np.float32)
        reward = -np.linalg.norm(action)
        terminated = False
        truncated = False
        info = {}
        return obs, reward, terminated, truncated, info    


def policy_training():  
    # 多环境并行（推荐使用 n_envs=4～8）
    env = make_vec_env(MyCustomEnv, n_envs=4)

    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./ppo_log")
    model.learn(total_timesteps=100_000)

    model.save("ppo_my_custom_env")
            

def policy_evaluation(): 
    env = MyCustomEnv()
    model = PPO.load("ppo_my_custom_env", env=env)

    obs, _ = env.reset()
    for _ in range(200):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        env.render()
        if done:
            obs, _ = env.reset()
        

if __name__ == '__main__':   
    env = make_vec_env(MyCustomEnv, n_envs=4)

    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./ppo_log")
    
    model.learn(total_timesteps=100_000)

    model.save("ppo_my_custom_env")