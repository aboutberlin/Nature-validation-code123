import math
import random
import time
import os
import sys
from datetime import datetime

import collections
from collections import namedtuple
from collections import deque  
from itertools import count  

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.transforms as T

import numpy as np  
import pymss  
from Model import *    
import wandb    
import yaml      

import numpy as np   
import os
import datetime
import cv2
import torch
import glob   
from tqdm import tqdm   
from scipy.stats import multivariate_normal  
from scipy import signal  

from .utils import utils  
from .utils import SAC   


use_cuda = torch.cuda.is_available()  
print("use_cuda :", use_cuda)   

device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 

FloatTensor = torch.cuda.FloatTensor if use_cuda else torch.FloatTensor
LongTensor = torch.cuda.LongTensor if use_cuda else torch.LongTensor
ByteTensor = torch.cuda.ByteTensor if use_cuda else torch.ByteTensor
Tensor = FloatTensor  

Episode = namedtuple('Episode',('s_e', 'a_e', 'r_e', 'value_e', 'logprob_e', 's_h', 'a_h', 'r_h', 'value_h', 'logprob_h')) 
class EpisodeBuffer(object):
	def __init__(self):
		self.data = []

	def Push(self, *args):
		self.data.append(Episode(*args))
	def Pop(self):
		self.data.pop()
	def GetData(self):
		return self.data
MuscleTransition = namedtuple('MuscleTransition',('JtA','TauDes','L','b'))
class MuscleBuffer(object):
	def __init__(self, buff_size = 10000):
		super(MuscleBuffer, self).__init__()
		self.buffer = deque(maxlen=buff_size)

	def Push(self,*args):
		self.buffer.append(MuscleTransition(*args))

	def Clear(self):
		self.buffer.clear()   
Transition = namedtuple('Transition',('s','a', 'logprob', 'TD', 'GAE'))
class ReplayBuffer(object):
	def __init__(self, buff_size = 10000):
		super(ReplayBuffer, self).__init__()
		self.buffer = deque(maxlen=buff_size)

	def Push(self,*args):
		self.buffer.append(Transition(*args))

	def Clear(self):
		self.buffer.clear()    


class Solver(object):    
    def __init__(self, args, env, project_path):
        self.args = args  
        self.env = env  
        self.file_name = ''  
        self.project_path = project_path  
        self.result_path = project_path + "results"   

        self.evaluations = []
        self.estimate_Q_vals = []   
        self.true_Q_vals = []

        # Set seeds  
        self.env.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        state_dim = env.observation_space.shape[0]  
        action_dim = env.action_space.shape[0] 
        max_action = float(env.action_space.high[0])  
        print('action_space_high', max_action)

        # Initialize policy  
        self.policy = SAC.SAC(args, state_dim, action_dim, max_action, self.env.action_space)  

        self.replay_buffer = utils.ReplayBufferMat()

        self.total_timesteps = 0
        self.pre_num_steps = self.total_timesteps
        self.timesteps_since_eval = 0
        self.timesteps_calc_Q_vale = 0
        self.best_reward = 0.0

        self.env_timeStep = 4

    def train_once(self):
        if self.total_timesteps != 0:  
            self.policy.train(
                self.replay_buffer, 
                self.args.batch_size, self.args.discount,
                self.args.tau, self.args.policy_noise, self.args.noise_clip, 
                self.args.policy_freq
            )

    def eval_once(self):
        self.pbar.update(self.total_timesteps - self.pre_num_steps)
        self.pre_num_steps = self.total_timesteps
        if self.args.evaluate_Q_value:
            if self.total_timesteps >= self.args.start_timesteps and \
                    self.timesteps_calc_Q_vale >= self.args.eval_freq/10:
                self.timesteps_calc_Q_vale %= (self.args.eval_freq/10)
                estimate_Q_val = self.policy.cal_estimate_value(self.replay_buffer)
                self.writer_train.add_scalar('Q_value', estimate_Q_val,
                                             self.total_timesteps)
                self.estimate_Q_vals.append(estimate_Q_val)

        # Evaluate episode
        if self.timesteps_since_eval >= self.args.eval_freq:
            self.timesteps_since_eval %= self.args.eval_freq
            avg_reward = evaluate_policy(self.env, self.policy, self.args)
            self.evaluations.append(avg_reward)
            self.writer_test.add_scalar('ave_reward', avg_reward, self.total_timesteps)

            if self.args.save_all_policy:
                self.policy.save(
                    self.file_name + str(int(int(self.total_timesteps/self.args.eval_freq) * self.args.eval_freq)),
                    directory=self.log_dir)

            if self.args.evaluate_Q_value:
                true_Q_value = cal_true_value(env=self.env, policy=self.policy,
                                              replay_buffer=self.replay_buffer,
                                              args=self.args)
                self.writer_test.add_scalar('Q_value', true_Q_value, self.total_timesteps)
                self.true_Q_vals.append(true_Q_value)
                print('Estimate Q_value: {}, true Q_value: {}'.format(estimate_Q_val, true_Q_value))

            if self.best_reward < avg_reward:
                self.best_reward = avg_reward
                print("Best reward! Total T: %d Episode T: %d Reward: %f" %
                      (self.total_timesteps, self.episode_timesteps, avg_reward))
                self.policy.save(self.file_name, directory=self.log_dir)
                np.save(self.log_dir + "/test_accuracy", self.evaluations)
                utils.write_table(self.log_dir + "/test_accuracy", np.asarray(self.evaluations))
                if self.args.evaluate_Q_value:
                    utils.write_table(self.log_dir + "/estimate_Q_vals", np.asarray(self.estimate_Q_vals))
                    utils.write_table(self.log_dir + "/true_Q_vals", np.asarray(self.true_Q_vals))

    def reset(self):  
        # Reset environment
        self.obs = self.env.reset() 
        self.obs_vec = np.dot(np.ones((self.args.seq_len, 1)), self.obs.reshape((1, -1)))
        self.episode_reward = 0
        self.episode_timesteps = 0 

    def train(self):
        self.evaluations = [evaluate_policy(self.env, self.policy, self.args)]
        self.log_dir = '{}/{}/{}_{}_seed_{}'.format(self.result_path, self.args.log_path,
                                                    self.args.policy_name, self.args.env_name,
                                                    self.args.seed)
        
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)

        if self.args.load_policy:
            self.policy.load(self.file_name + str(self.args.load_policy_idx), self.log_dir)
            self.log_dir = self.log_dir + '_transfer'
            print("---------------------------------------")
            print("Settings: %s" % self.log_dir)
            print("---------------------------------------")
            if not os.path.exists(self.log_dir):
                os.makedirs(self.log_dir)

        done = True
        while self.total_timesteps < self.args.max_timesteps:
            # ================ Train =============================================#
            self.train_once()
            # ====================================================================#

            if done:
                self.eval_once()
                self.reset()
                done = False  

            if self.total_timesteps < self.args.start_timesteps:
                action = self.env.action_space.sample()
            else:  
                action = self.policy.select_action(np.array(self.obs), eval=False)   

                if self.args.expl_noise != 0:
                    noise = np.random.normal(0, self.args.expl_noise,
                                             size=self.env.action_space.shape[0])
                    action = (action + noise).clip(
                        self.env.action_space.low, self.env.action_space.high)

            new_obs, reward, done, _ = self.env.step(action)  

            self.episode_reward += reward    

            done_bool = 0 if self.episode_timesteps + 1 == self.env._max_episode_steps else float(done)


            self.replay_buffer.add((self.obs, new_obs, action, reward, done_bool))

            self.obs = new_obs
            self.episode_timesteps += 1
            self.total_timesteps += 1
            self.timesteps_since_eval += 1
            self.timesteps_calc_Q_vale += 1

        # Final evaluation  
        avg_reward = evaluate_policy(self.env, self.policy, self.args)
        self.evaluations.append(avg_reward)  

        if self.best_reward < avg_reward:
            self.best_reward = avg_reward
            print("Best reward! Total T: %d Episode T: %d Reward: %f" %
                  (self.total_timesteps, self.episode_timesteps, avg_reward))
            self.policy.save(self.file_name, directory=self.log_dir)

        if self.args.save_all_policy:
            self.policy.save(self.file_name + str(int(self.args.max_timesteps)), directory=self.log_dir)

        np.save(self.log_dir + "/test_accuracy", self.evaluations)
        utils.write_table(self.log_dir + "/test_accuracy", np.asarray(self.evaluations))
        if self.args.evaluate_Q_value:
            true_Q_value = cal_true_value(env=self.env, policy=self.policy,
                                          replay_buffer=self.replay_buffer,
                                          args=self.args)
            self.writer_test.add_scalar('Q_value', true_Q_value, self.total_timesteps)
            self.true_Q_vals.append(true_Q_value)
            utils.write_table(self.log_dir + "/estimate_Q_vals", np.asarray(self.estimate_Q_vals))
            utils.write_table(self.log_dir + "/true_Q_vals", np.asarray(self.true_Q_vals))
        self.env.reset()

    def eval_only(self, is_reset=True):
        video_dir = '{}/video_all/{}_{}'.format(self.result_path, self.args.policy_name,
                                                self.args.env_name)
        if not os.path.exists(video_dir):
            os.makedirs(video_dir)

        model_path_vec = '{}/{}/{}_{}_seed_{}'.format(self.result_path, self.args.log_path,
                                                    self.args.policy_name, self.args.env_name,
                                                    self.args.seed)
        # model_path_vec = glob.glob(self.result_path + '/{}/{}_{}_seed*'.format(
        #     self.args.log_path, self.args.policy_name, self.args.env_name))
        # print(model_path_vec)
        for model_path in model_path_vec:
            self.policy.load("%s" % (self.file_name + self.args.load_policy_idx), directory=model_path)
            for _ in range(1):
                video_name = video_dir + '/{}_{}_{}.mp4'.format(
                    datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
                    self.file_name, self.args.load_policy_idx)
                if self.args.save_video:
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    out_video = cv2.VideoWriter(video_name, fourcc, 60.0, self.args.video_size)
                obs = self.env.reset()
                # print(self.env.step(np.asarray([0, 0, 0, 0, 0, 0])))
                if 'RNN' in self.args.policy_name:
                    obs_vec = np.dot(np.ones((self.args.seq_len, 1)), obs.reshape((1, -1)))

                obs_mat = np.asarray(obs)
                done = False

                while not done:
                    if 'RNN' in self.args.policy_name:
                        action = self.policy.select_action(np.array(obs_vec))
                    else:
                        action = self.policy.select_action(np.array(obs))

                    if 'IM' in self.args.policy_name:
                        action_im = np.copy(action)
                        action = utils.calc_torque_from_impedance(action_im, np.asarray(obs)[8:-2])

                    obs, reward, done, _ = self.env.step(action)

                    if 'RNN' in self.args.policy_name:
                        obs_vec = utils.fifo_data(obs_vec, obs)

                    if 0 != self.args.state_noise:
                        obs[8:20] += np.random.normal(0, self.args.state_noise, size=obs[8:20].shape[0]).clip(
                            -1, 1)

                    obs_mat = np.c_[obs_mat, np.asarray(obs)]

                    if self.args.save_video:
                        img = self.env.render(mode='rgb_array')
                        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                        out_video.write(img)
                    elif self.args.render:
                        self.env.render(mode='human')

                if not self.args.render:
                    utils.write_table(video_name + '_state', np.transpose(obs_mat))
                if self.args.save_video:
                    out_video.release()
        if is_reset:
            self.env.reset()


# Runs policy for X episodes and returns average reward
def evaluate_policy(env, policy, args, eval_episodes=5):
    avg_reward = 0.
    for _ in range(eval_episodes):
        obs = env.reset()
        if 'RNN' in args.policy_name:
            obs_vec = np.dot(np.ones((args.seq_len, 1)), obs.reshape((1, -1)))
        done = False
        while not done:
            if 'RNN' in args.policy_name:
                action = policy.select_action(np.array(obs_vec))
            elif 'HRL' in args.policy_name:
                action = policy.select_action(np.array(obs))
            else:
                action = policy.select_action(np.array(obs))

            if 'IM' in args.policy_name:
                action_im = np.copy(action)
                action = utils.calc_torque_from_impedance(action_im, np.asarray(obs)[8:-2])

            obs, reward, done, _ = env.step(action)
            if 'RNN' in args.policy_name:
                obs_vec = utils.fifo_data(obs_vec, obs)
            avg_reward += reward
    avg_reward /= eval_episodes
    return avg_reward


def cal_true_value(env, policy, replay_buffer, args, eval_episodes=1000):
    true_Q_val_vec = []
    init_state_vec, _, _, _, _ = replay_buffer.sample(eval_episodes)
    for i in range(eval_episodes):
        env.reset()
        if 'RNN' in args.policy_name:
            obs, obs_error = env.set_robot(init_state_vec[i][-1])
            obs_vec = np.copy(init_state_vec[i])
            obs_vec[-1] = np.copy(obs)
        else:
            obs, obs_error = env.set_robot(init_state_vec[i])
        true_Q_value = 0.
        if obs_error > 1e-3:
            print('Error of resetting robot: {},\n input obs: {},\n output obs: {}'.format(
                obs_error, init_state_vec[i], obs))
            continue
        done = False
        dis_gamma = 1.
        while not done:
            if 'RNN' in args.policy_name:
                action = policy.select_action(np.array(obs_vec))
            else:
                action = policy.select_action(np.array(obs))

            if 'IM' in args.policy_name:
                action_im = np.copy(action)
                action = utils.calc_torque_from_impedance(action_im, np.asarray(obs)[8:-2])

            # action = np.zeros(6, dtype=float)
            obs, reward, done, _ = env.step(action)
            true_Q_value += dis_gamma * reward
            dis_gamma *= args.discount
            if 'RNN' in args.policy_name:
                obs_vec = utils.fifo_data(obs_vec, obs)
            # env.render()
        true_Q_val_vec.append(true_Q_value)
    return np.mean(np.asarray(true_Q_val_vec))



class SAC(object):  
	def __init__(self,meta_file,save_path='nn'):  
		np.random.seed(seed = int(time.time()))
		self.num_slaves = 16
		self.env = pymss.pymss(meta_file,self.num_slaves)  

		self.save_path = save_path  

		self.use_muscle = self.env.UseMuscle()      
		self.use_exo = self.env.UseExo()     
    
		self.num_muscles = self.env.GetNumMuscles()       
		self.num_human_state = self.env.GetNumHumanState()     
		self.num_exo_state = self.env.GetNumExoState()    
		self.num_human_action = self.env.GetNumHumanAction()         
		self.num_exo_action = self.env.GetNumExoAction()      
		
		self.num_epochs = 10   
		self.num_epochs_muscle = 3    
  
		self.num_evaluation = 0   
		self.num_tuple_so_far = 0    
		self.num_episode = 0    
		self.num_tuple = 0   
		self.num_simulation_Hz = self.env.GetSimulationHz()   
		self.num_control_Hz = self.env.GetControlHz()
		self.num_simulation_per_control = self.num_simulation_Hz // self.num_control_Hz

		self.gamma = 0.99    
		self.lb = 0.99   

		self.buffer_size = 2048  
		self.batch_size = 128  
		self.muscle_batch_size = 128   

		self.learning_rate = 1E-4    
		self.clip_ratio =0.2    
		self.max_iteration = 5000         
		self.w_entropy = -0.001    

		self.human_replay_buffer = ReplayBuffer(30000)     
		self.exo_replay_buffer = ReplayBuffer(30000)    
		self.replay_buffer = ReplayBuffer(30000)   
		self.muscle_buffer = {}  

		# create models  
		self.human_model = SimulationHumanNN(self.num_human_state,self.num_human_action) 
		self.muscle_model = MuscleNN(self.env.GetNumTotalMuscleRelatedDofs(),self.num_human_action,self.num_muscles)  
		self.exo_model = SimulationExoNN(self.num_exo_state,self.num_exo_action)  

		if use_cuda: 
			self.exo_model.cuda()   
			self.human_model.cuda()    
			self.muscle_model.cuda()     
  
		# optimizer 
		self.optimizer_exo = optim.Adam(self.exo_model.parameters(),lr=self.learning_rate)
		self.optimizer_human = optim.Adam(self.human_model.parameters(),lr=self.learning_rate)
		self.optimizer_muscle = optim.Adam(self.muscle_model.parameters(),lr=self.learning_rate)   

		self.loss_actor_human = 0.0
		self.loss_critic_human = 0.0  
		self.loss_actor_exo = 0.0
		self.loss_critic_exo = 0.0  
		self.loss_muscle = 0.0    
  
		self.rewards_exo = []     
		self.rewards_human = []      
		self.max_return_human = -1.0           
		self.max_return_human_epoch = 1        
		self.max_return_exo = -1.0     
		self.max_return_exo_epoch = 1     
    
		self.tic = time.time()   
  
		# initial episodes
		self.episodes = [None]*self.num_slaves
		for j in range(self.num_slaves):   
			self.episodes[j] = EpisodeBuffer()     
   
		self._action_filter_exo = [self._BuildExoActionFilter() for _i in range(self.num_slaves)]  
		self._action_filter_human = [self._BuildHumanActionFilter() for _i in range(self.num_slaves)]   
  
		self.env.Resets(True)    

		print("++++++++++++ initial settings +++++++++++")    
		print("human state :", self.num_human_state)    
		print("human action :", self.num_human_action)     
		print("exo state :", self.num_exo_state)    
		print("exo action :", self.num_exo_action)    
		print("++++++++++++ initial settings +++++++++++")    
	
	def _BuildExoActionFilter(self):   
		sampling_rate = self.num_control_Hz     
		num_joints = self.num_exo_action   
		a_filter = action_filter.ActionFilterButter(
			sampling_rate=sampling_rate, num_joints=num_joints, filter_low_cut = 0, filter_high_cut = 8)
		return a_filter

	def _BuildHumanActionFilter(self):
		sampling_rate = self.num_control_Hz #1 / (self.time_step * self._action_repeat)
		num_joints = self.num_human_action
		a_filter = action_filter.ActionFilterButter(
			sampling_rate=sampling_rate, num_joints=num_joints, filter_low_cut = 0, filter_high_cut = 5)
		return a_filter

	def _ResetExoActionFilter(self):
		for filter in self._action_filter_exo:  
			filter.reset()   
		return   

	def _ResetHumanActionFilter(self):
		for filter in self._action_filter_human:
			filter.reset()  
		return  

	def _FilterExoAction(self, action):   
		for i in range(action.shape[0]):  
			if sum(self._action_filter_exo[i].xhist[0])[0] == 0:
				self._action_filter_exo[i].init_history(action[i])  

		filtered_action_exo = []
		for i in range(action.shape[0]):
			filtered_action_exo.append(self._action_filter_exo[i].filter(action[i]))
		return np.vstack(filtered_action_exo)  

	def _FilterHumanAction(self, action):
		for i in range(action.shape[0]):
			if sum(self._action_filter_human[i].xhist[0])[0] == 0:
				self._action_filter_human[i].init_history(action[i])

		filtered_action_human = []  
		for i in range(action.shape[0]): 
			filtered_action_human.append(self._action_filter_human[i].filter(action[i]))
		return np.vstack(filtered_action_human)    

	def SaveModel(self,):       
		self.exo_model.save(self.save_path+'current_exo.pt')  
		self.human_model.save(self.save_path+'current_human.pt')   
		self.muscle_model.save(self.save_path+'current_muscle.pt')    

		if self.max_return_human_epoch == self.num_evaluation:
			self.exo_model.save(self.save_path+'max_exo.pt')
			self.human_model.save(self.save_path+'max_human.pt')  
			self.muscle_model.save(self.save_path+'max_muscle.pt')  
		if self.num_evaluation%100 == 0:
			self.exo_model.save(self.save_path+str(self.num_evaluation//100)+'_exo.pt')  
			self.human_model.save(self.save_path+str(self.num_evaluation//100)+'_human.pt')   
			self.muscle_model.save(self.save_path+str(self.num_evaluation//100)+'_muscle.pt')   

	def LoadModel(self,model_path,model_name):   
		self.exo_model.load('../'+model_path+'/'+model_name+'_exo.pt')  
		self.human_model.load('../'+model_path+'/'+model_name+'_human.pt')  
		self.muscle_model.load('../'+model_path+'/'+model_name+'_muscle.pt')   
  
	def LoadExoModel(self,model_path,model_name):  
		self.exo_model.load('../'+model_path+'/'+model_name+'_exo.pt')    
  
	def LoadHumanModel(self,model_path,model_name):   
		self.human_model.load('../trained_policy/'+model_path+'/'+model_name+'_human.pt')      
  
	def LoadMuscleModel(self,model_path,model_name):   
		self.muscle_model.load('../trained_policy/'+model_path+'/'+model_name+'_muscle.pt')    

	def ComputeTDandGAE(self):  
		self.exo_replay_buffer.Clear()    
		self.human_replay_buffer.Clear()    
		self.muscle_buffer = {}     

		self.sum_return_exo = 0.0
		self.sum_return_human = 0.0    
		for epi in self.total_episodes:  
			data = epi.GetData()   
			size = len(data)  
			if size == 0:
				continue  
			
			states_exo, actions_exo, rewards_exo, values_exo, logprobs_exo, \
			states_human, actions_human, rewards_human, values_human, logprobs_human = zip(*data)

			if self.use_exo: 
				values_exo = np.concatenate((values_exo, np.zeros(1)), axis=0)
				advantages_exo = np.zeros(size)  
				ad_exo = 0   
   
			values_human = np.concatenate((values_human, np.zeros(1)), axis=0)
			advantages_human = np.zeros(size)  
			ad_human = 0   

			epi_return_exo = 0.0  
			epi_return_human = 0.0    
			for i in reversed(range(len(data))):   
				# for exo  
				epi_return_exo += rewards_exo[i]  

				if self.use_exo: 
					delta_exo = rewards_exo[i] + values_exo[i+1] * self.gamma - values_exo[i]
					ad_exo = delta_exo + self.gamma * self.lb * ad_exo
					advantages_exo[i] = ad_exo 
    
				# for human 
				epi_return_human += rewards_human[i]   
				delta_human = rewards_human[i] + values_human[i+1] * self.gamma - values_human[i]
				ad_human = delta_human + self.gamma * self.lb * ad_human
				advantages_human[i] = ad_human
    
			self.sum_return_exo += epi_return_exo
			self.sum_return_human += epi_return_human  

			if self.use_exo: 
				TD_exo = values_exo[:size] + advantages_exo  

			TD_human = values_human[:size] + advantages_human  
			
			for i in range(size):
				if self.use_exo: 
					self.exo_replay_buffer.Push(states_exo[i], actions_exo[i], logprobs_exo[i], TD_exo[i], advantages_exo[i])  
				self.human_replay_buffer.Push(states_human[i], actions_human[i], logprobs_human[i], TD_human[i], advantages_human[i])   
	
		self.num_episode = len(self.total_episodes)   
		self.num_tuple = len(self.human_replay_buffer.buffer)    
		print('SIM : {}'.format(self.num_tuple))
		self.num_tuple_so_far += self.num_tuple

		if self.use_muscle:    
			# muscle calculation  
			self.env.ComputeMuscleTuples()    

			self.muscle_buffer['JtA'] = self.env.GetMuscleTuplesJtA()
			self.muscle_buffer['TauDes'] = self.env.GetMuscleTuplesTauDes()
			self.muscle_buffer['L'] = self.env.GetMuscleTuplesL()   
			self.muscle_buffer['b'] = self.env.GetMuscleTuplesb()    
			print(self.muscle_buffer['JtA'].shape)   
  
	def GenerateTransitions(self):    
		self.total_episodes = []   

		states_exo = [None]*self.num_slaves      
		states_human = [None]*self.num_slaves      
		states_exo = self.env.GetExoStates()       
		states_human = self.env.GetStates()    

		# states_human = self.env.GetHumanStates()    

		# action  
		actions_exo = [None]*self.num_slaves   
		actions_human = [None]*self.num_slaves   

		# exo  
		rewards_exo = [None]*self.num_slaves  
		rewards_human = [None]*self.num_slaves    

		# values 
		values_exo = [None]*self.num_slaves  
		values_human = [None]*self.num_slaves    

		logprobs_exo = [None]*self.num_slaves
		logprobs_human = [None]*self.num_slaves  
  
		local_step = 0  
		terminated = [False]*self.num_slaves  

		counter = 0  
		counter_list = [0]*self.num_slaves   
  
		while True:
			counter += 1  
			if counter%10 == 0:   
				print('SIM : {}'.format(local_step),end='\r')    
       
			# human action   
			a_dist_human,v_human = self.human_model(Tensor(states_human))    
			actions_human = a_dist_human.sample().cpu().detach().numpy()    
			logprobs_human = a_dist_human.log_prob(Tensor(actions_human)).cpu().detach().numpy().reshape(-1)
			values_human = v_human.cpu().detach().numpy().reshape(-1)    

   			# set actions seperately    
			self.env.SetHumanActions(actions_human)    

			self.env.UpdateHumanActionBuffers(actions_human)      
   
			if self.use_exo:  
				# exo action  
				a_dist_exo,v_exo = self.exo_model(Tensor(states_exo))      
				actions_exo = a_dist_exo.sample().cpu().detach().numpy()     
				logprobs_exo = a_dist_exo.log_prob(Tensor(actions_exo)).cpu().detach().numpy().reshape(-1)
				values_exo = v_exo.cpu().detach().numpy().reshape(-1)     

				# set actions of exo and human   
				# self.env.SetExoHumanActions(actions_exo, actions_human)     
				self.env.SetExoActions(actions_exo)     

				# update action buffer   
				self.env.UpdateExoActionBuffers(actions_exo)    

			# use muscle  
			if self.use_muscle:    
				mt = Tensor(self.env.GetMuscleTorques())  
				for i in range(self.num_simulation_per_control//2):    
					dt = Tensor(self.env.GetDesiredTorques())    
					activations = self.muscle_model(mt,dt).cpu().detach().numpy()    
					self.env.SetActivationLevels(activations)     
					# self.env.Steps(2, i*2)    
					self.env.Steps(2)   
			else:
				self.env.StepsAtOnce()       

			# state buffer update  
			self.env.UpdateStateBuffers()      

			# update torque buffer 
			self.env.UpdateTorqueBuffer()      
   
			for j in range(self.num_slaves):     
				nan_occur = False    
				terminated_state = True    
				
				if self.use_exo: 
					if np.any(np.isnan(states_exo[j])) or np.any(np.isnan(actions_exo[j])) or np.any(np.isnan(values_exo[j])) or np.any(np.isnan(logprobs_exo[j])) or\
						np.any(np.isnan(states_human[j])) or np.any(np.isnan(actions_human[j])) or np.any(np.isnan(values_human[j])) or np.any(np.isnan(logprobs_human[j])):    
						nan_occur = True  
					
					elif self.env.IsEndOfEpisode(j) is False:
						terminated_state = False 
						
						rewards_exo[j] = self.env.GetExoReward(j)  
						rewards_human[j] = self.env.GetHumanReward(j)    

						if (np.any(np.isnan(rewards_exo[j]))) or (np.any(np.isnan(rewards_human[j]))):  
							pass
						else:  
							self.episodes[j].Push(states_exo[j], actions_exo[j], rewards_exo[j], values_exo[j], logprobs_exo[j], \
																		states_human[j], actions_human[j], rewards_human[j], values_human[j], logprobs_human[j])  
						local_step += 1   
						counter_list[j] += 1    
				else: 
					if np.any(np.isnan(states_human[j])) or np.any(np.isnan(actions_human[j])) or np.any(np.isnan(values_human[j])) or np.any(np.isnan(logprobs_human[j])):    
						nan_occur = True  
					
					elif self.env.IsEndOfEpisode(j) is False:
						terminated_state = False 
						
						rewards_exo[j] = self.env.GetExoReward(j)  
						rewards_human[j] = self.env.GetHumanReward(j)    

						if (np.any(np.isnan(rewards_exo[j]))) or (np.any(np.isnan(rewards_human[j]))):  
							pass
						else:  
							self.episodes[j].Push(states_exo[j], actions_exo[j], rewards_exo[j], values_exo[j], logprobs_exo[j], \
																		states_human[j], actions_human[j], rewards_human[j], values_human[j], logprobs_human[j])  
						local_step += 1   
						counter_list[j] += 1    

				if terminated_state or (nan_occur is True):  
					counter_list[j] = 0 
					if (nan_occur is True): 
						self.episodes[j].Pop()   
      
					self.total_episodes.append(self.episodes[j])   
					self.episodes[j] = EpisodeBuffer()   

					self.env.Reset(True,j)  
					
					# print("exo shape :")  
					# print(self.env.GetHumanActions(j))  
					# self._action_filter_exo[j].init_history(self.env.GetExoActions(j)[:self.num_exo_action])   
					# self._action_filter_human[j].init_history(self.env.GetHumanActions(j)[:self.num_human_action])       

			if local_step >= self.buffer_size:  
				break   
			
			if self.use_exo: 
				states_exo = self.env.GetExoStates()    

			# states_human = self.env.GetHumanStates()    
			states_human = self.env.GetStates()    

	def OptimizeSimulationHumanNN(self):  
		all_transitions = np.array(self.human_replay_buffer.buffer, dtype=object)     
		for j in range(self.num_epochs):
			np.random.shuffle(all_transitions)
			for i in range(len(all_transitions)//self.batch_size):
				transitions = all_transitions[i*self.batch_size:(i+1)*self.batch_size]
				batch = Transition(*zip(*transitions))

				stack_s = np.vstack(batch.s).astype(np.float32)
				stack_a = np.vstack(batch.a).astype(np.float32)
				stack_lp = np.vstack(batch.logprob).astype(np.float32)
				stack_td = np.vstack(batch.TD).astype(np.float32)
				stack_gae = np.vstack(batch.GAE).astype(np.float32)
				
				a_dist,v = self.human_model(Tensor(stack_s))
    
				'''Critic Loss'''
				loss_critic = ((v-Tensor(stack_td)).pow(2)).mean()
				
				'''Actor Loss'''
				ratio = torch.exp(a_dist.log_prob(Tensor(stack_a))-Tensor(stack_lp))
				stack_gae = (stack_gae-stack_gae.mean())/(stack_gae.std()+ 1E-5)
				stack_gae = Tensor(stack_gae)
				surrogate1 = ratio * stack_gae
				surrogate2 = torch.clamp(ratio,min =1.0-self.clip_ratio,max=1.0+self.clip_ratio) * stack_gae
				loss_actor = - torch.min(surrogate1,surrogate2).mean()
				'''Entropy Loss'''
				loss_entropy = - self.w_entropy * a_dist.entropy().mean()

				self.loss_actor_human = loss_actor.cpu().detach().numpy().tolist()
				self.loss_critic_human = loss_critic.cpu().detach().numpy().tolist()
				
				loss = loss_actor + loss_entropy + loss_critic

				self.optimizer_human.zero_grad()    
				loss.backward(retain_graph=True)   
				for param in self.human_model.parameters():  
					if param.grad is not None:  
						param.grad.data.clamp_(-0.5,0.5)  
				self.optimizer_human.step()   
			print('Optimizing sim nn : {}/{}'.format(j+1,self.num_epochs),end='\r')
		print('')
  
	def OptimizeSimulationExoNN(self): 
		all_transitions = np.array(self.exo_replay_buffer.buffer,dtype=object)  
		for j in range(self.num_epochs): 
			np.random.shuffle(all_transitions) 
			for i in range(len(all_transitions)//self.batch_size):
				transitions = all_transitions[i*self.batch_size:(i+1)*self.batch_size]
				batch = Transition(*zip(*transitions))  

				stack_s = np.vstack(batch.s).astype(np.float32)

				stack_a = np.vstack(batch.a).astype(np.float32)
				stack_lp = np.vstack(batch.logprob).astype(np.float32)
				stack_td = np.vstack(batch.TD).astype(np.float32)
				stack_gae = np.vstack(batch.GAE).astype(np.float32)
				
				a_dist,v = self.exo_model(Tensor(stack_s))     
				loss_critic = ((v-Tensor(stack_td)).pow(2)).mean()      
				ratio = torch.exp(a_dist.log_prob(Tensor(stack_a))-Tensor(stack_lp))
				stack_gae = (stack_gae-stack_gae.mean())/(stack_gae.std()+ 1E-5)
				stack_gae = Tensor(stack_gae)
				surrogate1 = ratio * stack_gae  
				surrogate2 = torch.clamp(ratio,min =1.0-self.clip_ratio,max=1.0+self.clip_ratio) * stack_gae
				loss_actor = - torch.min(surrogate1,surrogate2).mean()
				'''Entropy Loss'''
				loss_entropy = - self.w_entropy * a_dist.entropy().mean()

				self.loss_actor_exo = loss_actor.cpu().detach().numpy().tolist()
				self.loss_critic_exo = loss_critic.cpu().detach().numpy().tolist()
				
				loss = loss_actor + loss_entropy + loss_critic

				self.optimizer_exo.zero_grad()   
				loss.backward(retain_graph=True)   
				for param in self.exo_model.parameters():   
					if param.grad is not None:  
						param.grad.data.clamp_(-0.5,0.5)  
				self.optimizer_exo.step()   
			print('Optimizing sim nn : {}/{}'.format(j+1,self.num_epochs),end='\r')  
		print('')  

	def generate_shuffle_indices(self, batch_size, minibatch_size):
		n = batch_size
		m = minibatch_size
		p = np.random.permutation(n)

		r = m - n%m  
		if r>0:
			p = np.hstack([p,np.random.randint(0,n,r)])

		p = p.reshape(-1,m)   
		return p

	def OptimizeMuscleNN(self):  
		for j in range(self.num_epochs_muscle):  
			minibatches = self.generate_shuffle_indices(self.muscle_buffer['JtA'].shape[0],self.muscle_batch_size)

			for minibatch in minibatches:
				stack_JtA = self.muscle_buffer['JtA'][minibatch].astype(np.float32)
				stack_tau_des =  self.muscle_buffer['TauDes'][minibatch].astype(np.float32)
				stack_L = self.muscle_buffer['L'][minibatch].astype(np.float32)  
				stack_L = stack_L.reshape(self.muscle_batch_size,self.num_human_action,self.num_muscles)
				stack_b = self.muscle_buffer['b'][minibatch].astype(np.float32)

				stack_JtA = Tensor(stack_JtA)
				stack_tau_des = Tensor(stack_tau_des)
				stack_L = Tensor(stack_L)
				stack_b = Tensor(stack_b)

				activation = self.muscle_model(stack_JtA,stack_tau_des)
				tau = torch.einsum('ijk,ik->ij',(stack_L,activation)) + stack_b

				loss_reg = (activation).pow(2).mean()
				loss_target = (((tau-stack_tau_des)/100.0).pow(2)).mean()   
				loss = 0.01*loss_reg + loss_target  

				self.optimizer_muscle.zero_grad()
				loss.backward(retain_graph=True)
				for param in self.muscle_model.parameters():
					if param.grad is not None:
						param.grad.data.clamp_(-0.5,0.5)  
				self.optimizer_muscle.step()   

			print('Optimizing muscle nn : {}/{}'.format(j+1,self.num_epochs_muscle),end='\r')
		self.loss_muscle = loss.cpu().detach().numpy().tolist()
		print('')  
  
	def OptimizeModel(self):  
		self.ComputeTDandGAE()     
		self.OptimizeSimulationHumanNN()    

		if self.use_exo:  
			self.OptimizeSimulationExoNN()    
		
		if self.use_muscle:    
			self.OptimizeMuscleNN()      
		
	def Train(self):    
		self.GenerateTransitions()    
		self.OptimizeModel()    

	def Evaluate(self,):   
		self.num_evaluation = self.num_evaluation + 1
		h = int((time.time() - self.tic)//3600.0)
		m = int((time.time() - self.tic)//60.0)
		s = int((time.time() - self.tic))
		m = m - h*60
		s = int((time.time() - self.tic))
		s = s - h*3600 - m*60   
	
		if self.num_episode == 0:  
			self.num_episode = 1  
		if self.num_tuple == 0:  
			self.num_tuple = 1  
		if self.max_return_human < self.sum_return_human/self.num_episode:
			self.max_return_human = self.sum_return_human/self.num_episode
			self.max_return_human_epoch = self.num_evaluation

		print('# {} === {}h:{}m:{}s ==='.format(self.num_evaluation,h,m,s))  
		print('||Num Transition So far    : {}'.format(self.num_tuple_so_far))
		print('||Num Transition           : {}'.format(self.num_tuple))
		print('||Num Episode              : {}'.format(self.num_episode))
		print('||Avg Human Return per episode   : {:.3f}'.format(self.sum_return_human/self.num_episode))
		print('||Avg Human Reward per transition: {:.3f}'.format(self.sum_return_human/self.num_tuple))  
		print('||Avg Exo Return per episode   : {:.3f}'.format(self.sum_return_exo/self.num_episode))
		print('||Avg Exo Reward per transition: {:.3f}'.format(self.sum_return_exo/self.num_tuple))  
		print('||Avg Step per episode     : {:.1f}'.format(self.num_tuple/self.num_episode))  
		print('||Max Avg Retun So far     : {:.3f} at #{}'.format(self.max_return_human,self.max_return_human_epoch))
  
		self.rewards_exo.append(self.sum_return_exo/self.num_episode)  
		self.rewards_human.append(self.sum_return_human/self.num_episode)  
		
		self.SaveModel()     
		
		print('=============================================')   
		wandb.log({ 
            "Loss actor human": self.loss_actor_human, 
            "Loss critic human": self.loss_critic_human,  
            "Loss actor exo": self.loss_actor_exo, 
            "Loss critic exo": self.loss_critic_exo,  
			"Loss Muscle": self.loss_muscle,
			"Num Transition So far": self.num_tuple_so_far,
			"Num Transition": self.num_tuple,  
			"Num Episode": self.num_episode, 
			"Avg Human Return per episode": self.sum_return_human/self.num_episode,
			"Avg Human Reward per transition": self.sum_return_human/self.num_tuple,  
			"Avg Exo Return per episode": self.sum_return_exo/self.num_episode,
			"Avg Exo Reward per transition": self.sum_return_exo/self.num_tuple,  
			"Avg Step per episode": self.num_tuple/self.num_episode,
			"Max Avg Retun So far": self.max_return_human, 
			"Max Avg Return Epoch": self.max_return_human_epoch}    
		)  
		print('=============================================')   
		return np.array(self.rewards_exo), np.array(self.rewards_human)  


import matplotlib  
import matplotlib.pyplot as plt   

plt.ion()

def Plot(y,title,num_fig=1,ylim=True):
	temp_y = np.zeros(y.shape)
	if y.shape[0]>5:
		temp_y[0] = y[0]
		temp_y[1] = 0.5*(y[0] + y[1])
		temp_y[2] = 0.3333*(y[0] + y[1] + y[2])
		temp_y[3] = 0.25*(y[0] + y[1] + y[2] + y[3])
		for i in range(4,y.shape[0]):
			temp_y[i] = np.sum(y[i-4:i+1])*0.2

	plt.figure(num_fig)
	plt.clf()
	plt.title(title)
	plt.plot(y,'b')
	
	plt.plot(temp_y,'r')

	plt.show()
	if ylim:
		plt.ylim([0,1])
	plt.pause(0.001)

import argparse
import os
if __name__=="__main__":  
	parser = argparse.ArgumentParser()  

	parser.add_argument('-lp', '--load_path', default=None, help='load model path')    
	parser.add_argument('-sp', '--save_path', default=None, help='save model path')    
	
	parser.add_argument('-n','--name',help='model name')    
	parser.add_argument('-d','--meta',help='meta file')     
	parser.add_argument('-a','--algorithm',help='mass nature tmech')     
	parser.add_argument('-t','--type',help='wm: with muscle, wo: without muscle')   
	parser.add_argument('-f','--flag',default='',help='recognize the main features')       

	parser.add_argument('-wp', '--wandb_project', default='junxi_training', help='wandb project name')
	parser.add_argument('-we', '--wandb_entity', default='markzhumi1805', help='wandb entity name')
	parser.add_argument('-wn', '--wandb_name', default='Test', help='wandb run name')
	parser.add_argument('-ws', '--wandb_notes', default='', help='wandb notes')   
 
	parser.add_argument('--max_iteration',type=int, default=5000, help='meta file')    
 
	args =parser.parse_args()    
 
	if args.meta is None:
		print('Provide meta file')
		exit()  
	else: 
		print("Load data from :", args.meta)       

	default_config = {
		"learning_rate": 0.001,
		"batch_size": 32,
		"num_epochs": 5,
	}

	with open("../config.yaml", "r") as f:  
		file_config = yaml.safe_load(f)   
	config = {**default_config, **file_config}    

	wandb.init(
		project=args.wandb_project, 
		name=args.wandb_name, 
		config=config  
    )    
 
	# args.max_iteration = config['max_iteration']  
 
	# save trained policy 
	nn_dir = '../trained_policy/' + args.save_path + '/'
	if not os.path.exists(nn_dir):        
		os.makedirs(nn_dir)      
	
	ppo = PPO(args.meta, save_path=nn_dir)      
	
	if args.load_path is not None:   
		ppo.LoadHumanModel(args.load_path, args.name)   
		ppo.LoadMuscleModel(args.load_path, args.name)   
	else:  
		ppo.SaveModel()   

	reward_dir = '../reward/' + args.save_path + '/'  
	if not os.path.exists(reward_dir):    
		os.makedirs(reward_dir)       
	
	file_name_exo_reward_path = '../reward/episode_reward_' + args.algorithm + '_' + args.type + '_exo.npy' 
	file_name_human_reward_path = '../reward/episode_reward_' + args.algorithm + '_' + args.type + '_human.npy'     
	episode_reward = []   
	print('num states: {}, num actions: {}'.format(ppo.env.GetNumState(),ppo.env.GetNumHumanAction()))  
	
	for i in range(ppo.max_iteration-5):      
		ppo.Train()        
		rewards_exo, rewards_human = ppo.Evaluate()         

		# Plot(rewards_exo,'reward_exo', 0, False)     
		# Plot(rewards_human,'reward_human', 0, False)       

		if i%100==0:  
			np.save(file_name_exo_reward_path, rewards_exo)       
			np.save(file_name_human_reward_path, rewards_human)        