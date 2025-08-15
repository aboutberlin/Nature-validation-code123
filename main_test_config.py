import yaml
import argparse
import os  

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

from main import PPO   


if __name__=="__main__":  
    parser = argparse.ArgumentParser()  
    parser.add_argument('-lp','--load_path',default=None,help='load model path')
    parser.add_argument('-n','--name',help='model name') 
    parser.add_argument('-sp','--save_path',default='nn',help='save model path')
    parser.add_argument('-d','--meta',help='meta file')  
    parser.add_argument('-a','--algorithm',help='mass nature tmech')   
    parser.add_argument('-t','--type',help='wm: with muscle, wo: without muscle')   
    parser.add_argument('-f','--flag',default='',help='recognize the main features')       

    parser.add_argument('-wp', '--wandb_project', default='junxi_training', help='wandb project name')
    parser.add_argument('-we', '--wandb_entity', default='markzhumi1805', help='wandb entity name')
    parser.add_argument('-wn', '--wandb_name', default='Test', help='wandb run name')
    parser.add_argument('-ws', '--wandb_notes', default='', help='wandb notes')   

    parser.add_argument('--max_iteration',type=int, default=50000, help='meta file')    

    args =parser.parse_args()    

    # args.meta = '../data/metadata_' + args.algorithm + '_' + args.type + '.txt' 

    ppo = PPO(args.meta, save_path='')       