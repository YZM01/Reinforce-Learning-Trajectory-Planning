#引入模块----------------------------------
import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np
#------------------------------------------

#自定义模块--------------------------------
from robot.robot import Robot
from visiualization import Visiualization
from environment import Environment
from agent.PPO_agent import PPOAgent
from agent.SAC_agent import SACAgent
#------------------------------------------

#注意事项--------------------------------
# 1.现在的输入：初始角度、目标角度、角度偏差
#------------------------------------------

# 主体-------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Train:
    
    def __init__(self, environment:Environment):
        self.agent = PPOAgent(state_dim = environment.state_dim, action_dim = environment.action_dim)
        # self.agent = SACAgent(state_dim = 12, action_dim = 6)
        self.robot = Robot()
        self.max_episodes = 1000
        self.environment = environment

        self.training_parameter_saving_path = None
        

    def train(self):
        for episode in range(self.max_episodes):
            state = torch.FloatTensor(self.environment.train_reset()).to(device)

            done_or_not = 0

            for step in range(self.environment.max_steps):
                action, origin_action, log_prob = self.agent.policy.act(state)

                next_state, reward, done = self.environment.step(
                    action.detach().cpu().numpy()
                )

                self.agent.memory.states.append(state)
                self.agent.memory.actions.append(action)
                self.agent.memory.logprobs.append(log_prob)
                self.agent.memory.rewards.append(reward)
                self.agent.memory.dones.append(done)
                self.agent.memory.origin_actions.append(origin_action)

                state = torch.FloatTensor(next_state).to(device)

                if done:
                    done_or_not = done
                    break

            if len(self.agent.memory.states) > 2000:
                self.agent.update()
                self.agent.memory.clear()

            print(f"Episode {episode + 1} finished")

            # 输出最终误差
            angles_error, posture_error = self.environment.error_calculate(angles = self.environment.theta, target_angles = self.environment.target)
            print(f"角度误差为：{angles_error}")
            print(f"位置误差为：{posture_error[:3]}")
            # 检测抵达
            if done_or_not:
                print(f"第{episode + 1}次成功抵达！------------------------------------------------")
                done_or_not = 0

        return 0


    