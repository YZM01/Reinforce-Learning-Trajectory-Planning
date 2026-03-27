#引入模块----------------------------------
import numpy as np
#------------------------------------------

#自定义模块--------------------------------
from robot import Robot
from visiualization import Visiualization
from environment import Environment
from agent.PPO_agent import PPO_Agent
from agent.SAC_agent import SAC_Agent
#------------------------------------------

#注意事项--------------------------------
# 1.所有的输入和输出为角度制
#------------------------------------------

# 主体-------------------------------------

if __name__ == "__main__":

    robot = Robot()
    PPO_agent = PPO_Agent()
    environment = Environment(robot, PPO_agent)
    visiualization = Visiualization()

    big_theta = np.zeros((100, 6))
    big_posture = np.zeros((100, 6))

    for i in range(100):
        min_deg = robot.theta_limit[:, 0]
        max_deg = robot.theta_limit[:, 1]
        
        deg = np.random.uniform(min_deg, max_deg)

        robot.theta[:] = deg

        robot.forward_kinematics()

        big_theta[i] = robot.theta

        big_posture[i] = robot.posture[6]

    for i in range(100):
        for j in range(6):
            print(f"{big_posture[i][j]} ", end="")
        
        print("")

    print("")
    print("=============================")
    
    for i in range(100):
        for j in range(6):
            print(f"{big_theta[i][j]} ", end="")
        
        print("")




    # radii = robot.axial_body_width

    # visiualization.visiualize(points, radii)
