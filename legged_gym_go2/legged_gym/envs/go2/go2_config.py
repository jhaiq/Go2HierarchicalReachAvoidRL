import os

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

# 权重路径按包位置解析，换机器/换目录都不用改代码
_LOGS_DIR = os.path.join(LEGGED_GYM_ROOT_DIR, 'legged_gym', 'logs')
# train_reach_avoid.py 把 run 输出写在项目根的 logs/ 下，与上面的预训练权重目录不同
_TRAIN_LOGS_DIR = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs')

class GO2RoughCfg( LeggedRobotCfg ):
    class env:
        num_envs = 4096
        # num_envs = 2
        num_observations = 45
        num_privileged_obs = None # if not None a priviledge_obs_buf will be returned by step() (critic obs for assymetric training). None is returned otherwise
        num_actions = 12
        env_spacing = 3.  # not used with heightfields/trimeshes
        send_timeouts = True # send time out information to the algorithm
        episode_length_s = 20 # episode length in seconds
        test = False


    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.42] # x,y,z [m]
        default_joint_angles = { # = target angles [rad] when action = 0.0

            'FL_hip_joint': 0.1,   # [rad]
            'FL_thigh_joint': 0.8,     # [rad]
            'FL_calf_joint': -1.5,   # [rad]


            'FR_hip_joint': -0.1 ,  # [rad]
            'FR_thigh_joint': 0.8,     # [rad]
            'FR_calf_joint': -1.5,  # [rad]



            'RL_hip_joint': 0.1,   # [rad]
            'RL_thigh_joint': 1.,   # [rad]
            'RL_calf_joint': -1.5,    # [rad]


            'RR_hip_joint': -0.1,   # [rad]
            'RR_thigh_joint': 1.,   # [rad]
            'RR_calf_joint': -1.5,    # [rad]



        }

    # 定义target和unsafe sphere
    class rewards_ext:
        # 多障碍物配置 - 从 point_goal_avoid.py 等比例放大 (缩放比例: 6/1.8 ≈ 3.33)
        # 原始环境: boundary=1.8m, 障碍物半径=0.2m, 目标半径=0.3m
        # 缩放后环境: boundary=6m, 障碍物半径≈0.67m, 目标半径≈1.0m

        # 8个障碍物位置 (从原始位置 × 3.33 缩放)
        unsafe_spheres_pos = [
            [-2.66, -3.66, 0.4],  # 原: [-0.8, -1.1]
            [ 4.00, -3.00, 0.4],  # 原: [1.2, -0.9]
            [-3.66,  2.33, 0.4],  # 原: [-1.1, 0.7]
            [ 3.00,  4.33, 0.4],  # 原: [0.9, 1.3]
            [ 0.33, -4.00, 0.4],  # 原: [0.1, -1.2]
            [-4.33, -0.33, 0.4],  # 原: [-1.3, -0.1]
            [ 2.66,  0.33, 0.4],  # 原: [0.8, 0.1]
            [-0.66,  3.33, 0.4],
            [-2.00,  2.00, 0.4],
            [-2.00,  1.00, 0.4],
            [5.00,  0.00, 0.4],
            [2.00,  -2.00, 0.4],
            [-0.5,  -2.5, 0.4],
            [-4.00,  -2.00, 0.4], #原: [-0.2, 1.0]
        ]
        unsafe_sphere_radius = 0.25  # 原: 0.2m × 3.33 ≈ 0.67m
        boundary_margin = 0.25

        # 目标位置 (保持在原点附近)
        target_sphere_pos = [0.0, 0.0, 0.4]    # [m]
        target_sphere_radius = 0.5             # 原: 0.3m × 3.33 ≈ 1.0m

        # # 兼容性: 保留单个障碍物配置 (使用第一个障碍物)
        # unsafe_sphere_pos = [-2.66, -3.66, 0.4]
        unsafe_radius_h_eval_scale = 2.0  # 扩大判定半径来计算安全指标h(x)

        # 安全边际惩罚：距惩罚边界（h(x) 边界 + margin_buffer）不足 margin_band 时按平方递增加代价，
        # 贴到惩罚边界处约等于 margin_penalty，越界后继续增长（与 g 同量纲，g 约为 100/米）
        margin_band = 1.2
        margin_penalty = 300.0
        margin_buffer = 0.5  # forward-only 版 MuJoCo 在 (5,-5) 急弯切弯，min 掉到 0.357；0.35→0.5 把惩罚起点外推到 1.0 m
        # 时间成本：每个高层步（0.1 s）在【圈外】g 上累加的代价，逼策略不要靠低速绕远磨到目标。
        # 只加在圈外（圈内 g 恒为 -300，保证 g<0 到达判定不被破坏）；与 100/m 的距离代价同量纲，
        # c=2 时多磨蹭 100 步 ≈ +200（等价 2 m 距离），足以压过保守绕远的收益。
        time_cost = 2.0

        # 障碍布局随机化：每个 env 每个 episode 重采样障碍位置（抖动网格，保证通道可通行）
        randomize_obstacles = False
        obstacle_grid_spacing = 2.4   # 4x4 网格间距 [m]
        obstacle_jitter = 0.5         # 每个格子内的位置抖动幅度 [m]
        obstacle_min_origin_dist = 1.3  # 障碍与目标（原点）的最小距离 [m]
        # 混合布局：按比例保留“配置给定布局 + 小幅抖动”的样本，兼顾网格随机化与原始地图
        mixed_layout_ratio = 0.0
        mixed_layout_jitter = 0.25  # 原始布局的位置抖动幅度 [m]

    class terrain(LeggedRobotCfg.terrain ):
        #使用平地而非三维地形
        # mesh_type = 'heightfield' # "heightfield" # none, plane, heightfield or trimesh
        mesh_type = 'plane' # "heightfield" # none, plane, heightfield or trimesh
        horizontal_scale = 0.1 # [m]
        vertical_scale = 0.005 # [m]
        border_size = 25 # [m]

        #关闭课程学习
        # curriculum = True
        curriculum = False
        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.
        # rough terrain only:

        #关闭地面高度起伏
        # measure_heights = True
        measure_heights = False
        measured_points_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] # 1mx1.6m rectangle (without center line)
        measured_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]
        selected = False # select a unique terrain type and pass all arguments
        terrain_kwargs = None # Dict of arguments for selected terrain
        max_init_terrain_level = 5 # starting curriculum state
        terrain_length = 12.
        terrain_width = 12.
        num_rows= 20 # number of terrain rows (levels)
        num_cols = 20 # number of terrain cols (types)
        # terrain types: [smooth slope, rough slope, stairs up, stairs down, discrete]
        terrain_proportions = [0.0, 0.6, 0.2, 0.2, 0.0]
        # trimesh only:
        slope_treshold = 0.75 # slopes above this threshold will be corrected to vertical surfaces

    class control( LeggedRobotCfg.control ):
        # PD Drive parameters:
        control_type = 'P'
        stiffness = {'joint': 20.}  # [N*m/rad]
        damping = {'joint': 0.5}     # [N*m*s/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4

    class asset( LeggedRobotCfg.asset ):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go2/urdf/go2.urdf'
        name = "go2"
        foot_name = "foot"
        penalize_contacts_on = ["base","thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        self_collisions = 1 # 1 to disable, 0 to enable...bitwise filter
    class domain_rand:
        randomize_friction = True
        friction_range = [0.5, 1.25]
        randomize_base_mass = False
        added_mass_range = [-0.5, 0.5]
        push_robots = True
        push_interval_s = 15
        max_push_vel_xy = 1.


    class rewards( LeggedRobotCfg.rewards ):
        soft_dof_pos_limit = 0.9
        base_height_target = 0.35
        touch_thr= 8 #N
        command_dead = 0.1
        class scales( LeggedRobotCfg.rewards.scales ):
            termination = -0.0
            tracking_lin_vel = 1.0
            tracking_ang_vel = 0.4
            lin_vel_z = -2.0
            #ang_vel_xy = -0.05
            orientation = -0.
            torques = -0.00001
            dof_vel = -0.
            dof_acc = -2.5e-7
            base_height = -0.3
            feet_air_time =  1.0 #这个最好保持为1 如果修改太了 腿可能会颤抖
            collision = -1.
            feet_stumble = -0.0
            action_rate = -0.01
            stand_still = -0.
            dof_pos_limits = -10.0

            hip_pos = -0.5
            #feet_contact_number=-0.2
            orientation_eular = 0.32
            feet_contact_forces = -0.01
            foot_slip = -0.05
            vel_mismatch_exp = 0.4 #速度权重
            no_fly  = 0.05
            #action_smoothness=-0.01

class GO2RoughCfgPPO( LeggedRobotCfgPPO ):
    class algorithm( LeggedRobotCfgPPO.algorithm ):
        entropy_coef = 0.01
    class runner( LeggedRobotCfgPPO.runner ):
        run_name = ''
        max_iterations = 16000
        experiment_name = 'rough_go2'
        save_interval = 500 # check for potential saves every this many iterations
        resume = True
        resume_path = os.path.join(_LOGS_DIR, "rough_go2", "Sep08_11-57-26_", "model_18500.pt") # updated from load_run and chkpt


class GO2HighLevelCfg(GO2RoughCfg):
    """高层导航策略配置"""

    seed = 1  # keep interfaces stable by using a fixed seed
    enable_manual_lidar = True
    lidar_max_range = 8.0
    lidar_num_bins = 36          # 障碍激光角分辨率 10°，用于分辨窄通道
    target_lidar_num_bins = 16
    target_lidar_max_range = 8.0
    extra_obstacle_features = True  # 最近障碍距离/方位 + 机头净空（4 维）
    displacement_feature = True     # 上一段位移（机体系 2 维），用于感知卡死
    displacement_scale = 0.1        # 位移归一化尺度 [m]：0.1 m/步 对应满量程（即 1 m/s）
    # 位移观测域随机化（仅训练）：模拟 MuJoCo 底层跟踪欠实现（实测跟踪比 0.55~0.80）
    # 与步态波动，缩小 Isaac→MuJoCo 位移特征的分布差；部署侧用真实位移，不做随机化
    displacement_dr = True
    displacement_dr_scale_min = 0.5   # 每个 episode 每 env 采样一个固定衰减系数
    displacement_dr_scale_max = 1.0
    displacement_dr_noise_std = 0.02  # 归一化观测单位的逐帧高斯噪声（≈2 mm/0.1s）
    # 禁止倒车：dispdr 系列策略钻了"全程满 vx=-1 倒车绕行"的空子，MuJoCo 后退跟踪差导致慢
    forward_only = True
    # vyaw 指令域随机化（仅训练）：MuJoCo 转向速率欠实现约 30~50%，急弯切弯的根因
    yaw_dr = True
    # mapmix 实验保持 m700 训练时的温和 yaw DR 不变（强 DR 已被 yawdr2 证伪：
    # 0.4/0.06 续训全线退化、终模 MuJoCo 66.7%）
    yaw_dr_scale_min = 0.6      # 逐 episode 固定衰减系数下界
    yaw_dr_scale_max = 1.0
    yaw_dr_noise_std = 0.03    # 逐高层步加性噪声（rad/s 指令单位，vyaw 满量程 0.8）

    class env(GO2RoughCfg.env):
        num_observations = 7  # placeholder; overwritten below
        num_actions = 3       # [vx, vy, vyaw]
        high_level_action_repeat = 5  # number of low-level steps per high-level action

    class rewards_ext(GO2RoughCfg.rewards_ext):
        # 高层训练时对每个 env 随机化障碍布局，逼迫策略真正使用激光观测而不是记住地图
        randomize_obstacles = True
        # mapmix(0.7) 已被证伪（6 个 ckpt 全劣于 m700），还原 m700 谱系口径 0.3
        mixed_layout_ratio = 0.3
        mixed_layout_jitter = 0.25

        # ---- 轨迹风格塑形（center 实验；从 m700 短续 50 轮探针，可整组归零关闭）----
        # 目标（用户图示红线）：间隙中两侧等距、机体直指目标、少横移、动作平滑。
        # 权重取保守值，量级参照 time_cost=2/步；每 10 轮 checkpoint 用 MuJoCo
        # 风格指标（body/vel 朝向误差、vy 比、贴边窗口）+ 安全套件早停。
        style_center_weight = 80.0       # (d2-d1)^2；0.5m 不平衡约 20/步
        style_center_flank_radius = 2.0  # 次近障碍 <2m 才视为通道并计居中罚
        style_heading_weight = 30.0      # 1-cos(机头,目标方位)；30° 约 4/步
        style_vy_weight = 10.0          # vy 动作平方罚，抑制螃蟹走
        style_action_rate_weight = 10.0  # 动作逐拍变化率，抑制蛇形抖动

class GO2HighLevelCfgPPO(LeggedRobotCfgPPO):
    """高层导航策略PPO配置"""

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01
        learning_rate = 3e-4  # model_330 续训：1e-3 在 331 轮引发坍缩，降到 1/3 稳定细调
        num_learning_epochs = 10
        num_mini_batches = 8
        num_steps_per_env = 200 # increase horizon to give more time to reach the goal

    class runner(LeggedRobotCfgPPO.runner):
        run_name = ''
        experiment_name = 'high_level_go2_center'
        # center：新增轨迹风格塑形（居中/朝向/横移/平滑），布局与 yaw DR 全部保持 m700 口径。
        # 从 m700（iter 700）只短续 50 轮到 750，每 10 轮 checkpoint，
        # 用 MuJoCo 风格指标+安全套件早停；无效/退化即放弃，yaml 仍指 m700。
        max_iterations = 750
        save_interval = 10
        # gh_dump_interval = 50  # iteration interval for dumping g/h tensors
        resume = True  # 观测/动作维度不变（66 维、forward_only），从 yawdr 最佳点 m700 续训
        resume_path = os.path.join(_TRAIN_LOGS_DIR, "high_level_go2_yawdr", "20261229-103714", "model_700.pt")
        # 底层策略模型路径
        low_level_model_path = os.path.join(_LOGS_DIR, "rough_go2", "Sep08_11-57-26_", "model_18500.pt")

_base_high_level_obs = 8
_target_dim = GO2HighLevelCfg.target_lidar_num_bins
_lidar_dim = GO2HighLevelCfg.lidar_num_bins if GO2HighLevelCfg.enable_manual_lidar else 0
_extra_dim = 4 if getattr(GO2HighLevelCfg, "extra_obstacle_features", False) else 0
_disp_dim = 2 if getattr(GO2HighLevelCfg, "displacement_feature", False) else 0
GO2HighLevelCfg.env.num_observations = _base_high_level_obs + _target_dim + _lidar_dim + _extra_dim + _disp_dim
