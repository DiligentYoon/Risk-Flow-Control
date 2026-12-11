
from __future__ import annotations

from isaaclab.utils import configclass
from isaaclab.envs.common import ViewerCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import EventTermCfg as EventTerm

from lib.utils.plot_utils import PNGSavePlotter
from lib.curriculum.curriculum_cfg import CurriculumManagerCfg, CurriculumParamCfg

from tasks.p02_safety_value.envs.R1.R1_base_env_cfg import R1BaseEnvCfg
from tasks.p03_safe_policy.envs.R1.mdp.randomizer import reset_state_from_dataset

# Environment for training Reach-avoid network
@configclass
class R1SafeEnvCfg(R1BaseEnvCfg):
    ## ==================== Environment parameters ==================== ##
    episode_length_s = 3.0
    sim_dt = 0.005
    decimation = 4

    ## ========== Multi Agent Setting =========== ##
    possible_agents = ["arm", "leg"]
    action_space = {"arm": 12, "leg": 12}
    observation_space = {"arm": 45, "leg": 45}
    state_space = {"arm": 82, "leg": 82}
    num_agents = 2
    action_scale_factor = {"arm": [0.5, ()],
                           "leg": [0.5, ()]}

    ## ========== Single Agent Setting ========== ##
    # action_space = 24
    # observation_space = 81
    # state_space = 82
    # num_agents = 1
    # action_scale_factor = 0.5

    # ===== Gait guidance ===== #
    time_period = 0.45

    # === safety value config === #
    safety_state_space = 57

    termination_height  = 0.3
    phi_max = 3.14/4
    
    # ==== Reward ===== #
    r_delta_safety: float = 10.0
    r_cam_z: float = 0.0
    
    p_pred_error: float = 10.0
    p_lin_vel: float = 1.0
    p_ang_vel: float = 1.0
    p_cam_xy: float = 0.0
    
    p_deviation_hip: float = 2.0
    p_deviation_arm: float = 0.01
    p_action_rate: float = 0.1
    p_limits: float = 10.0
    
    p_joint_torque: float = 5.0e-6
    p_joint_torque_limit: float = 5.0e-4
    p_joint_vel: float = 5.0e-4
    p_joint_acc: float = 1.0e-7
    p_fail: float = 500


    ## ============== Self collision =============== ##
    allowed_collision_bodies = [
        "left_ankle_pitch_link",
        "left_ankle_roll_link",
        "right_ankle_pitch_link",
        "right_ankle_roll_link",
    ]

    curriculum = CurriculumManagerCfg(
        params=[
            CurriculumParamCfg(
                name="arm_deviation_weight",
                attr_path="cfg/p_deviation_arm",
                start_value=0.01,
                end_value=0.1,
                schedule="linear",
                schedule_kwargs={
                    "warmup": 0.4,
                    "endup":  0.7
                }
            ),
            CurriculumParamCfg(
                name="lin_vel_weight",
                attr_path="cfg/p_lin_vel",
                start_value=0.5,
                end_value=2.0,
                schedule="linear",
                schedule_kwargs={
                    "warmup": 0.4,
                    "endup":  0.7
                }
            ),
            CurriculumParamCfg(
                name="ang_vel_weight",
                attr_path="cfg/p_ang_vel",
                start_value=0.5,
                end_value=2.0,
                schedule="linear",
                schedule_kwargs={
                    "warmup": 0.4,
                    "endup":  0.7
                }
            ),
            CurriculumParamCfg(
                name="joint_acc_weight",
                attr_path="cfg/p_joint_acc",
                start_value=1.0e-7,
                end_value=1.0e-6,
                schedule="linear",
                schedule_kwargs={
                    "warmup": 0.4,
                    "endup":  0.7
                }
            ),
        ]
    )

    def __post_init__(self):
        super().__post_init__()
        self.events.push_robot = None
        self.events.reset_robot_joints = None
        self.events.reset_base = EventTerm(
            func=reset_state_from_dataset,
            mode="reset",
            params={
                "dataset_path": "",
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )

# Environment for eveluating Reach-avoid network
@configclass
class R1SafePlayEnvCfg(R1SafeEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # curriculum
        self.curriculum = None

        # viewer
        self.viewer = ViewerCfg(
            origin_type="asset_root",
            asset_name="robot",
            env_index=0,
            eye=(0.0, 3.0, 0.5),
            lookat=(0.0, 0.0, 0.0)
        )

        # ==== Viz data ==== #
        self.plotter: PNGSavePlotter = PNGSavePlotter
        self.viz_data = {"real_risk_value": 0,
                         "pred_risk_value": 0,
                         "reach_avoid_value": 0,
                         "compensator_gamma": 0,
                         "compensator_gamma_sqrt": 0,
                         "compensator_factor": 0,
                         "prediction_error": 0}