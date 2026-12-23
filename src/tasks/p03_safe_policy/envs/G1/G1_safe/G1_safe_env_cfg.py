
from __future__ import annotations

from isaaclab.utils import configclass
from isaaclab.envs.common import ViewerCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import EventTermCfg as EventTerm

from lib.utils.plot_utils import PNGSavePlotter
from lib.curriculum.curriculum_cfg import CurriculumManagerCfg, CurriculumParamCfg

from tasks.p02_safety_value.envs.G1.G1_base_env_cfg import G1BaseEnvCfg
from tasks.p03_safe_policy.envs.G1.mdp.randomizer import reset_state_from_dataset

# Environment for training Reach-avoid network
@configclass
class G1SafeEnvCfg(G1BaseEnvCfg):
    ## ==================== Environment parameters ==================== ##
    episode_length_s = 3.0
    sim_dt = 0.002
    decimation = 5

    ## ========== Multi Agent Setting =========== ##
    history_length = 5
    possible_agents = ["arm", "leg"]
    action_space = {"arm": 11, "leg": 12}
    observation_space = {"arm": 234, "leg": 252} # (39*6, 42*6)
    state_space = {"arm": 510, "leg": 510} # 85*6
    num_agents = 2
    action_scale_factor = {"arm": [0.5, ()],
                           "leg": [0.5, ()]}

    ## ========== Single Agent Setting ========== ##
    # action_space = 23
    # observation_space = 78
    # state_space = 79
    # num_agents = 1
    # action_scale_factor = 0.5

    # === safety value config === #
    safety_history_length = 5
    safety_state_space = 312 # 52*6

    termination_height  = 0.3
    phi_max = 3.14/4
    
    # ==== Reward ===== #
    r_anchor_delta_safety: float = 10.0

    p_pred_error: float = 10.0
    p_lin_vel: float = 2.0
    p_ang_vel: float = 2.0
 
    p_deviation_leg: float = 1.0
    p_deviation_arm: float = 1.0

    p_limits: float = 10.0
    p_joint_torque: float = 1.0e-5
    p_joint_torque_limit: float = 1.0e-4
    p_joint_vel: float = 1.0e-5
    p_joint_acc: float = 1.0e-6
    p_action_rate: float = 0.1
    
    p_fail: float = 0


    ## ============== Self collision =============== ##
    allowed_collision_bodies = [
        "left_ankle_pitch_link",
        "left_ankle_roll_link",
        "right_ankle_pitch_link",
        "right_ankle_roll_link",
    ]

    curriculum = CurriculumManagerCfg(
        params=[
            # CurriculumParamCfg(
            #     name="arm_deviation_weight",
            #     attr_path="cfg/p_deviation_arm",
            #     start_value=0.1,
            #     end_value=1.0,
            #     schedule="linear",
            #     schedule_kwargs={
            #         "warmup": 0.4,
            #         "endup":  0.7
            #     }
            # ),
            # CurriculumParamCfg(
            #     name="leg_deviation_weight",
            #     attr_path="cfg/p_deviation_leg",
            #     start_value=1.0,
            #     end_value=1.0,
            #     schedule="linear",
            #     schedule_kwargs={
            #         "warmup": 0.4,
            #         "endup":  0.7
            #     }
            # ),
            # CurriculumParamCfg(
            #     name="lin_vel_weight",
            #     attr_path="cfg/p_lin_vel",
            #     start_value=0.1,
            #     end_value=2.0,
            #     schedule="linear",
            #     schedule_kwargs={
            #         "warmup": 0.4,
            #         "endup":  0.7
            #     }
            # ),
            # CurriculumParamCfg(
            #     name="ang_vel_weight",
            #     attr_path="cfg/p_ang_vel",
            #     start_value=0.1,
            #     end_value=2.0,
            #     schedule="linear",
            #     schedule_kwargs={
            #         "warmup": 0.4,
            #         "endup":  0.7
            #     }
            # ),
            # CurriculumParamCfg(
            #     name="joint_acc_weight",
            #     attr_path="cfg/p_joint_acc",
            #     start_value=5.0e-7,
            #     end_value=1.0e-6,
            #     schedule="linear",
            #     schedule_kwargs={
            #         "warmup": 0.4,
            #         "endup":  0.7
            #     }
            # ),
        ]
    )

    def __post_init__(self):
        super().__post_init__()
        self.sim.dt = self.sim_dt
        self.sim.render_interval = self.decimation

        # if self.num_agents > 1:
        #     shared_noise_groups = {
        #         "base_ang_vel":   {"dim": 3, "min": -0.2,  "max": 0.2},
        #         "gravity_vector": {"dim": 3, "min": -0.05, "max": 0.05},
        #         "command":        {"dim": 3, "min": 0.0,   "max": 0.0},
        #         "phase":          {"dim": 2, "min": 0.0,   "max": 0.0},
        #     }

        #     agent_noise_groups = {}
        #     for agent in self.possible_agents:
        #         num_joints = self.action_space[agent]

        #         groups = {
        #             "base_ang_vel":     None,
        #             "gravity_vector":   None,
        #             "command":          None,
        #             "phase":            None,
        #             "joint_pos": {"dim": num_joints, "min": -0.01, "max": 0.01},
        #             "joint_vel": {"dim": num_joints, "min": -1.0, "max": 1.0},
        #             "previous_actions": {"dim": num_joints, "min": 0.0, "max": 0.0},
        #         }

        #         if self.history_length > 0:
        #             current_info_dim = sum(shared_noise_groups[name]["dim"] if spec is None else spec["dim"] for name, spec in groups.items())
        #             groups["hist_info"] = {"dim": self.history_length * current_info_dim, "min": 0.0, "max": 0.0}

        #         agent_noise_groups[agent] = groups

        #     self.observation_noise_type = "uniform"
        #     self.observation_noise_params = build_multi_agent_noise_uniform_vector(shared_groups=shared_noise_groups,
        #                                                                            agent_groups=agent_noise_groups,
        #                                                                            operation="add")

        #     # Validate noise layout dimensions
        #     for agent in self.possible_agents:
        #         assert (self.observation_noise_params["layouts"][agent]["dim"] == self.observation_space[agent]), f"{agent}: Noise layout dimension mismatch"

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
class G1SafePlayEnvCfg(G1SafeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observation_noise_type = None
        self.observation_noise_params = None
        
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