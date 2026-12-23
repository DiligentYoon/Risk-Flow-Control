from __future__ import annotations

from isaaclab.utils import configclass
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.envs.common import ViewerCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG

from lib.curriculum.curriculum_cfg import CurriculumManagerCfg, CurriculumParamCfg
from lib.domain_randomizer.commander import UniformVelocityCommandCfg
from lib.utils.plot_utils import PNGSavePlotter
from lib.domain_randomizer.noise_model import build_multi_agent_noise_uniform_vector

from ..G1_base_env_cfg import G1BaseEnvCfg


@configclass
class G1LocoEnvCfg(G1BaseEnvCfg):
    ## ==================== Environment parameters ==================== ##
    episode_length_s = 10.0
    sim_dt = 0.002
    decimation = 5

    ## ========== Multi Agent Setting =========== ##
    history_length = 5
    possible_agents = ["arm", "leg"]
    action_space = {"arm": 11, "leg": 12}
    observation_space = {"arm": 264, "leg": 282} # (44*6, 47*6)
    state_space = {"arm": 540, "leg": 540} # 90*6
    num_agents = 2
    action_scale_factor = {"arm": [0.5, ()],
                           "leg": [0.5, ()]}

    ## ========== Single Agent Setting ========== ##
    # action_space = 23
    # observation_space = 89
    # state_space = None
    # num_agents = 1
    # action_scale_factor = 0.5

    ## ==================== Reward Shaping ==================== ##
    r_track_lin_vel: float = 8.0
    r_track_ang_vel: float = 6.0
    r_track_height: float = 2.0
    r_feet_gait: float = 8.0
    r_flat: float = 4.0
    r_cam_z: float = 10.0

    p_cam_xy: float = 0.01
    p_contact_force: float = 1.0e-5
    p_support_xy: float = 2.0
    p_lin_vel_z: float = 2.0
    p_ang_vel_xy: float = 2.0
    p_joint_torque: float = 5.0e-5
    p_joint_torque_limit: float = 5.0e-4
    p_joint_vel: float = 5.0e-3
    p_joint_acc: float = 5.0e-7

    p_limits: float = 10.0
    p_deviation_swing: float = 1.0
    p_deviation_hip: float = 1.0
    p_deviation_arm: float = 5.0
    p_action_rate: float = 0.05

    p_termination: float = 200
    termination_height: float = 0.3
    target_height = 0.78

    # ===== Gait guidance ===== #
    time_period = 0.5

    ## ============== Self collision =============== ##
    allowed_collision_bodies = [
        "left_ankle_pitch_link",
        "left_ankle_roll_link",
        "right_ankle_pitch_link",
        "right_ankle_roll_link",
    ]

    ## ============== Curriculum =============== ##
    curriculum = CurriculumManagerCfg(
        params=[
            CurriculumParamCfg(
                name="arm_deviation_weight",
                attr_path="cfg/p_deviation_arm",
                start_value=2.0,
                end_value=5.0,
                schedule="linear",
                schedule_kwargs={"warmup": 0.4, "endup": 0.7},
            ),
            CurriculumParamCfg(
                name="swing_deviation_weight",
                attr_path="cfg/p_deviation_swing",
                start_value=2.0,
                end_value=8.0,
                schedule="linear",
                schedule_kwargs={"warmup": 0.4, "endup": 0.7},
            ),
            CurriculumParamCfg(
                name="cam_weight",
                attr_path="cfg/p_cam_xy",
                start_value=0.01,
                end_value=0.05,
                schedule="linear",
                schedule_kwargs={"warmup": 0.4, "endup": 0.7},
            ),
            CurriculumParamCfg(
                name="ang_vel_weight",
                attr_path="cfg/p_ang_vel_xy",
                start_value=0.5,
                end_value=4.0,
                schedule="linear",
                schedule_kwargs={"warmup": 0.4, "endup": 0.7},
            ),
        ]
    )

    ## ============== Commander =============== ##
    commands: UniformVelocityCommandCfg = UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(3.0, 4.0),
        prob_standing_envs=0.2,
        prob_heading_envs=0.0,
        heading_command=False,
        heading_control_stiffness=0.0,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 1.5),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-1.0, 1.0),
        ),
    )

    ## ============== Visualization =============== ##
    goal_vel_visualizer_cfg: VisualizationMarkersCfg = GREEN_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_goal"
    )

    current_vel_visualizer_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_current"
    )

    goal_ang_vel_visualizer_cfg: VisualizationMarkersCfg = GREEN_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/angular_velocity_goal"
    )

    current_ang_vel_visualizer_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/angular_velocity_current"
    )

    goal_vel_visualizer_cfg.markers["arrow"].scale = (0.3, 0.3, 0.3)
    current_vel_visualizer_cfg.markers["arrow"].scale = (0.3, 0.3, 0.3)
    goal_ang_vel_visualizer_cfg.markers["arrow"].scale = (0.3, 0.3, 0.3)
    current_ang_vel_visualizer_cfg.markers["arrow"].scale = (0.3, 0.3, 0.3)

    ## ============== Lazy init =============== ##
    def __post_init__(self):
        super().__post_init__()
        self.sim.dt = self.sim_dt
        self.sim.render_interval = self.decimation

        if self.num_agents > 1:
            shared_noise_groups = {
                "base_ang_vel":   {"dim": 3, "min": -0.2,  "max": 0.2},
                "gravity_vector": {"dim": 3, "min": -0.05, "max": 0.05},
                "command":        {"dim": 3, "min": 0.0,   "max": 0.0},
                "phase":          {"dim": 2, "min": 0.0,   "max": 0.0},
            }

            agent_noise_groups = {}
            for agent in self.possible_agents:
                num_joints = self.action_space[agent]

                groups = {
                    "base_ang_vel":     None,
                    "gravity_vector":   None,
                    "command":          None,
                    "phase":            None,
                    "joint_pos": {"dim": num_joints, "min": -0.01, "max": 0.01},
                    "joint_vel": {"dim": num_joints, "min": -1.0, "max": 1.0},
                    "previous_actions": {"dim": num_joints, "min": 0.0, "max": 0.0},
                }

                if self.history_length > 0:
                    current_info_dim = sum(shared_noise_groups[name]["dim"] if spec is None else spec["dim"] for name, spec in groups.items())
                    groups["hist_info"] = {"dim": self.history_length * current_info_dim, "min": 0.0, "max": 0.0}

                agent_noise_groups[agent] = groups

            self.observation_noise_type = "uniform"
            self.observation_noise_params = build_multi_agent_noise_uniform_vector(shared_groups=shared_noise_groups,
                                                                                   agent_groups=agent_noise_groups,
                                                                                   operation="add")

            # Validate noise layout dimensions
            for agent in self.possible_agents:
                assert (self.observation_noise_params["layouts"][agent]["dim"] == self.observation_space[agent]), f"{agent}: Noise layout dimension mismatch"


@configclass
class G1LocoPlayEnvCfg(G1LocoEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observation_noise_type = None
        self.observation_noise_params = None

        self.episode_length_s = 30.0
        self.viewer = ViewerCfg(
            origin_type="asset_root",
            asset_name="robot",
            env_index=0,
            eye=(0.0, 3.0, 0.5),
            lookat=(0.0, 0.0, 0.0),
        )

        self.commands.prob_standing_envs = 0.5

        self.plotter = PNGSavePlotter

        self.viz_data = {
            # Leg
            "left_hip_pitch_joint_torque (Nm)": 0.0,
            "right_hip_pitch_joint_torque (Nm)": 0.0,
            "left_hip_roll_joint_torque (Nm)": 0.0,
            "right_hip_roll_joint_torque (Nm)": 0.0,
            "left_hip_yaw_joint_torque (Nm)": 0.0,
            "right_hip_yaw_joint_torque (Nm)": 0.0,
            "left_knee_joint_torque (Nm)": 0.0,
            "right_knee_joint_torque (Nm)": 0.0,
            "left_ankle_pitch_joint_torque (Nm)": 0.0,
            "right_ankle_pitch_joint_torque (Nm)": 0.0,
            "left_ankle_roll_joint_torque (Nm)": 0.0,
            "right_ankle_roll_joint_torque (Nm)": 0.0,

            # Arm
            "waist_yaw_joint_torque (Nm)": 0.0,
            "left_shoulder_pitch_joint_torque (Nm)": 0.0,
            "right_shoulder_pitch_joint_torque (Nm)": 0.0,
            "left_shoulder_roll_joint_torque (Nm)": 0.0,
            "right_shoulder_roll_joint_torque (Nm)": 0.0,
            "left_shoulder_yaw_joint_torque (Nm)": 0.0,
            "right_shoulder_yaw_joint_torque (Nm)": 0.0,
            "left_elbow_joint_torque (Nm)": 0.0,
            "right_elbow_joint_torque (Nm)": 0.0,
            "left_wrist_roll_joint_torque (Nm)": 0.0,
            "right_wrist_roll_joint_torque (Nm)": 0.0,
        }

        self.scene.num_envs = 1
