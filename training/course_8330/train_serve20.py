"""Train one opening player with Mid_receive, anchored at frame 20 by default."""

import argparse
from copy import deepcopy
import json
from math import ceil, isfinite
from pathlib import Path
import traceback

from isaaclab.app import AppLauncher


LAUNCH_UP_REWARD_WEIGHT = 1.0
LAUNCH_UP_TARGET_MS = 8.0
LAUNCH_UP_FORWARD_TARGET_MS = 10.0
POST_HIT_BRAKE_WEIGHT = 4.5
COM_FEET_CENTER_WEIGHT = 1.53
REFERENCE_POSE_WEIGHT = 1.2
ROOT_VELOCITY_TRACK_WEIGHT = 9.0
JOINT_VELOCITY_TRACK_WEIGHT = 3.0
DEFAULT_ANCHOR_FRAME = 20
# Sweet spot in motion coordinates, measured with the official T1 URDF.
ANCHOR_SWEET_BY_FRAME = {
    18: (0.57191408, 0.21933001, 0.42822510),
    20: (0.68902373, 0.20046130, 0.54911220),
}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--anchor-frame", type=int, choices=tuple(ANCHOR_SWEET_BY_FRAME), default=DEFAULT_ANCHOR_FRAME,
                        help="Zero-based Mid_receive frame aligned to the falling shuttle.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--courts", type=int, default=96)
    parser.add_argument("--updates", type=int, default=80)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--reset-optimizer", action="store_true",
                        help="Resume actor and critic weights with a fresh PPO optimizer")
    parser.add_argument("--frozen-student", type=Path,
                        help="Apply a fixed 121-feature hip/ankle correction while training the original actor")
    parser.add_argument("--retain-leg-ppo-residual", action="store_true",
                        help="Keep PPO control on the leg joints corrected by the frozen student")
    parser.add_argument("--reset-xy-jitter-m", type=float, default=.015,
                        help="XY spawn perturbation after aligning the reference sweet spot to the drop point")
    parser.add_argument("--ppo-learning-rate", type=float, default=.0003)
    parser.add_argument("--ppo-schedule", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--eval-checkpoint", type=Path, help="Measure a checkpoint without updating its weights.")
    parser.add_argument("--obs-layout", choices=("body", "legacy"), default="body",
                        help="Use legacy for the 116-feature v1/v2 checkpoints.")
    parser.add_argument("--shot-quality", action="store_true",
                        help="Enable v2 launch diagnostics, trajectory reward and recovery penalty.")
    parser.add_argument("--net-height-penalty-weight", type=float, default=0.,
                        help="Initial penalty slope per meter below the net on first contact; 0 disables it.")
    parser.add_argument("--launch-up-reward-weight", type=float, nargs="?", const=LAUNCH_UP_REWARD_WEIGHT, default=0.,
                        help="Enable the combined launch reward, with optional maximum (default when enabled: 1).")
    parser.add_argument("--launch-up-target-ms", type=float, default=LAUNCH_UP_TARGET_MS,
                        help="Upward speed at which the combined launch reward saturates.")
    parser.add_argument("--launch-up-forward-target-ms", type=float, default=LAUNCH_UP_FORWARD_TARGET_MS,
                        help="Forward speed at which the combined launch reward saturates.")
    parser.add_argument("--post-hit-brake-weight", type=float, nargs="?", const=POST_HIT_BRAKE_WEIGHT, default=0.,
                        help="Penalize excessive backward base velocity after legal contact (4.5 when passed without a value).")
    parser.add_argument("--com-feet-weight", type=float, nargs="?", const=COM_FEET_CENTER_WEIGHT, default=0.,
                        help="Reward keeping the horizontal center of mass near the midpoint between both soles")
    parser.add_argument("--com-feet-sigma-m", type=float, default=.15,
                        help="Horizontal COM-to-feet distance in meters at which the reward falls to exp(-1)")
    parser.add_argument("--windowed-com-feet-penalty", action="store_true",
                        help="Use the quadratic COM-to-feet penalty around contact")
    parser.add_argument("--reference-pose-weight", type=float, default=REFERENCE_POSE_WEIGHT,
                        help="Reference joint-angle reward weight (default: 1.2).")
    parser.add_argument("--root-velocity-track-weight", "--root-forward-track-weight", type=float,
                        nargs="?", const=ROOT_VELOCITY_TRACK_WEIGHT, default=0.,
                        help="Track reference 3D root linear velocity around the anchor frame (9.0 when enabled without a value).")
    parser.add_argument("--joint-velocity-track-weight", type=float, nargs="?", const=JOINT_VELOCITY_TRACK_WEIGHT, default=0.,
                        help="Track all reference joint velocities around the anchor frame (3.0 when enabled without a value).")
    parser.add_argument("--no-event-bonuses", action="store_true",
                        help="Log contact, net crossing and in-court landing without awarding their fixed bonuses.")
    parser.add_argument("--task-rewards", action="store_true",
                        help="Use legal-contact, combined launch, and standing rewards for serve training.")
    parser.add_argument("--recovery-seconds", type=float, default=0.,
                        help="Minimum time between first legal contact and episode reset.")
    residual_options = parser.add_mutually_exclusive_group()
    residual_options.add_argument("--post-hit-leg-residual-rad", type=float,
                                   help="Leg PD residual limit after legal contact, reached over 0.10 s.")
    residual_options.add_argument("--residual-rad", type=float,
                                   help="Full-body PD residual limit throughout the episode.")
    residual_options.add_argument("--residual-clip-rad", type=float,
                                  help="Clip full-body PD offsets in radians without changing their scale.")
    parser.add_argument("--fall-penalty", type=float, default=.8,
                        help="One-time penalty for a fall, charged at episode end.")
    reference_options = parser.add_mutually_exclusive_group()
    reference_options.add_argument("--learn-reference-offset", action="store_true",
                                   help="Learn bounded per-frame reference offsets in the PPO actor.")
    reference_options.add_argument("--learn-reference-motion", action="store_true",
                                   help="Learn the reference joint angles independently of the clipped residual.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if (args.learn_reference_offset or args.learn_reference_motion) and (args.obs_layout != "body" or args.frozen_student):
        parser.error("Learning the reference requires body observations and no frozen student")
    if args.task_rewards and (not args.shot_quality or args.recovery_seconds <= 0):
        parser.error("--task-rewards requires --shot-quality and a positive recovery window")
    if args.post_hit_leg_residual_rad is not None and (
        not isfinite(args.post_hit_leg_residual_rad) or args.post_hit_leg_residual_rad < .12
        or args.recovery_seconds <= 0
    ):
        parser.error("--post-hit-leg-residual-rad requires a finite limit >= 0.12 and a positive recovery window")
    if args.residual_rad is not None and (not isfinite(args.residual_rad) or args.residual_rad <= 0):
        parser.error("--residual-rad must be finite and positive")
    if args.residual_clip_rad is not None and (not isfinite(args.residual_clip_rad) or args.residual_clip_rad <= 0):
        parser.error("--residual-clip-rad must be finite and positive")
    if args.eval_checkpoint and (args.updates or args.resume):
        parser.error("--eval-checkpoint requires --updates 0 and cannot be used with --resume")
    if args.frozen_student and (args.obs_layout != "body" or args.anchor_frame != 20 or args.recovery_seconds <= 0):
        parser.error("--frozen-student requires body observations, frame 20, and a recovery window")
    if args.retain_leg_ppo_residual and not args.frozen_student:
        parser.error("--retain-leg-ppo-residual requires --frozen-student")
    if not isfinite(args.reset_xy_jitter_m) or args.reset_xy_jitter_m < 0:
        parser.error("--reset-xy-jitter-m must be finite and nonnegative")
    if not isfinite(args.ppo_learning_rate) or args.ppo_learning_rate <= 0:
        parser.error("--ppo-learning-rate must be finite and positive")
    if not isfinite(args.net_height_penalty_weight) or args.net_height_penalty_weight < 0:
        parser.error("--net-height-penalty-weight must be finite and nonnegative")
    if args.net_height_penalty_weight and not args.shot_quality:
        parser.error("--net-height-penalty-weight requires --shot-quality")
    if not isfinite(args.launch_up_reward_weight) or args.launch_up_reward_weight < 0:
        parser.error("--launch-up-reward-weight must be finite and nonnegative")
    if args.launch_up_reward_weight and not args.shot_quality:
        parser.error("--launch-up-reward-weight requires --shot-quality")
    if any(not isfinite(speed) or speed <= 0 for speed in (args.launch_up_target_ms, args.launch_up_forward_target_ms)):
        parser.error("Combined launch reward speed targets must be finite and positive")
    if not isfinite(args.post_hit_brake_weight) or args.post_hit_brake_weight < 0:
        parser.error("--post-hit-brake-weight must be finite and nonnegative")
    if not isfinite(args.com_feet_weight) or args.com_feet_weight < 0:
        parser.error("--com-feet-weight must be finite and nonnegative")
    if not isfinite(args.com_feet_sigma_m) or args.com_feet_sigma_m <= 0:
        parser.error("--com-feet-sigma-m must be finite and positive")
    if not isfinite(args.reference_pose_weight) or args.reference_pose_weight < 0:
        parser.error("--reference-pose-weight must be finite and nonnegative")
    if not isfinite(args.root_velocity_track_weight) or args.root_velocity_track_weight < 0:
        parser.error("--root-velocity-track-weight must be finite and nonnegative")
    if not isfinite(args.joint_velocity_track_weight) or args.joint_velocity_track_weight < 0:
        parser.error("--joint-velocity-track-weight must be finite and nonnegative")
    if not isfinite(args.recovery_seconds) or args.recovery_seconds < 0:
        parser.error("--recovery-seconds must be finite and nonnegative")
    if not isfinite(args.fall_penalty) or args.fall_penalty < 0:
        parser.error("--fall-penalty must be finite and nonnegative")
    return args


if __name__ == "__main__":
    args = arguments()
    app = AppLauncher(args).app

import numpy as np
import torch
from tensordict import TensorDict
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_mul
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic

from badmintonlab_game.assets.court import crossed_net, is_net_fault, is_out_of_bounds
from badmintonlab_game.assets.court import net_height_at_y
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env import DualAgentBadmintonEnv
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import DualAgentBadmintonEnvCfg


# NPZ column order from the motion repository's T1_DOF_NAMES.
JOINT_NAMES = (
    "AAHead_yaw", "Head_pitch", "Left_Shoulder_Pitch", "Left_Shoulder_Roll",
    "Left_Elbow_Pitch", "Left_Elbow_Yaw", "Right_Shoulder_Pitch", "Right_Shoulder_Roll",
    "Right_Elbow_Pitch", "Right_Elbow_Yaw", "Waist", "Left_Hip_Pitch", "Left_Hip_Roll",
    "Left_Hip_Yaw", "Left_Knee_Pitch", "Left_Ankle_Pitch", "Left_Ankle_Roll",
    "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw", "Right_Knee_Pitch",
    "Right_Ankle_Pitch", "Right_Ankle_Roll",
)
MAX_STEPS = 150
NET_HEIGHT_PENALTY_SCALE_M = 3.0


def has_fallen(gravity_b, root_height):
    return (gravity_b[:, 2] > -.6) | (root_height < .39)


def interpolate_reference(angles, phase):
    lower = phase.long()
    upper = (lower + 1).clamp_max(len(angles) - 1)
    return torch.lerp(angles[lower], angles[upper], (phase - lower)[:, None])


def predict_shot(position, velocity, court, drag_per_mass, gravity, estimate_net_deficit=False):
    """Integrate a free shot toward the net in the opening player's court frame."""
    dt = .02
    remaining_x = (court.net_x - position[:, 0]).clamp_min(1e-5)
    start_x = position[:, 0].clone()
    net_margin = torch.zeros_like(start_x)
    crossed = torch.zeros_like(start_x, dtype=torch.bool)
    alive = torch.ones_like(crossed)
    flight = position
    virtual_margin = torch.full_like(net_margin, -torch.inf)
    for _ in range(100):
        drag = drag_per_mass * velocity.norm(dim=1, keepdim=True)
        velocity = velocity * (1. - drag * dt).clamp_min(0.)
        velocity[:, 2] -= gravity * dt
        delta = velocity * dt
        next_position = flight + delta
        reached_plane = (flight[:, 0] < court.net_x) & (next_position[:, 0] >= court.net_x)
        reached_net = alive & ~crossed & reached_plane
        fraction = ((court.net_x - flight[:, 0]) / delta[:, 0].clamp_min(1e-5)).clamp(0., 1.)
        at_net = flight + fraction[:, None] * delta
        height = net_height_at_y(at_net[:, 1], court)
        inside_posts = at_net[:, 1].abs() <= court.doubles_half_width
        net_margin = torch.where(reached_net, at_net[:, 2] - height, net_margin)
        if estimate_net_deficit:
            # Continue the ballistic estimate below the ground for short shots.
            virtual_margin = torch.where(reached_plane & inside_posts, at_net[:, 2] - height, virtual_margin)
        crossed |= reached_net & inside_posts
        moving = alive & ~reached_net & (next_position[:, 2] > .03) & (velocity[:, 0] > 0.)
        # Interpolate touchdown so an integration step cannot earn progress after landing.
        landing = alive & (next_position[:, 2] <= .03)
        ground_fraction = ((position[:, 2] - .03) / (-delta[:, 2]).clamp_min(1e-5)).clamp(0., 1.)
        end = torch.where(reached_net[:, None], at_net, next_position)
        end = torch.where((landing & ~reached_net)[:, None], position + ground_fraction[:, None] * delta, end)
        position = torch.where(alive[:, None], end, position)
        alive = moving
        flight = next_position if estimate_net_deficit else position
    progress = ((position[:, 0] - start_x) / remaining_x).clamp(0., 1.)
    sideways_error = (position[:, 1].abs() - court.doubles_half_width).clamp_min(0.)
    progress *= torch.exp(-sideways_error)
    return progress, crossed, net_margin, (-virtual_margin).clamp_min(0.)


class OpeningDropEnv(DualAgentBadmintonEnv):
    """Keep official contact and rules, and record first-shot outcomes before auto-reset."""

    def __init__(self, cfg, reference, shot_quality=False, anchor_frame=DEFAULT_ANCHOR_FRAME, recovery_seconds=0.):
        super().__init__(cfg=cfg)
        self.robots = (self.scene["robot_0"], self.scene["robot_1"])
        self.opening_side = self.next_hitter.clone()
        self.ids = torch.arange(self.num_envs, device=self.device)
        self.legal_hit = self.rally_resolved.clone()
        self.over_net = self.rally_resolved.clone()
        self.in_court = self.rally_resolved.clone()
        self.timed_out = self.rally_resolved.clone()
        self.age = torch.zeros_like(self.ids)
        self.recovery_steps = ceil(recovery_seconds / self.step_dt)
        self.recovery_seconds = self.recovery_steps * self.step_dt
        self.hit_age = torch.zeros_like(self.age)
        self.learned_reference_q = None
        self.first_fall_age = torch.full_like(self.age, -1)
        self.recovery_fell = torch.zeros_like(self.legal_hit)
        self._during_step = False
        self.closest = torch.full_like(self.ids, 5.0, dtype=torch.float)
        self.fell = self.rally_resolved.clone()
        self.before_reset = {}
        self.shot_quality = shot_quality
        if shot_quality:
            self.launch = torch.zeros((self.num_envs, 6), device=self.device)
        self.sweet_ids = [robot.body_names.index("racket_sweet_spot") for robot in self.robots]
        self.racket_ids = [robot.body_names.index("racket_link") for robot in self.robots]
        self.action_terms = [self.action_manager.get_term(f"player_{side}") for side in range(2)]
        joint_names = list(self.action_terms[0]._joint_names)
        assert joint_names == self.robots[0].joint_names == self.robots[1].joint_names
        assert joint_names == list(self.action_terms[1]._joint_names)
        self.residual_scale = self.tensor([
            .30 if name.startswith("Right_") and ("Shoulder" in name or "Elbow" in name)
            else .12 for name in joint_names
        ])
        order = [JOINT_NAMES.index(name) for name in joint_names]
        with np.load(reference, allow_pickle=False) as motion:
            self.fps = float(motion["fps"])
            self.reference_q = self.tensor(motion["dof_pos"][:, order])
            reference_pos = self.tensor(motion["base_pos"])
            self.reference_start_pos = reference_pos[0].expand(2, -1)
            start_quat = self.tensor(motion["root_rot"][0, [3, 0, 1, 2]]).expand(2, -1)
        if self.fps != 50 or not torch.isfinite(self.reference_q).all():
            raise ValueError("Expected finite 50 Hz Mid_receive joint positions")
        self.reference_dq = torch.gradient(self.reference_q, spacing=(1. / self.fps,), dim=(0,))[0]
        _, _, yaw = euler_xyz_from_quat(start_quat)
        zero = torch.zeros_like(yaw)
        self.court_rotation = quat_from_euler_xyz(zero, zero, self.tensor([0., torch.pi]) - yaw)
        # Express the trajectory in the opening player's court frame, retaining all three axes.
        reference_velocity = torch.gradient(reference_pos, spacing=(1. / self.fps,), dim=(0,))[0]
        self.reference_root_velocity = quat_apply(self.court_rotation[0].expand(len(reference_pos), -1),
                                                  reference_velocity)
        self.start_quat = quat_mul(self.court_rotation, start_quat)
        self.set_anchor(anchor_frame)
        self.jitter = 0.015

    def set_anchor(self, frame):
        """Set the reference frame and compute the next reset's horizontal alignment."""
        self.anchor_frame = frame
        self.anchor_sweet_xyz = ANCHOR_SWEET_BY_FRAME[frame]
        offset = self.tensor([*self.anchor_sweet_xyz[:2], 0.])
        self.start_pos = quat_apply(self.court_rotation, self.reference_start_pos - offset)

    def tensor(self, values):
        return torch.as_tensor(values, device=self.device, dtype=torch.float)

    def opening(self, values):
        return torch.stack(values, dim=1)[self.ids, self.opening_side]

    def record_fall(self, fallen, env_ids=slice(None)):
        if self.recovery_steps:
            first_fall = fallen & ~self.fell[env_ids]
            self.first_fall_age[env_ids] = torch.where(
                first_fall, self.age[env_ids], self.first_fall_age[env_ids]
            )
        self.fell[env_ids] |= fallen

    def opening_alignment_position(self, env_ids):
        return self._shuttle.data.root_pos_w[env_ids].clone()

    def step(self, action):
        if not self.recovery_steps:
            return super().step(action)
        self._during_step = True
        try:
            obs, info = super().step(action)
        finally:
            self._during_step = False
        # Both the referee and the contact detector must retain their terminal latch while recovery runs.
        info["rally_resolved"] = info["rally_resolved"] & ~self.rally_resolved
        return obs, info

    def _reset_idx(self, env_ids):
        if not hasattr(self, "age"):
            return super()._reset_idx(env_ids)
        if self._during_step:
            ready = self.shot_reset_ready(env_ids)
            env_ids = env_ids[ready]
            if not env_ids.numel():
                return
            gravity_b = self.opening([robot.data.projected_gravity_b for robot in self.robots])[env_ids]
            root_z = self.opening([robot.data.root_pos_w[:, 2] for robot in self.robots])[env_ids]
            self.record_fall(has_fallen(gravity_b, root_z - self.scene.env_origins[env_ids, 2]), env_ids)
        self.snapshot_shot(env_ids)
        super()._reset_idx(env_ids)
        opening = self.next_hitter[env_ids]
        self.opening_side[env_ids] = opening
        for side, robot in enumerate(self.robots):
            ids = env_ids[opening == side]
            if not len(ids):
                continue
            pos = self.opening_alignment_position(ids)
            pos[:, 2] = self.scene.env_origins[ids, 2]
            pos += self.start_pos[side]
            pos[:, :2] += self.jitter * (2 * torch.rand((len(ids), 2), device=self.device) - 1)
            robot.write_root_pose_to_sim(torch.cat((pos, self.start_quat[side].expand(len(ids), -1)), 1), env_ids=ids)
            robot.write_root_velocity_to_sim(torch.zeros((len(ids), 6), device=self.device), env_ids=ids)
            angles = self.reference_q if self.learned_reference_q is None else self.learned_reference_q
            joints = angles[0].expand(len(ids), -1)
            robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=ids)
        self.clear_shot_state(env_ids)

    def shot_reset_ready(self, env_ids):
        return ~self.legal_hit[env_ids] | (self.age[env_ids] - self.hit_age[env_ids] >= self.recovery_steps)

    def snapshot_shot(self, env_ids):
        if hasattr(self, "finished_joint_motion"):
            self.finished_joint_motion[env_ids] = self.joint_motion()[env_ids]
        for name, values in (
            ("legal_hit", self.legal_hit), ("over_net", self.over_net), ("in_court", self.in_court),
            ("closest_m", self.closest), ("fell", self.fell), ("timeout", self.timed_out),
        ):
            self.before_reset[name][env_ids] = values[env_ids]
        if self.recovery_steps:
            in_window = self.legal_hit[env_ids] & (self.age[env_ids] - self.hit_age[env_ids] <= self.recovery_steps)
            self.recovery_fell[env_ids] |= in_window & self.fell[env_ids]
            self.before_reset["in_court_no_recovery_fall"][env_ids] = self.in_court[env_ids] & ~self.recovery_fell[env_ids]
            end_age = torch.where(self.fell[env_ids], self.first_fall_age[env_ids], self.age[env_ids])
            upright_steps = (end_age - self.hit_age[env_ids]).clamp(0, self.recovery_steps)
            self.before_reset["upright_after_hit_s"][env_ids] = upright_steps * self.step_dt
        if self.shot_quality:
            self.before_reset["launch"][env_ids] = self.launch[env_ids]

    def clear_shot_state(self, env_ids):
        if self.shot_quality:
            self.launch[env_ids] = 0.
        self.age[env_ids] = 0
        self.hit_age[env_ids] = 0
        self.first_fall_age[env_ids] = -1
        self.recovery_fell[env_ids] = False
        self.closest[env_ids] = 5.
        for flag in (self.legal_hit, self.over_net, self.in_court, self.fell, self.timed_out):
            flag[env_ids] = False

    def joint_motion(self):
        return self.opening([torch.stack((robot.data.joint_pos, robot.data.joint_vel), dim=1)
                             for robot in self.robots])

    def _update_rally_result(self):
        current = self._shuttle.data.root_pos_w - self.scene.env_origins
        previous = self.curr_shuttle_pos_w - self.scene.env_origins
        active = ~self.rally_resolved
        hit = self.last_hitter == self.opening_side
        new_hit = hit & ~self.legal_hit
        if self.recovery_steps:
            self.hit_age.copy_(torch.where(new_hit, self.age, self.hit_age))
        if self.shot_quality:
            launch = torch.cat((current, self._shuttle.data.root_lin_vel_w), dim=1)
            self.launch.copy_(torch.where(new_hit[:, None], launch, self.launch))
        self.legal_hit |= hit
        court = self.cfg.court
        net_fault = is_net_fault(previous, current, court)
        forward = (current[:, 0] >= court.net_x) == (self.opening_side == 0)
        crossing = active & hit & forward & crossed_net(previous, current, court) & ~net_fault
        new_over = crossing & ~self.over_net
        self.over_net |= crossing
        landing = active & hit & self.over_net & forward & self.shuttle_landed & ~is_out_of_bounds(current, court)
        self.record_shot_events(new_hit, new_over, landing & ~self.in_court, current)
        self.in_court |= landing
        super()._update_rally_result()
        # Truncate abnormal hangs, including a ball resting above the landing threshold.
        self.timed_out |= ~self.rally_resolved & (self.age >= MAX_STEPS)
        self.rally_resolved |= self.timed_out

    def record_shot_events(self, new_hit, new_over, new_landing, position):
        """Optional events captured before the next physics substep or a reset."""

    def reset(self, *args, **kwargs):
        self.clear_step_metrics()
        return super().reset(*args, **kwargs)

    def clear_step_metrics(self):
        self.before_reset = {
            "legal_hit": torch.zeros_like(self.legal_hit),
            "over_net": torch.zeros_like(self.over_net),
            "in_court": torch.zeros_like(self.in_court),
            "closest_m": torch.zeros_like(self.closest),
            "fell": torch.zeros_like(self.fell),
            "timeout": torch.zeros_like(self.timed_out),
        }
        if self.recovery_steps:
            self.before_reset["in_court_no_recovery_fall"] = torch.zeros_like(self.fell)
            self.before_reset["upright_after_hit_s"] = torch.zeros_like(self.closest)
        if self.shot_quality:
            self.before_reset["launch"] = torch.zeros_like(self.launch)


class ServePolicyEnv:
    """RSL-RL interface for one trainable policy per court."""

    def __init__(self, sim, obs_layout="body", event_bonuses=True, net_height_penalty_weight=0.,
                 launch_up_reward_weight=0., launch_up_target_ms=LAUNCH_UP_TARGET_MS,
                 launch_up_forward_target_ms=LAUNCH_UP_FORWARD_TARGET_MS, post_hit_brake_weight=0.,
                 root_velocity_track_weight=0., joint_velocity_track_weight=0.,
                 reference_pose_weight=REFERENCE_POSE_WEIGHT, fall_penalty=.8,
                 com_feet_weight=0., com_feet_sigma_m=.15, windowed_com_feet_penalty=False,
                 task_rewards=False, post_hit_leg_residual_rad=None, residual_rad=None, residual_clip_rad=None,
                 racket_approach_weight=None, shot_shaping_scale=1.,
                 over_net_reward=3., in_court_reward=4., recovery_balance_scale=1., launch_velocity_scale=1.,
                 post_hit_upright_per_second=None, balance_all_steps=False, upright_all_steps=False,
                 joint_angle_change_weight=0., joint_velocity_change_weight=0.):
        self.sim = sim
        self.obs_layout = obs_layout
        self.event_bonuses = event_bonuses
        self.task_rewards = task_rewards
        self.racket_approach_weight = (
            (.5 if task_rewards else 3.) if racket_approach_weight is None else racket_approach_weight
        )
        self.shot_shaping_scale = shot_shaping_scale
        self.over_net_reward = over_net_reward
        self.in_court_reward = in_court_reward
        self.recovery_balance_scale = recovery_balance_scale
        self.balance_all_steps = balance_all_steps
        self.upright_all_steps = upright_all_steps
        self.joint_angle_change_weight = joint_angle_change_weight
        self.joint_velocity_change_weight = joint_velocity_change_weight
        self.motion_smoothness = bool(joint_angle_change_weight or joint_velocity_change_weight)
        if self.motion_smoothness:
            sim.finished_joint_motion = torch.zeros((sim.num_envs, 2, sim.reference_q.shape[1]), device=sim.device)
        self.launch_velocity_scale = launch_velocity_scale
        self.post_hit_upright_per_second = (
            2. * task_rewards if post_hit_upright_per_second is None else post_hit_upright_per_second
        )
        self.upright_reward_name = "duration_s" if upright_all_steps else "post_hit_upright"
        if not isfinite(self.post_hit_upright_per_second) or self.post_hit_upright_per_second < 0.:
            raise ValueError("Standing reward per second must be finite and nonnegative")
        self.post_hit_leg_residual_rad = post_hit_leg_residual_rad
        self.residual_rad = residual_rad
        if residual_rad is not None:
            sim.residual_scale = torch.full_like(sim.residual_scale, residual_rad)
        self.residual_clip_rad = residual_clip_rad
        self.residual_clip = 1. if residual_clip_rad is None else residual_clip_rad / sim.residual_scale
        self.recovery_residual_delta = None
        if post_hit_leg_residual_rad is not None:
            leg_joints = [any(part in name.lower() for part in ("hip", "knee", "ankle"))
                          for name in sim.robots[0].joint_names]
            self.recovery_residual_delta = sim.tensor(leg_joints) * (post_hit_leg_residual_rad - sim.residual_scale)
        self.net_height_penalty_weight = net_height_penalty_weight
        self.launch_up_reward_weight = launch_up_reward_weight
        self.launch_up_target_ms = launch_up_target_ms
        self.launch_up_forward_target_ms = launch_up_forward_target_ms
        self.post_hit_brake_weight = post_hit_brake_weight
        self.root_velocity_track_weight = root_velocity_track_weight
        self.joint_velocity_track_weight = joint_velocity_track_weight
        self.reference_pose_weight = reference_pose_weight
        self.fall_penalty = fall_penalty
        self.com_feet_weight = com_feet_weight
        self.com_feet_sigma_m = com_feet_sigma_m
        self.windowed_com_feet_penalty = windowed_com_feet_penalty
        if self.com_feet_weight:
            self.body_mass_fractions = []
            self.feet_ids = []
            for robot in sim.robots:
                masses = robot.root_physx_view.get_masses().to(sim.device)
                self.body_mass_fractions.append(masses / masses.sum(dim=1, keepdim=True))
                self.feet_ids.append([robot.body_names.index(name)
                                      for name in ("left_foot_link", "right_foot_link")])
            self.sole_offset = sim.tensor([.0101079, 0., -.0432508]).expand(sim.num_envs, 2, 3)
        self.device = sim.device
        self.num_envs = sim.num_envs
        self.num_actions = sim.reference_q.shape[1]
        self.max_episode_length = MAX_STEPS + sim.recovery_steps
        self.episode_length_buf = sim.age
        self.last_action = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        self.episode_reward_terms = None
        self.cfg = {}
        if sim.shot_quality:
            self.shot_stat_names = ("launch_speed_ms", "launch_forward_ms", "launch_elevation_deg",
                                    "predicted_progress", "predicted_net_crossing", "predicted_net_margin_m",
                                    "contact_height_m")
            if self.net_height_penalty_weight:
                self.shot_stat_names += ("net_height_penalty_equivalent_m",)
            if self.launch_up_reward_weight:
                self.shot_stat_names += ("launch_up_ms",)
            self.shot_stats = torch.zeros((self.num_envs, len(self.shot_stat_names)), device=self.device)
        self.reset()

    @torch.inference_mode()
    def reset(self, seed=None):
        self.sim.reset(seed=seed)
        self.last_action.zero_()
        if self.episode_reward_terms is not None:
            self.episode_reward_terms.zero_()
        self.remaining = torch.zeros_like(self.sim.closest)
        self.post_hit_steps = torch.zeros_like(self.sim.age)
        if self.sim.shot_quality:
            self.shot_stats.zero_()
        # Shift yaw by 180 degrees for symmetry but keep both players' joint coordinates.
        self.sign = (1 - 2 * self.sim.opening_side).float().unsqueeze(1)
        return self.get_observations()

    def intercept_features(self, ball, velocity):
        sim = self.sim
        height = ball[:, 2] - sim.scene.env_origins[:, 2]
        # Analytic first downward crossing for a vertical drop under quadratic drag.
        drag_per_mass = sim._drag_k / sim._mass
        gravity = -sim.cfg.gravity_z
        ratio = (-velocity[:, 2]).clamp_min(0) / (gravity / drag_per_mass) ** .5
        anchor_height = sim.anchor_sweet_xyz[2]
        rise = torch.exp(drag_per_mass * (height - anchor_height).clamp(0., 3.))
        eta = torch.log((rise + (rise.square() - 1 + ratio.square()).clamp_min(0).sqrt()) / (1 + ratio))
        eta /= (gravity * drag_per_mass) ** .5
        after_anchor = sim.legal_hit | (height <= anchor_height)
        intercept = ball.clone()
        intercept[:, 2] = anchor_height + sim.scene.env_origins[:, 2]
        return eta, after_anchor, intercept

    def features(self):
        sim = self.sim
        ball = sim._shuttle.data.root_pos_w
        velocity = sim._shuttle.data.root_lin_vel_w
        sweet = sim.opening([r.data.body_link_pos_w[:, i] for r, i in zip(sim.robots, sim.sweet_ids)])
        face = sim.opening([r.data.body_link_quat_w[:, i] for r, i in zip(sim.robots, sim.racket_ids)])
        normal = quat_apply(face, sim.tensor([1., 0., 0.]).expand(self.num_envs, -1))
        eta, after_anchor, intercept = self.intercept_features(ball, velocity)
        # Integrate phase after the predicted crossing, including after a successful hit.
        signed_eta = torch.where(after_anchor, self.remaining, eta)
        phase = sim.anchor_frame - signed_eta * sim.fps
        last_frame = len(sim.reference_q) - 1
        if sim.recovery_steps:
            # Hold the ready pose after follow-through, without rewinding the contact timer.
            phase = torch.where(sim.legal_hit & (phase > last_frame), 0., phase)
        phase = phase.clamp(0, last_frame)
        angles = sim.reference_q if sim.learned_reference_q is None else sim.learned_reference_q[:-1]
        target = interpolate_reference(angles, phase)
        if sim.learned_reference_q is not None:
            ready = sim.legal_hit & (phase == 0)
            target = torch.where(ready[:, None], sim.learned_reference_q[-1], target)
        q = sim.opening([r.data.joint_pos for r in sim.robots])
        dq = sim.opening([r.data.joint_vel for r in sim.robots])
        gravity_b = sim.opening([r.data.projected_gravity_b for r in sim.robots])
        base = sim.opening([r.data.root_pos_w for r in sim.robots])
        base_v = sim.opening([r.data.root_lin_vel_b for r in sim.robots])
        base_w = sim.opening([r.data.root_ang_vel_b for r in sim.robots])
        racket_delta = ball - sweet
        normal[:, :2] *= self.sign
        v = velocity.clone()
        v[:, :2] *= self.sign
        court_pose = ()
        if self.obs_layout == "body":
            root_quat = sim.opening([r.data.root_quat_w for r in sim.robots])
            relative_ball = quat_apply_inverse(root_quat, ball - base)
            relative_intercept = quat_apply_inverse(root_quat, intercept - base)
            court_pos = base - sim.scene.env_origins
            court_pos[:, :2] *= self.sign
            forward = quat_apply(root_quat, sim.tensor([1., 0., 0.]).expand(self.num_envs, -1))
            heading = forward[:, :2] / forward[:, :2].norm(dim=1, keepdim=True).clamp_min(1e-6)
            court_pose = (court_pos, heading * self.sign)
        else:
            relative_ball = racket_delta.clone()
            relative_intercept = intercept - sweet
            relative_ball[:, :2] *= self.sign
            relative_intercept[:, :2] *= self.sign
        obs = torch.cat((q - target, dq * .1, target, gravity_b, base_v, base_w * .25, self.last_action,
                         relative_ball, v * .2, relative_intercept, normal,
                         signed_eta[:, None], phase[:, None] / sim.fps, sim.legal_hit[:, None].float(),
                         *court_pose), dim=1)
        return obs, target, eta, (q - target).square().mean(1), racket_delta.norm(dim=1), gravity_b, base, phase, dq

    def get_observations(self):
        obs, *_ = self.features()
        return TensorDict({"policy": obs}, batch_size=[self.num_envs])

    def shot_feedback(self, done, new_hit, already_hit, gravity_b, base, metrics):
        sim = self.sim
        # Use the position and velocity captured on the first official contact substep.
        launch = torch.where(done[:, None], sim.before_reset["launch"], sim.launch)
        launch = launch[new_hit].clone()
        launch_terms = torch.zeros_like(self.shot_stats[:, :3])
        net_penalty = torch.zeros_like(done, dtype=torch.float)
        upward_reward = torch.zeros_like(net_penalty)
        if len(launch):
            direction = self.sign[new_hit]
            launch[:, :2] *= direction
            launch[:, 3:5] *= direction
            position, velocity = launch[:, :3], launch[:, 3:]
            progress, crossed, margin, deficit = predict_shot(
                position, velocity, sim.cfg.court, sim._drag_k / sim._mass, -sim.cfg.gravity_z,
                estimate_net_deficit=self.net_height_penalty_weight > 0)
            speed = velocity.norm(dim=1)
            elevation = torch.rad2deg(torch.atan2(velocity[:, 2], velocity[:, :2].norm(dim=1)))
            forward = (velocity[:, 0] / 8.).clamp(0., 1.)
            clearance = torch.where(crossed, (1. + margin / .5).clamp(0., 2.), 0.)
            launch_terms[new_hit] = torch.stack((.5 * forward, progress, .5 * clearance), dim=1)
            shot_values = (speed, velocity[:, 0], elevation, progress, crossed.float(), margin, position[:, 2])
            if self.net_height_penalty_weight:
                # Preserve sensitivity to every finite deficit without unbounded extrapolation penalties.
                penalty_equivalent = -NET_HEIGHT_PENALTY_SCALE_M * torch.expm1(-deficit / NET_HEIGHT_PENALTY_SCALE_M)
                net_penalty[new_hit] = -self.net_height_penalty_weight * penalty_equivalent
                shot_values += (penalty_equivalent,)
            if self.launch_up_reward_weight:
                up = (velocity[:, 2] / self.launch_up_target_ms).clamp(0., 1.)
                forward_gate = (velocity[:, 0] / self.launch_up_forward_target_ms).clamp(0., 1.)
                upward_reward[new_hit] = self.launch_up_reward_weight * up * forward_gate
                shot_values += (velocity[:, 2],)
            self.shot_stats[new_hit] = torch.stack(shot_values, dim=1)
        base_height = base[:, 2] - sim.scene.env_origins[:, 2]
        metrics.update({name: value.clone() for name, value in zip(self.shot_stat_names, self.shot_stats.unbind(1))})
        forward, progress, clearance = launch_terms.unbind(1)
        low_root, tilt = self.balance_penalties(base_height, gravity_b, already_hit)
        terms = {
            "launch_forward": forward,
            "predicted_progress": progress,
            "predicted_net_clearance": clearance,
            "post_hit_low_root": low_root,
            "post_hit_tilt": tilt,
        }
        if self.net_height_penalty_weight:
            terms["net_height_penalty"] = net_penalty
        if self.launch_up_reward_weight:
            terms["launch" if self.task_rewards else "launch_up"] = upward_reward
        if self.task_rewards:
            del terms["launch_forward"]
        for name in ("launch_forward", "launch", "launch_up", "predicted_progress",
                     "predicted_net_clearance", "net_height_penalty"):
            if name in terms:
                terms[name] = terms[name] * self.shot_shaping_scale
        for name in ("launch_forward", "launch_up"):
            if name in terms:
                terms[name] = terms[name] * self.launch_velocity_scale
        self.shot_stats[done] = 0.
        return terms

    def post_hit_brake_penalty(self, already_hit):
        sim = self.sim
        elapsed = self.post_hit_steps * sim.step_dt
        ramp = ((elapsed - .10) / .10).clamp(0., 1.)
        weight = ramp.square() * (3. - 2. * ramp)
        root_vx = sim.opening([robot.data.root_lin_vel_w[:, 0] for robot in sim.robots])
        back_speed = -root_vx * self.sign[:, 0]
        excess = ((back_speed - .30) / .75).clamp(0., 1.)
        active = already_hit & (elapsed <= 1.)
        return -sim.step_dt * self.post_hit_brake_weight * weight * excess.square() * active

    def com_feet_distance(self):
        sim = self.sim
        distances = []
        for robot, masses, feet_ids in zip(sim.robots, self.body_mass_fractions, self.feet_ids):
            com_xy = (robot.data.body_com_pos_w[:, :, :2] * masses[:, :, None]).sum(dim=1)
            sole_xyz = robot.data.body_link_pos_w[:, feet_ids] + quat_apply(
                robot.data.body_link_quat_w[:, feet_ids], self.sole_offset)
            feet_xy = sole_xyz[:, :, :2].mean(dim=1)
            distances.append((com_xy - feet_xy).norm(dim=1))
        return sim.opening(distances)

    def com_feet_term(self, signed_eta, already_hit):
        sim = self.sim
        distance = self.com_feet_distance()
        scale = sim.step_dt * self.com_feet_weight
        if not self.windowed_com_feet_penalty:
            return scale * torch.exp(-(distance / self.com_feet_sigma_m).square())
        elapsed_after_hit = (sim.age - sim.hit_age) * sim.step_dt
        progress = torch.where(already_hit, (1. - elapsed_after_hit) / .2, 1. - signed_eta / .2)
        progress = torch.where(~already_hit & (signed_eta < 0.), 0., progress).clamp(0., 1.)
        window = progress.square() * (3. - 2. * progress)
        return -scale * window * ((distance - .03).clamp_min(0.) / .10).square()

    def velocity_tracking_rewards(self, phase, dq):
        sim = self.sim
        lower = phase.long()
        upper = (lower + 1).clamp_max(len(sim.reference_q) - 1)
        fraction = phase - lower
        # Fade in and out over two frames inside the ten-frame window around contact.
        gate = ((5. - (phase - sim.anchor_frame).abs()) / 2.).clamp(0., 1.)
        scale = sim.step_dt * gate
        terms = {}
        if self.root_velocity_track_weight:
            reference = sim.reference_root_velocity
            target = torch.lerp(reference[lower], reference[upper], fraction[:, None])
            root_velocity = sim.opening([robot.data.root_lin_vel_w for robot in sim.robots])
            root_velocity[:, :2] *= self.sign
            error = (root_velocity - target) / .25
            score = torch.exp(-.5 * error.square().sum(dim=1))
            terms["root_velocity_track"] = scale * self.root_velocity_track_weight * score
        if self.joint_velocity_track_weight:
            reference = sim.reference_dq if sim.learned_reference_q is None else torch.gradient(
                sim.learned_reference_q[:-1], spacing=(1. / sim.fps,), dim=(0,)
            )[0]
            target = torch.lerp(reference[lower], reference[upper], fraction[:, None])
            error = (dq - target) / 2.
            score = torch.exp(-.5 * error.square()).mean(dim=1)
            terms["joint_velocity_track"] = scale * self.joint_velocity_track_weight * score
        return terms

    def reference_for_step(self, observation, target, pose_error, dq):
        return target, pose_error, dq

    def residual_for_step(self, observation, actions):
        return actions[:, :self.num_actions].clamp(-self.residual_clip, self.residual_clip)

    def prepare_extra_rewards(self, observation, distance, already_hit):
        pass

    def extra_reward_terms(self, done, new_over, metrics, new_hit=None):
        return {}

    def joint_motion_penalties(self, previous, current):
        angle_delta, velocity_delta = (current - previous).unbind(1)
        dt = self.sim.step_dt
        return {"joint_angle_change": -dt * self.joint_angle_change_weight * (angle_delta / .08).square().mean(1),
                "joint_velocity_change": -dt * self.joint_velocity_change_weight * velocity_delta.square().mean(1)}

    def balance_penalties(self, base_height, gravity_b, already_hit):
        scale = -self.sim.step_dt * self.recovery_balance_scale
        if not self.balance_all_steps:
            scale = scale * already_hit
        low_root = scale * 2. * (.55 - base_height).clamp_min(0.)
        tilt = scale * (2. if self.task_rewards else 1.) * (1. + gravity_b[:, 2])
        return low_root, tilt

    def post_hit_upright_reward(self, already_hit):
        sim = self.sim
        upright = ~sim.fell
        if not self.upright_all_steps:
            upright &= already_hit & (sim.age - sim.hit_age < sim.recovery_steps)
        return self.post_hit_upright_per_second * sim.step_dt * upright

    def step(self, actions):
        sim = self.sim
        if self.motion_smoothness:
            joint_motion_before = sim.joint_motion()
        observation, target, eta, pose_error, distance, gravity_b, base, phase, dq = self.features()
        target, pose_error, dq = self.reference_for_step(observation, target, pose_error, dq)
        pre_hit = ~sim.legal_hit
        already_hit = sim.legal_hit.clone()
        already_over = sim.over_net.clone()
        self.prepare_extra_rewards(observation, distance, already_hit)
        # Read the old rally's velocity before the simulator can auto-reset it.
        if self.post_hit_brake_weight:
            brake_penalty = self.post_hit_brake_penalty(already_hit)
        tracking_rewards = {}
        if self.root_velocity_track_weight or self.joint_velocity_track_weight:
            tracking_rewards = self.velocity_tracking_rewards(phase, dq)
        residual = self.residual_for_step(observation, actions)
        residual_scale = sim.residual_scale
        if self.recovery_residual_delta is not None:
            elapsed = (sim.age - sim.hit_age) * sim.step_dt
            blend = (elapsed / .10).clamp(0., 1.) * already_hit
            residual_scale = residual_scale + blend[:, None] * self.recovery_residual_delta
        # A learned-reference policy sends sampled reference angles after the residual.
        applied_reference = actions[:, self.num_actions:] if actions.shape[1] == 2 * self.num_actions else target
        q_target = applied_reference + residual * residual_scale
        raw_actions = []
        for side, term in enumerate(sim.action_terms):
            raw = (q_target - term._offset) / term._scale
            raw_actions.append(torch.where((sim.opening_side == side)[:, None], raw, 0.))
        sim.closest.copy_(torch.where(pre_hit, torch.minimum(sim.closest, distance), sim.closest))
        sim.record_fall(has_fallen(gravity_b, base[:, 2] - sim.scene.env_origins[:, 2]))
        if self.post_hit_upright_per_second:
            upright_reward = self.post_hit_upright_reward(already_hit)
        if self.com_feet_weight:
            clock_index = -8 if self.obs_layout == "body" else -3
            com_feet = self.com_feet_term(observation[:, clock_index], already_hit)
        if sim.recovery_steps:
            in_window = already_hit & (sim.age - sim.hit_age <= sim.recovery_steps)
            sim.recovery_fell |= in_window & sim.fell
        self.remaining = torch.where(pre_hit & (eta > 0), eta, self.remaining) - sim.step_dt
        sim.age += 1
        sim.clear_step_metrics()
        _, info = sim.step(torch.cat(raw_actions, dim=1))
        done = info["rally_resolved"]
        flags = {name: torch.where(done, end, getattr(sim, name))
                 for name, end in sim.before_reset.items() if name in ("legal_hit", "over_net", "in_court")}
        near = torch.exp(-distance.square() / .12 ** 2) * torch.exp(-eta.square() / .14 ** 2) * pre_hit
        reward_terms = {
            "reference_pose": sim.step_dt * self.reference_pose_weight * torch.exp(-pose_error / .04),
            "racket_approach": sim.step_dt * self.racket_approach_weight * near,
            "root_tilt": -sim.step_dt * .8 * (1. + gravity_b[:, 2]),
            "fall": -self.fall_penalty * (sim.before_reset["fell"] & done),
            "serve_fault": -1. * (done & (info["serve_height_fault"] | info["double_hit_fault"])),
        }
        if self.motion_smoothness:
            # On a settling step use the physical state before any new-ball or episode reset.
            joint_motion_after = torch.where(done[:, None, None], sim.finished_joint_motion, sim.joint_motion())
            reward_terms.update(self.joint_motion_penalties(joint_motion_before, joint_motion_after))
        else:
            reward_terms["action_smoothness"] = -sim.step_dt * .05 * (residual - self.last_action).square().mean(1)
        if self.com_feet_weight:
            reward_terms["com_feet_center"] = com_feet
        if self.post_hit_brake_weight:
            reward_terms["post_hit_brake"] = brake_penalty
            self.post_hit_steps = torch.where(done, 0, self.post_hit_steps + already_hit)
        reward_terms.update(tracking_rewards)
        new_hit = flags["legal_hit"] & ~already_hit
        if self.task_rewards:
            reward_terms["legal_hit"] = 2. * new_hit
        elif self.event_bonuses:
            reward_terms.update(legal_hit=2. * new_hit,
                                over_net=self.over_net_reward * (flags["over_net"] & ~already_over),
                                in_court=self.in_court_reward * (done & flags["in_court"]))
        if self.post_hit_upright_per_second:
            reward_terms[self.upright_reward_name] = upright_reward
        metrics = {"finished": done, **sim.before_reset,
                   "height_fault": info["serve_height_fault"], "double_hit": info["double_hit_fault"]}
        upright_after_hit = metrics.pop("upright_after_hit_s", None)
        if sim.shot_quality:
            metrics.pop("launch")
            reward_terms.update(self.shot_feedback(done, new_hit, already_hit, gravity_b, base, metrics))
        reward_terms.update(self.extra_reward_terms(done, flags["over_net"] & ~already_over, metrics, new_hit))
        all_terms = torch.stack(tuple(reward_terms.values()), dim=1)
        reward = all_terms.sum(dim=1)
        if self.episode_reward_terms is None:
            self.episode_reward_terms = torch.zeros_like(all_terms)
        self.episode_reward_terms += all_terms
        self.last_action.copy_(torch.where(done[:, None], 0., residual))
        self.remaining = torch.where(done, 0., self.remaining)
        self.sign = (1 - 2 * sim.opening_side).float().unsqueeze(1)
        extras = {"serve": metrics}
        if self.com_feet_weight or self.task_rewards or self.post_hit_upright_per_second:
            extras["reward_terms"] = reward_terms
        if done.any():
            averages = self.episode_reward_terms[done].mean(dim=0)
            self.episode_reward_terms[done] = 0.
            logs = {f"Reward/{name}": value for name, value in zip(reward_terms, averages.unbind())}
            logs["Reward/total"] = averages.sum()
            extras["log"] = logs
            names = ("legal_hit", "over_net", "in_court", "closest_m", "fell", "timeout", "height_fault", "double_hit")
            if sim.recovery_steps:
                names += ("in_court_no_recovery_fall",)
            logs.update({f"Serve/{name}": metrics[name][done].float().mean() for name in names})
            legal_finished = done & metrics["legal_hit"]
            if upright_after_hit is not None and legal_finished.any():
                logs["Serve/upright_after_hit_s"] = upright_after_hit[legal_finished]
            if sim.shot_quality:
                for name, value in metrics.items():
                    if name in names or name == "finished":
                        continue
                    valid = done & metrics["legal_hit"]
                    if name == "predicted_net_margin_m":
                        valid &= metrics["predicted_net_crossing"].bool()
                    if valid.any():
                        logs[f"Serve/{name}"] = value[valid].float().mean()
        return self.get_observations(), reward, done, extras


class ReferenceOffsetActorCritic(ActorCritic):
    """Shift the policy distribution by a learned reference correction in radians."""

    def __init__(self, *args, reference_frames, reference_fps, residual_scale, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference_fps = reference_fps
        self.register_buffer("residual_scale", residual_scale.clone(), persistent=False)
        # Keep the settled ready pose separate from frame zero at the start of the swing.
        self.reference_offset = torch.nn.Parameter(torch.zeros(reference_frames + 1, self.residual_scale.numel()))

    def offset_action(self, actor_obs):
        last = len(self.reference_offset) - 2
        phase = (actor_obs[:, -7] * self.reference_fps).clamp(0, last)
        lower = phase.long()
        ready = (actor_obs[:, -6] > .5) & (phase == 0)
        lower = torch.where(ready, last + 1, lower)
        upper = torch.where(ready, lower, (lower + 1).clamp_max(last))
        offsets = .12 * self.reference_offset.tanh()
        offset_rad = torch.lerp(offsets[lower], offsets[upper], (phase - phase.floor())[:, None])
        return offset_rad / self.residual_scale

    def act(self, obs, **kwargs):
        actor_obs = self.get_actor_obs(obs)
        self._update_distribution(self.actor_obs_normalizer(actor_obs))
        self.distribution = torch.distributions.Normal(
            self.distribution.mean + self.offset_action(actor_obs), self.distribution.stddev
        )
        return self.distribution.sample()

    def act_inference(self, obs):
        return super().act_inference(obs) + self.offset_action(self.get_actor_obs(obs))

    def load_state_dict(self, state_dict, strict=True):
        if "reference_offset" not in state_dict:
            state_dict = {**state_dict, "reference_offset": torch.zeros_like(self.reference_offset)}
        return super().load_state_dict(state_dict, strict=strict)


class LearnedReferenceActorCritic(ActorCritic):
    """Sample reference angles and feedback residuals as separate PPO actions."""

    def __init__(self, *args, reference_angles, reference_fps, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference_fps = reference_fps
        self.reference_angles = torch.nn.Parameter(
            torch.cat((reference_angles, reference_angles[:1])).detach().clone()
        )

    def reference_action(self, actor_obs):
        angles = self.reference_angles[:-1]
        phase = (actor_obs[:, -7] * self.reference_fps).clamp(0, len(angles) - 1)
        ready = (actor_obs[:, -6] > .5) & (phase == 0)
        return torch.where(ready[:, None], self.reference_angles[-1], interpolate_reference(angles, phase))

    def act(self, obs, **kwargs):
        actor_obs = self.get_actor_obs(obs)
        self._update_distribution(self.actor_obs_normalizer(actor_obs))
        reference = self.reference_action(actor_obs)
        self.distribution = torch.distributions.Normal(
            torch.cat((self.distribution.mean, reference), dim=1),
            torch.cat((self.distribution.stddev, torch.full_like(reference, .02)), dim=1),
        )
        return self.distribution.sample()

    def act_inference(self, obs):
        return torch.cat((super().act_inference(obs), self.reference_action(self.get_actor_obs(obs))), dim=1)

    def load_state_dict(self, state_dict, strict=True):
        if "reference_angles" not in state_dict:
            state_dict = {**state_dict, "reference_angles": self.reference_angles.detach().clone()}
        return super().load_state_dict(state_dict, strict=strict)


class ServeOnPolicyRunner(OnPolicyRunner):
    def _construct_algorithm(self, obs):
        learn_motion = self.cfg.get("learn_reference_motion")
        if not (learn_motion or self.cfg.get("learn_reference_offset")):
            return super()._construct_algorithm(obs)
        policy_cfg = {**self.policy_cfg}
        algorithm_cfg = {**self.alg_cfg}
        if (policy_cfg.pop("class_name") != "ActorCritic" or algorithm_cfg.pop("class_name") != "PPO"
                or algorithm_cfg.get("rnd_cfg") or algorithm_cfg.get("symmetry_cfg")):
            raise ValueError("Learned references require the standard serve ActorCritic/PPO configuration")
        sim = self.env.sim
        joint_count = self.env.num_actions
        inputs = (obs, self.cfg["obs_groups"], joint_count)
        if learn_motion:
            policy = LearnedReferenceActorCritic(
                *inputs, reference_angles=sim.reference_q, reference_fps=sim.fps, **policy_cfg
            ).to(self.device)
            sim.learned_reference_q = policy.reference_angles.detach().to(self.env.device)
            action_count = 2 * joint_count
        else:
            policy = ReferenceOffsetActorCritic(
                *inputs, reference_frames=len(sim.reference_q), reference_fps=sim.fps,
                residual_scale=sim.residual_scale, **policy_cfg
            ).to(self.device)
            action_count = joint_count
        alg = PPO(policy, device=self.device, multi_gpu_cfg=self.multi_gpu_cfg, **algorithm_cfg)
        alg.init_storage("rl", self.env.num_envs, self.num_steps_per_env, obs, [action_count])
        return alg

    def load(self, path, load_optimizer=True, map_location=None):
        motion = self.cfg.get("learn_reference_motion")
        if load_optimizer and (motion or self.cfg.get("learn_reference_offset")):
            saved = torch.load(path, weights_only=False, map_location="cpu")
            parameter = "reference_angles" if motion else "reference_offset"
            if parameter not in saved["model_state_dict"]:
                raise ValueError("Use --reset-optimizer when initializing a learned reference from an older checkpoint")
        return super().load(path, load_optimizer=load_optimizer, map_location=map_location)

    def log(self, locs, width=80, pad=35):
        # RSL-RL discovers keys from the first logged step, which may have no legal hits.
        episode_infos = locs["ep_infos"]
        if episode_infos:
            sparse_keys = {key for info in episode_infos[1:] for key in info
                           if key.startswith(("Serve/", "Receive/", "Mixed/", "Sequence/"))}
            for key in sparse_keys - episode_infos[0].keys():
                episode_infos[0][key] = torch.empty(0, device=self.device)
        if self.cfg.get("learn_reference_offset"):
            offset = .12 * self.alg.policy.reference_offset.detach().tanh()
            self.writer.add_scalar("Reference/offset_rms_rad", offset.square().mean().sqrt(), locs["it"])
        if self.cfg.get("learn_reference_motion"):
            angles = self.alg.policy.reference_angles.detach()[:-1]
            original = self.env.sim.reference_q
            self.writer.add_scalar("Reference/motion_change_rms_rad",
                                   (angles - original).square().mean().sqrt(), locs["it"])
        super().log(locs, width, pad)


@torch.inference_mode()
def evaluate(env, policy, seed):
    obs = env.reset(seed)
    pending = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    results = {}
    zero = torch.zeros((env.num_envs, env.num_actions), device=env.device)
    reward_sums = {}
    for _ in range(env.max_episode_length):
        obs, _, done, extras = env.step(zero if policy is None else policy(obs))
        for name, value in extras.get("reward_terms", {}).items():
            if name not in reward_sums:
                reward_sums[name] = torch.zeros_like(value)
            reward_sums[name] += value * pending
        first = pending & done
        for name, values in extras["serve"].items():
            if name not in results:
                results[name] = torch.zeros_like(values)
            results[name][first] = values[first]
        pending &= ~done
        if not pending.any():
            break
    completed = ~pending
    count_names = ("finished", "legal_hit", "over_net", "in_court", "fell", "timeout", "height_fault", "double_hit")
    if env.sim.recovery_steps:
        count_names += ("in_court_no_recovery_fall",)
    stats = {name: int(results[name].sum()) for name in count_names}
    if reward_sums and completed.any():
        stats["reward_terms_mean"] = {name: float(values[completed].mean())
                                      for name, values in reward_sums.items()}
        if "com_feet_center" in reward_sums:
            com = reward_sums["com_feet_center"][completed]
            absolute_total = torch.stack([values[completed].abs() for values in reward_sums.values()]).sum(dim=0)
            stats["com_feet_center_reward_mean"] = float(com.mean())
            stats["com_feet_center_reward_share"] = float(com.abs().sum() / absolute_total.sum().clamp_min(1e-6))
    placement_fields = {"serve_round", "placement_in_bounds", "predicted_placement_distance_m", "actual_landing_distance_m"}
    for name, value in results.items():
        if name in count_names or name == "closest_m" or name in placement_fields:
            continue
        valid = results["legal_hit"]
        if name == "predicted_net_margin_m":
            valid = valid & results["predicted_net_crossing"].bool()
        stats[f"{name}_mean"] = float(value[valid].mean()) if valid.any() else None
    stats["courts"] = env.num_envs
    stats["closest_m_mean"] = float(results["closest_m"][completed].mean()) if completed.any() else None
    if "serve_round" in results:
        for label, mode in (("serve", results["serve_round"]), ("receive", ~results["serve_round"])):
            sample = completed & mode
            landed = sample & results["in_court"]
            placed = sample & results["placement_in_bounds"]
            stats[label] = {"finished": int(sample.sum()),
                            **{key: int((sample & results[key]).sum()) for key in count_names if key != "finished"},
                            "predicted_placement_distance_m_mean": (
                                float(results["predicted_placement_distance_m"][placed].mean()) if placed.any() else None),
                            "actual_landing_distance_m_mean": (
                                float(results["actual_landing_distance_m"][landed].mean()) if landed.any() else None)}
    return stats


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = DualAgentBadmintonEnvCfg()
    cfg.scene.num_envs = args.courts
    cfg.seed = args.seed
    if args.device is not None:
        cfg.sim.device = args.device
    sim_type, env_type = OpeningDropEnv, ServePolicyEnv
    env_options = {}
    if args.frozen_student:
        from clone_serve_lean import FrozenStudentEnv, LeanCloneSim

        sim_type, env_type = LeanCloneSim, FrozenStudentEnv
        env_options["student_path"] = args.frozen_student
        env_options["retain_leg_ppo_residual"] = args.retain_leg_ppo_residual
    sim = sim_type(cfg, args.reference, shot_quality=args.shot_quality, anchor_frame=args.anchor_frame,
                   recovery_seconds=args.recovery_seconds)
    sim.jitter = args.reset_xy_jitter_m
    try:
        env = env_type(sim, args.obs_layout, event_bonuses=not args.no_event_bonuses,
                             net_height_penalty_weight=args.net_height_penalty_weight,
                             launch_up_reward_weight=args.launch_up_reward_weight,
                             launch_up_target_ms=args.launch_up_target_ms,
                             launch_up_forward_target_ms=args.launch_up_forward_target_ms,
                             post_hit_brake_weight=args.post_hit_brake_weight,
                             com_feet_weight=args.com_feet_weight, com_feet_sigma_m=args.com_feet_sigma_m,
                             windowed_com_feet_penalty=args.windowed_com_feet_penalty,
                             root_velocity_track_weight=args.root_velocity_track_weight,
                             joint_velocity_track_weight=args.joint_velocity_track_weight,
                             reference_pose_weight=args.reference_pose_weight, fall_penalty=args.fall_penalty,
                             task_rewards=args.task_rewards,
                             post_hit_leg_residual_rad=args.post_hit_leg_residual_rad,
                             residual_rad=args.residual_rad,
                             residual_clip_rad=args.residual_clip_rad,
                             **env_options)
        runner_cfg = RslRlOnPolicyRunnerCfg(
            num_steps_per_env=24, max_iterations=args.updates, save_interval=10,
            seed=args.seed, device=env.device, experiment_name=f"mid_receive_serve{sim.anchor_frame}",
            logger="tensorboard", obs_groups={"policy": ["policy"], "critic": ["policy"]},
            policy=RslRlPpoActorCriticCfg(
                init_noise_std=.35, noise_std_type="log", actor_obs_normalization=True,
                critic_obs_normalization=True, actor_hidden_dims=[128, 128],
                critic_hidden_dims=[128, 128], activation="elu"),
            algorithm=RslRlPpoAlgorithmCfg(
                value_loss_coef=1., use_clipped_value_loss=True, clip_param=.2, entropy_coef=.001,
                num_learning_epochs=4, num_mini_batches=4, learning_rate=args.ppo_learning_rate,
                schedule=args.ppo_schedule, gamma=.99, lam=.95, desired_kl=.01, max_grad_norm=1.),
        ).to_dict()
        if args.learn_reference_offset:
            runner_cfg["learn_reference_offset"] = True
        if args.learn_reference_motion:
            runner_cfg["learn_reference_motion"] = True
        save_json(args.output / "config.json", {
            "seed": args.seed, "evaluation_seed": args.seed + 1000, "courts": args.courts,
            "physics_dt": sim.physics_dt, "step_dt": sim.step_dt, "anchor_frame": sim.anchor_frame,
            "anchor_sweet_xyz": sim.anchor_sweet_xyz, "reference": str(args.reference),
            "reset_xy_jitter_m": sim.jitter, "runner": runner_cfg,
            "shot_quality": args.shot_quality,
            "event_bonuses": env.event_bonuses,
            "task_rewards": env.task_rewards,
            "post_hit_leg_residual_rad": env.post_hit_leg_residual_rad,
            "residual_rad": env.residual_rad,
            "residual_clip_rad": env.residual_clip_rad,
            "net_height_penalty_weight": env.net_height_penalty_weight,
            "launch_up_reward_weight": env.launch_up_reward_weight,
            "launch_up_target_ms": env.launch_up_target_ms,
            "launch_up_forward_target_ms": env.launch_up_forward_target_ms,
            "post_hit_brake_weight": env.post_hit_brake_weight,
            "com_feet_weight": env.com_feet_weight, "com_feet_sigma_m": env.com_feet_sigma_m,
            "windowed_com_feet_penalty": env.windowed_com_feet_penalty,
            "root_velocity_track_weight": env.root_velocity_track_weight,
            "joint_velocity_track_weight": env.joint_velocity_track_weight,
            "reference_pose_weight": env.reference_pose_weight,
            "fall_penalty": env.fall_penalty,
            "recovery_seconds": sim.recovery_seconds,
            "obs_layout": env.obs_layout, "obs_dim": env.get_observations()["policy"].shape[1],
            "resume": str(args.resume) if args.resume else None,
            "frozen_student": str(args.frozen_student) if args.frozen_student else None,
            "student_reference_target": bool(args.frozen_student),
            "retain_leg_ppo_residual": args.retain_leg_ppo_residual,
            "resume_optimizer": bool(args.resume and not (args.frozen_student or args.reset_optimizer)),
            "eval_checkpoint": str(args.eval_checkpoint) if args.eval_checkpoint else None,
        })
        baseline = evaluate(env, None, args.seed + 1000)
        baseline_name = "reference_plus_frozen_student" if args.frozen_student else "reference_only"
        save_json(args.output / "metrics.json", {baseline_name: baseline})
        print(f"{baseline_name} evaluation:", baseline, flush=True)
        env.reset(args.seed)
        if args.eval_checkpoint:
            runner = ServeOnPolicyRunner(env, deepcopy(runner_cfg), device=env.device)
            runner.load(str(args.eval_checkpoint), load_optimizer=False)
            policy = runner.get_inference_policy(device=env.device)
            measured = evaluate(env, policy, args.seed + 1000)
            save_json(args.output / "metrics.json", {baseline_name: baseline, "checkpoint_eval": measured})
            print("Checkpoint-only evaluation:", measured, flush=True)
        elif args.updates:
            runner = ServeOnPolicyRunner(env, deepcopy(runner_cfg), str(args.output / "ppo"), device=env.device)
            if args.resume:
                runner.load(str(args.resume), load_optimizer=not (args.frozen_student or args.reset_optimizer))
                # RSL-RL stores the index of the completed update, then restarts its loop at that index.
                runner.current_learning_iteration += 1
                print("Starting resumed PPO update", runner.current_learning_iteration, flush=True)
            runner.learn(args.updates)
            model = runner.get_inference_policy(device=env.device)
            trained = evaluate(env, model, args.seed + 1000)
            save_json(args.output / "metrics.json", {baseline_name: baseline, "trained": trained})
            print("Trained evaluation:", trained, flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    try:
        main(args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()
