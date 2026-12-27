"""Stage 1 of motion-free badminton receive training in the official play scene."""

import argparse
from itertools import product
import json
from pathlib import Path
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--low-pose", type=Path, required=True)
parser.add_argument("--courts", type=int, help="Parallel courts (default: 2048 for side-step PPO, 32 otherwise)")
parser.add_argument("--paper-footwork", action="store_true", help="Train six sequential position targets with contact-aware footwork rewards")
parser.add_argument("--footwork-progress", action="store_true", help="Reward signed progress instead of absolute proximity")
parser.add_argument("--footwork-progress-weight", type=float, default=8.)
parser.add_argument("--footwork-target-min", type=float, default=.24)
parser.add_argument("--footwork-target-max", type=float, default=.34)
parser.add_argument("--footwork-target-interval", type=float, default=1.8)
parser.add_argument("--learn-steps", action="store_true", help="Train one reposition with rewards for advancing footfalls")
parser.add_argument("--record-footwork-trace", action="store_true", help="Record a perturbed checkpoint rollout for rendering")
parser.add_argument("--benchmark-footwork", action="store_true", help="Measure PPO throughput without the evaluation passes")
parser.add_argument("--updates", type=int, default=60)
parser.add_argument("--sidestep-velocity", action="store_true", help="Train the 123-feature no-ball sidestep policy")
parser.add_argument("--sidestep-smoke", action="store_true")
parser.add_argument("--sidestep-profile", choices=("standard", "single-step", "brake", "contact-step", "staged-step"), default="standard")
parser.add_argument("--staged-lift-reentry", action="store_true", help="Return to unloading when the swing foot becomes loaded again")
parser.add_argument("--staged-lift-height", type=float, default=.032, help="Swing clearance required to enter the landing phase, in meters")
parser.add_argument("--staged-wide-goals", action="store_true", help="Mix standard single steps with 12–20 cm targets")
parser.add_argument("--seed", type=int, default=41)
parser.add_argument("--reuse-baseline", action="store_true")
parser.add_argument("--screen-poses", action="store_true")
parser.add_argument("--pose-json", type=Path)
parser.add_argument("--zero-output", action="store_true")
parser.add_argument("--noise-std", type=float, default=.22)
parser.add_argument("--move-stage", action="store_true", help="Train lateral repositioning toward virtual intercepts")
parser.add_argument("--planar-stage", action="store_true", help="Add small fore-aft goal offsets")
parser.add_argument("--ball-stage", action="store_true", help="Predict an actual incoming shuttle's interception")
parser.add_argument("--resume-checkpoint", type=Path)
parser.add_argument("--resume-optimizer", action="store_true", help="Continue a completed PPO run with its optimizer and exploration state")
parser.add_argument("--evaluation-seed", type=int, default=1041)
parser.add_argument("--lateral-min", type=float, default=.13)
parser.add_argument("--lateral-max", type=float, default=.20)
parser.add_argument("--fore-aft-range", type=float, default=.075,
                    help="Largest absolute forward/backward target offset in planar or ball trials")
parser.add_argument("--settle-weight", type=float, default=2.5)
parser.add_argument("--leg-action-scale", type=float, default=.20)
parser.add_argument("--leg-action-alpha", type=float, default=1.,
                    help="Fraction of each new policy action applied per control step")
parser.add_argument("--velocity-guidance-weight", type=float, default=0.,
                    help="Reward moving toward a virtual or predicted target with speed that decreases near it")
parser.add_argument("--post-intercept-stop-weight", type=float, default=0.,
                    help="Additional reward for maintaining the target after the shuttle passes the interception plane")
parser.add_argument("--long-ball-feed", action="store_true", help="Use a higher and slower post-net feed for early training")
parser.add_argument("--evaluate-checkpoint", action="store_true", help="Evaluate the loaded checkpoint without updates")
parser.add_argument("--skip-baseline", action="store_true", help="Only evaluate policy when using a single validated pose")
parser.add_argument("--mirror-lateral", action="store_true", help="Represent left and right goals in one lateral frame")
parser.add_argument("--search-lateral-steps", type=int, default=0,
                    help="Search mirrored joint-target trajectories as a feasibility test")
parser.add_argument("--initial-lateral-trajectory", type=Path,
                    help="Start a ball interception trajectory search from validated robot-only candidates")
parser.add_argument("--check-trajectory", type=Path, help="Evaluate the leading candidate from a frozen search snapshot")
parser.add_argument("--settle-at-intercept-search", action="store_true",
                    help="Use shorter action timing and emphasize low speed when the shuttle arrives")
parser.add_argument("--trajectory-prior", type=Path, help="Warm-start PPO around an independently validated ball trajectory")
parser.add_argument("--prior-residual-scale", type=float, default=.35)
parser.add_argument("--record-ball-trace", action="store_true", help="Save one physical trajectory from a fixed ball-policy check")
parser.add_argument("--tempo-match-eta", action="store_true",
                    help="Scale the trajectory clock using the initially observed time to intercept")
parser.add_argument("--booster-walk", type=Path, help="Evaluate Booster's published T1 locomotion policy as a control")
parser.add_argument("--walk-position-gain", type=float, default=3.)
parser.add_argument("--walk-velocity-damping", type=float, default=.35)
parser.add_argument("--walk-spawn-height", type=float, default=.685)
parser.add_argument("--walk-torque-match", action="store_true",
                    help="Convert published PD commands into the evaluation actuator's joint targets")
parser.add_argument("--walk-side-phase", action="store_true",
                    help="Start the gait half a cycle later for negative lateral goals")
AppLauncher.add_app_launcher_args(parser)


def main(args):
    import numpy as np
    import torch
    from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_mul, yaw_quat
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict
    from train_serve20 import (DualAgentBadmintonEnv, DualAgentBadmintonEnvCfg, JOINT_NAMES,
                               RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg,
                               RslRlPpoAlgorithmCfg, has_fallen)
    if (args.planar_stage or args.ball_stage) and not args.move_stage:
        raise ValueError("Planar and ball targets require --move-stage")
    if not 0.075 < args.lateral_min <= args.lateral_max or args.fore_aft_range < 0.:
        raise ValueError("The lateral target must start outside the settling tolerance")
    if not 0. < args.leg_action_alpha <= 1. or args.velocity_guidance_weight < 0.:
        raise ValueError("Movement action alpha must be in (0, 1] and velocity guidance must be nonnegative")
    if args.post_intercept_stop_weight < 0. or (args.post_intercept_stop_weight and not args.ball_stage):
        raise ValueError("Post-intercept stopping reward must be nonnegative and needs active shuttles")
    if args.evaluate_checkpoint and not args.resume_checkpoint:
        raise ValueError("Evaluation requires --resume-checkpoint")
    if (args.search_lateral_steps or args.check_trajectory) and (
        not args.move_stage or not args.mirror_lateral or args.planar_stage
    ):
        raise ValueError("Trajectory search requires mirrored movement targets")
    if args.initial_lateral_trajectory and not (args.search_lateral_steps and args.ball_stage):
        raise ValueError("An initial trajectory is only used for ball interception search")
    if args.settle_at_intercept_search and not (args.search_lateral_steps and args.ball_stage):
        raise ValueError("Intercept settling search requires active ball trajectory search")
    if args.trajectory_prior and (not args.ball_stage or not args.mirror_lateral or args.booster_walk):
        raise ValueError("A trajectory prior requires mirrored ball placement with the PPO action adapter")
    if not 0. < args.prior_residual_scale <= 1.:
        raise ValueError("The prior residual scale must be in (0, 1]")
    if args.resume_optimizer and (not args.resume_checkpoint or args.evaluate_checkpoint or args.updates <= 0):
        raise ValueError("Optimizer continuation requires a checkpoint and training updates")
    if args.skip_baseline and not (args.pose_json and (args.evaluate_checkpoint or args.resume_optimizer or args.paper_footwork)):
        raise ValueError("Skipping the baseline requires a known pose")
    if args.record_ball_trace and not (args.ball_stage and (args.check_trajectory or args.evaluate_checkpoint)):
        raise ValueError("Ball trace needs a trajectory or checkpoint evaluation")
    if args.tempo_match_eta and not (args.ball_stage and (
        args.search_lateral_steps or args.check_trajectory or args.trajectory_prior
    )):
        raise ValueError("Tempo matching requires a ball trajectory")
    if args.booster_walk and (not args.move_stage or args.mirror_lateral or args.updates or args.resume_checkpoint):
        raise ValueError("Booster comparison is an evaluation-only movement stage")

    if args.paper_footwork and (
        not args.move_stage or not args.pose_json or args.ball_stage or args.planar_stage
        or args.mirror_lateral or args.booster_walk or args.search_lateral_steps or args.check_trajectory or args.screen_poses
    ):
        raise ValueError("Paper footwork needs the known ready pose and standalone movement")
    if args.benchmark_footwork and (not args.paper_footwork or args.updates < 1 or args.evaluate_checkpoint):
        raise ValueError("Footwork benchmarking requires PPO updates")

    if args.footwork_progress and not args.paper_footwork:
        raise ValueError("Progress shaping requires paper footwork")
    if args.footwork_progress_weight <= 0:
        raise ValueError("Footwork progress weight must be positive")
    if args.record_footwork_trace and not (args.paper_footwork and args.evaluate_checkpoint):
        raise ValueError("Footwork recording requires checkpoint evaluation")

    if args.learn_steps and not (args.paper_footwork and args.footwork_progress):
        raise ValueError("Step training requires paper footwork with signed progress")
    footwork_targets = 1 if args.learn_steps else 6
    footwork_interval = args.footwork_target_interval
    footwork_radius = .10
    if args.paper_footwork and not (
        footwork_radius < args.footwork_target_min <= args.footwork_target_max and footwork_interval > .2
    ):
        raise ValueError("Footwork targets must start outside the goal region and have over 0.2 seconds to settle")

    def trajectory_commands(trajectories, knot_steps, length):
        segments = []
        for index, (start, end) in enumerate(zip(knot_steps[:-1], knot_steps[1:], strict=True)):
            alpha = torch.arange(end - start, device=trajectories.device) / (end - start)
            alpha = (.5 - .5 * torch.cos(alpha * torch.pi))[:, None, None]
            segments.append(torch.lerp(trajectories[:, index], trajectories[:, index + 1], alpha))
        hold_length = length - knot_steps[-1]
        segments.append(trajectories[:, -1].unsqueeze(0).expand(hold_length, -1, -1))
        return torch.cat(segments, dim=0)

    class StandScene(DualAgentBadmintonEnv):
        def step(self, actions):
            self.in_control_step = True
            self.lowest_racket_clearance.fill_(float("inf"))
            if hasattr(self, "move_racket_peak"):
                self.move_racket_peak.zero_()
                self.racket_impulse.zero_()
                self.racket_seconds.zero_()
            if hasattr(self, "nonfoot_ground"):
                self.nonfoot_ground.zero_()
            try:
                return super().step(actions)
            finally:
                self.in_control_step = False

        def _reset_idx(self, env_ids):
            if not getattr(self, "in_control_step", False):
                super()._reset_idx(env_ids)

        def _update_rally_result(self):
            enabled=hasattr(self,"pair_over")
            if enabled:
                live=~self.rally_resolved
            super()._update_rally_result()
            if enabled:
                x=self.curr_shuttle_pos_w[:,0]-self.scene.env_origins[:,0]
                pre=self.prev_shuttle_pos_w[:,0]-self.scene.env_origins[:,0]
                outgoing=live & (self.last_hitter==0)
                self.pair_over |= outgoing & (pre<self.cfg.court.net_x) & (x>=self.cfg.court.net_x) & ~self.rally_resolved
                first_in = outgoing & self.shuttle_landed & (self.rally_winner==0) & (x>self.cfg.court.net_x) & self.pair_over & ~self.pair_in
                xy=self.curr_shuttle_pos_w[:,:2]-self.scene.env_origins[:,:2]
                self.landing_xy.copy_(torch.where(first_in[:,None],xy,self.landing_xy))
                self.pair_in |= first_in
            # Use the official racket collision box and sample on the physics clock.
            data = self.scene["robot_0"].data
            up_in_racket = quat_apply_inverse(data.body_link_quat_w[:, self.racket_link_id], self.racket_up)
            half_height = (up_in_racket.abs() * self.racket_box_half_size).sum(dim=1)
            center_height = data.body_link_pos_w[:, self.racket_center_id, 2] - self.scene.env_origins[:, 2]
            self.lowest_racket_clearance.copy_(torch.minimum(self.lowest_racket_clearance, center_height - half_height))
            if hasattr(self, "move_racket_view"):
                racket_force = self.move_racket_view.get_contact_force_matrix(dt=self.physics_dt)
                peak = racket_force.reshape(self.num_envs, -1, 3)[..., 2].amax(dim=1)
                self.racket_impulse.add_(peak.clamp_min(0.)*self.physics_dt)
                self.racket_seconds.add_((peak>=2.)*self.physics_dt)
                self.move_racket_peak.copy_(torch.maximum(self.move_racket_peak, peak))
            if hasattr(self, "nonfoot_ground"):
                ground_force = self.nonfoot_view.get_contact_force_matrix(dt=self.physics_dt)
                peak = ground_force.reshape(self.num_envs, -1, 3)[..., 2].amax(dim=1)
                self.nonfoot_ground |= peak >= 2.

    class StandEnv:
        def __init__(self, sim):
            self.sim = sim
            self.robot = sim.scene["robot_0"]
            self.term = sim.action_manager.get_term("player_0")
            self.device = sim.device
            self.num_envs = sim.num_envs
            self.num_actions = len(self.robot.joint_names)
            self.max_episode_length = round(3.0 / sim.step_dt)
            if args.paper_footwork:
                self.target_steps = round(footwork_interval / sim.step_dt)
                self.max_episode_length = self.target_steps * footwork_targets
            self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.last_action = self.zeros(self.num_actions)
            self.opp_action = self.zeros(self.num_actions)
            self.all_ids = torch.arange(self.num_envs, device=self.device)
            self.cfg = {}
            self.sweet_id = self.robot.body_names.index("racket_sweet_spot")
            self.racket_id = self.robot.body_names.index("racket_link")
            self.forward = self.last_action.new_tensor([1, 0, 0]).expand(self.num_envs, -1)
            sim.racket_link_id = self.racket_id
            sim.racket_center_id = self.sweet_id
            sim.racket_up = self.last_action.new_tensor([0, 0, 1]).expand(self.num_envs, -1)
            sim.racket_box_half_size = self.last_action.new_tensor([.005, .07, .10])
            sim.lowest_racket_clearance = self.zeros(1).flatten()
            self.neutral = self.robot.data.default_joint_pos[0].clone()
            default_state = self.robot.data.default_root_state[0]
            self.poses = {"default": (self.neutral, default_state[2], default_state[3:7])}
            with np.load(args.low_pose, allow_pickle=False) as data:
                order = [JOINT_NAMES.index(name) for name in self.robot.joint_names]
                q = self.tensor(data["dof_pos"][0, order])
                z = self.tensor(data["base_pos"][0, 2])
                quat = self.tensor(data["root_rot"][0, [3, 0, 1, 2]])
                yaw = yaw_quat(quat[None])[0]
                self.poses["low_v2"] = (q, z, quat_mul(yaw * quat.new_tensor([1, -1, -1, -1]), quat))
            if args.pose_json:
                selected = json.loads(args.pose_json.read_text())
                if selected["joint_names"] != self.robot.joint_names:
                    raise ValueError("Screened pose has a different joint order")
                self.poses = {"screened": tuple(self.tensor(selected[key]) for key in ("q", "height", "quat"))}
            home_x = -3.3 if args.learn_steps else -2.0
            self.home_xy = sim.scene.env_origins[:, :2] + self.tensor([home_x, 0.0])
            self.target_xy = self.home_xy.clone()
            self.target_hold = torch.zeros_like(self.episode_length_buf)
            if args.paper_footwork:
                self.waypoints = self.zeros(2 * footwork_targets).view(self.num_envs, footwork_targets, 2)
                self.waypoints_reached = torch.zeros_like(self.target_hold)
                self.waypoints_settled = torch.zeros_like(self.target_hold)
                self.foot_air_time = self.zeros(2)
                self.foot_has_contact = self.foot_air_time.bool()
                self.foot_ids = [self.robot.body_names.index(name) for name in ("left_foot_link", "right_foot_link")]
                if args.learn_steps:
                    self.last_stance_xy = self.zeros(4).view(self.num_envs, 2, 2)
                    self.advancing_steps = self.zeros(2)
                    self.has_stance_sample = torch.zeros_like(self.foot_has_contact)
            self.intercept_height = .52
            self.racket_reach_xy = self.tensor([.32, -.25])
            self.ball_eta = self.zeros(1).flatten()
            self.crossed = torch.zeros_like(self.episode_length_buf, dtype=torch.bool)
            self.ball_settled = torch.zeros_like(self.crossed)
            self.intercept_error = self.zeros(1).flatten()
            self.intercept_body_xy = self.zeros(2)
            self.intercept_prediction_error = self.zeros(2)
            self.first_prediction_xy = self.zeros(2)
            self.first_ball_eta = self.zeros(1).flatten()
            self.actual_ball_time = self.zeros(1).flatten()
            self.intercept_balance = self.zeros(3)
            if args.trajectory_prior:
                prior = json.loads(args.trajectory_prior.read_text())
                if not prior["ball_stage"] or prior["leg_action_scale"] != args.leg_action_scale:
                    raise ValueError("Prior must use the same ball stage and leg action conversion")
                self.prior_joints = [self.robot.joint_names.index(name) for name in prior["joint_names"]]
                knots = self.tensor(prior["best"][0]["knots"])
                knots = torch.cat((knots.new_zeros(1, len(self.prior_joints)), knots), dim=0)
                self.prior_commands = trajectory_commands(knots[None], prior["knot_steps"], self.max_episode_length)[:, 0]
            if args.booster_walk:
                suffixes = ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll")
                self.walk_joints = [self.robot.joint_names.index(side + "_" + name)
                                    for side in ("Left", "Right") for name in suffixes]
                self.walk_default = self.tensor([-.2, 0., 0., .4, -.25, 0.] * 2)
                q = next(iter(self.poses.values()))[0].clone()
                q[self.walk_joints] = self.walk_default
                self.poses = {"booster_walk": (q, self.tensor(args.walk_spawn_height), self.tensor([1., 0., 0., 0.]))}
                self.walk_policy = torch.jit.load(str(args.booster_walk), map_location=self.device).eval()
                self.walk_last_action = self.zeros(12)
                self.walk_phase = self.zeros(1)
                self.walking = torch.zeros_like(self.crossed)
                if args.walk_torque_match:
                    actuators = {}
                    for group in ("legs", "feet"):
                        actuator = self.robot.actuators[group]
                        for index, joint in enumerate(self.robot.joint_names):
                            if joint not in actuator.joint_names:
                                continue
                            local_index = actuator.joint_names.index(joint)
                            actuators[index] = (actuator.stiffness[:, local_index], actuator.damping[:, local_index])
                    self.walk_kp = torch.stack([actuators[i][0] for i in self.walk_joints], dim=1)
                    self.walk_kd = torch.stack([actuators[i][1] for i in self.walk_joints], dim=1)
                    self.vendor_kp = self.tensor([200., 200., 200., 200., 50., 50.] * 2)
                    self.vendor_kd = self.tensor([5., 5., 5., 5., 3., 3.] * 2)
                    self.vendor_limits = self.tensor([60., 25., 30., 60., 24., 15.] * 2)
            if args.ball_stage:
                self.feeds = self.make_feeds()
            if args.move_stage:
                if not args.pose_json or (not args.sidestep_velocity and "feedback" not in selected):
                    raise ValueError("Movement requires the validated standing pose and feedback gains")
                if not args.sidestep_velocity:
                    self.feedback = self.tensor(selected["feedback"][:3])
                    self.initial_pitch = float(selected["pitch"])
                self.hip_pitch = [self.robot.joint_names.index(f"{side}_Hip_Pitch") for side in ("Left", "Right")]
                self.ankle_pitch = [self.robot.joint_names.index(f"{side}_Ankle_Pitch") for side in ("Left", "Right")]
                self.moving_joints = self.tensor([any(s in name for s in ("Hip", "Knee", "Ankle"))
                                                  for name in self.robot.joint_names])
                self.target_hold_steps = round(.20 / sim.step_dt)
                self.reward_keys = ("progress", "stopped_at_target", "upright", "smoothness", "failure", "velocity_guidance")
                if args.paper_footwork:
                    self.reward_keys = ("region", "settling", "posture", "footwork", "failure", "smoothness")
                    if args.footwork_progress:
                        self.reward_keys = ("progress", *self.reward_keys[1:])
                    if args.learn_steps:
                        self.reward_keys += ("goal_velocity",)
            else:
                self.reward_keys = ("upright", "staying_calm", "action_rate", "fall", "racket_on_floor")
            self.episode_reward = self.zeros(len(self.reward_keys))
            self.action_scale = self.tensor([args.leg_action_scale if any(x in name for x in ("Hip", "Knee", "Ankle"))
                                            else .25 for name in self.robot.joint_names])
            if args.mirror_lateral:
                names = self.robot.joint_names
                swapped = [n.replace("Left_", "Right_", 1) if n.startswith("Left_") else
                           n.replace("Right_", "Left_", 1) if n.startswith("Right_") else n for n in names]
                self.mirror_indices = [names.index(n) for n in swapped]
                self.mirror_joint_signs = self.tensor([-1. if n.endswith(("Roll", "Yaw", "yaw")) or n == "Waist"
                                                       else 1. for n in names])
            self.pose_name = next(iter(self.poses))
            self.perturb = False
            self.generator = torch.Generator(device=self.device)
            self.generator.manual_seed(args.seed)

        def tensor(self, value):
            return torch.as_tensor(value, device=self.device, dtype=torch.float32)

        def zeros(self, count):
            return torch.zeros(self.num_envs, count, device=self.device)

        def trajectory_step(self):
            elapsed = (self.first_ball_eta - self.ball_eta).clamp_min(0.)
            if args.tempo_match_eta:
                rate = (1.02 / self.first_ball_eta.clamp_min(.5)).clamp(.8, 1.35)
                elapsed = elapsed * rate
            return (elapsed / self.sim.step_dt).clamp_max(self.max_episode_length - 1)

        def noise(self, shape, amplitude):
            return (2 * torch.rand(shape, generator=self.generator, device=self.device) - 1) * amplitude

        def make_feeds(self):
            """Controlled, post-net feeds with at least 0.8 s of reaction time."""
            from math import ceil
            sim = self.sim
            dt = sim.physics_dt
            bank = []
            times = (.98, 1.07, 1.16) if args.long_ball_feed else (.82, .90, .98)
            forward_speeds = (-1.15, -1.45, -1.70) if args.long_ball_feed else (-1.70, -2.10, -2.45)
            for t, vx, vz, vy in product(times, forward_speeds, (.60, 1.0, 1.4),
                                         (-.20, 0., .20)):
                initial_velocity = np.array([vx, vy, vz])
                v = initial_velocity.copy()
                delta = np.zeros(3)
                for _ in range(ceil(t / dt)):
                    v += dt * (np.array([0., 0., sim.cfg.gravity_z]) - sim._drag_k / sim._mass * np.linalg.norm(v) * v)
                    delta += dt * v
                if -1.68 - delta[0] < -.08 and .52 - delta[2] < 4.2 and v[2] < 0:
                    bank.append([*delta, *initial_velocity])
            if not bank:
                raise ValueError("No feasible post-net shuttle feeds")
            return self.tensor(bank)

        def predict_intercept(self, pos, vel):
            """Predict crossing of the low striking plane under official quadratic drag."""
            p, v = pos.clone(), vel.clone()
            found = torch.zeros(len(p), dtype=torch.bool, device=self.device)
            where = p[:, :2].clone()
            eta = torch.zeros_like(p[:, 0])
            dt = .045
            for step in range(27):
                acceleration = -(self.sim._drag_k / self.sim._mass) * v.norm(dim=1, keepdim=True) * v
                acceleration[:, 2] += self.sim.cfg.gravity_z
                next_p = p + dt * (v + .5 * dt * acceleration)
                v = v + dt * acceleration
                crosses = ~found & (p[:, 2] > self.intercept_height) & (next_p[:, 2] <= self.intercept_height)
                fraction = ((p[:, 2] - self.intercept_height) / (p[:, 2] - next_p[:, 2]).clamp_min(.0001)).clamp(0., 1.)
                where = torch.where(crosses[:, None], torch.lerp(p[:, :2], next_p[:, :2], fraction[:, None]), where)
                eta = torch.where(crosses, (step + fraction) * dt, eta)
                found |= crosses
                p = next_p
            return where, eta, found

        def reset_feed(self, ids):
            n = len(ids)
            # The true intercept is used to set the feed, never passed to the policy.
            true_xy = self.target_xy[ids] + self.racket_reach_xy
            idx = torch.randint(len(self.feeds), (n,), device=self.device, generator=self.generator)
            feed = self.feeds[idx]
            desired = torch.cat((true_xy, self.sim.scene.env_origins[ids, 2:3] + self.intercept_height), dim=1)
            start = desired - feed[:, :3]
            orientation = self.robot.data.root_quat_w[ids].new_tensor([1., 0., 0., 0.]).expand(n, -1)
            self.sim._shuttle.write_root_pose_to_sim(torch.cat((start, orientation), dim=1), env_ids=ids)
            self.sim._shuttle.write_root_velocity_to_sim(torch.cat((feed[:, 3:], torch.zeros_like(start)), dim=1), env_ids=ids)
            self.sim.prev_shuttle_pos_w[ids] = start
            self.sim.curr_shuttle_pos_w[ids] = start
            self.sim.last_hitter[ids] = 1
            self.sim.next_hitter[ids] = 0
            for flag in ("rally_resolved", "shuttle_landed", "_in_contact", "serve_height_fault", "double_hit_fault"):
                getattr(self.sim, flag)[ids] = False
            adjusted = start.clone()
            adjusted[:, 2] -= self.sim.scene.env_origins[ids, 2]
            xy, eta, valid = self.predict_intercept(adjusted, feed[:, 3:])
            if not bool(valid.all()):
                raise RuntimeError("Configured shuttle feed never crosses the interception plane")
            self.target_xy[ids] = xy - self.racket_reach_xy
            self.ball_eta[ids] = eta
            self.first_prediction_xy[ids] = xy
            self.first_ball_eta[ids] = eta

        def update_ball_target(self, old_ball, at_rest, failed, speed, heading):
            state = self.robot.data
            ball = self.sim._shuttle.data.root_pos_w
            local_z = ball[:, 2] - self.sim.scene.env_origins[:, 2]
            old_z = old_ball[:, 2] - self.sim.scene.env_origins[:, 2]
            crosses = ~self.crossed & (old_z > self.intercept_height) & (local_z <= self.intercept_height)
            fraction = ((old_z - self.intercept_height) / (old_z - local_z).clamp_min(.0001)).clamp(0., 1.)
            contact_xy = torch.lerp(old_ball[:, :2], ball[:, :2], fraction[:, None])
            delta = contact_xy - state.root_pos_w[:, :2]
            local = quat_apply_inverse(yaw_quat(state.root_quat_w), torch.cat((delta, torch.zeros_like(delta[:, :1])), dim=1))
            self.intercept_body_xy[crosses] = local[crosses, :2]
            self.intercept_error[crosses] = (local[crosses, :2] - self.racket_reach_xy).norm(dim=1)
            recent_xy = self.target_xy[crosses] + self.racket_reach_xy
            self.intercept_prediction_error[crosses, 0] = (self.first_prediction_xy[crosses] - contact_xy[crosses]).norm(dim=1)
            self.intercept_prediction_error[crosses, 1] = (recent_xy - contact_xy[crosses]).norm(dim=1)
            self.actual_ball_time[crosses] = (self.episode_length_buf[crosses] - 1 + fraction[crosses]) * self.sim.step_dt
            self.intercept_balance[crosses, 0] = speed[crosses]
            self.intercept_balance[crosses, 1] = self.target_hold[crosses] * self.sim.step_dt
            self.intercept_balance[crosses, 2] = heading[crosses]
            self.ball_settled |= crosses & at_rest & ~failed & (self.intercept_error <= .105) & (self.target_hold >= 5)
            self.target_xy[crosses] = contact_xy[crosses] - self.racket_reach_xy
            self.crossed |= crosses
            self.ball_eta.sub_(self.sim.step_dt).clamp_min_(0.)
            if (self.sim._sim_step_counter // self.sim.cfg.decimation) % 5 == 0:
                adjusted = ball.clone()
                adjusted[:, 2] = local_z
                xy, eta, valid = self.predict_intercept(adjusted, self.sim._shuttle.data.root_lin_vel_w)
                refresh = valid & ~self.crossed
                self.target_xy[refresh] = xy[refresh] - self.racket_reach_xy
                self.ball_eta[refresh] = eta[refresh]

        def reset_indices(self, ids):
            if not len(ids):
                return
            neutral, height, quat = self.poses[self.pose_name]
            n = len(ids)
            origin = self.sim.scene.env_origins[ids]
            root = origin.clone()
            root[:, :2] = self.home_xy[ids]
            root[:, 2] += height if height.ndim == 0 else height[ids]
            quat = quat.expand(n, -1) if quat.ndim == 1 else quat[ids]
            q = (neutral.expand(n, -1) if neutral.ndim == 1 else neutral[ids]).clone()
            dq = torch.zeros_like(q)
            root_velocity = q.new_zeros((n, 6))
            if self.perturb:
                angles = self.noise((n, 3), .035)
                quat = quat_mul(quat_from_euler_xyz(*angles.unbind(1)), quat)
                q += self.noise(q.shape, .015)
                root_velocity[:, :2] = self.noise((n, 2), .06)
                root_velocity[:, 3:5] = self.noise((n, 2), .08)
            if not args.sidestep_velocity:
                limits = self.robot.data.soft_joint_pos_limits[ids]
                q = q.clamp(limits[..., 0], limits[..., 1])
            self.robot.reset(ids)
            self.robot.write_root_pose_to_sim(torch.cat((root, quat), 1), env_ids=ids)
            self.robot.write_root_velocity_to_sim(root_velocity, env_ids=ids)
            self.robot.write_joint_state_to_sim(q, dq, env_ids=ids)
            self.episode_length_buf[ids] = 0
            self.last_action[ids] = 0.
            self.episode_reward[ids] = 0.
            self.target_hold[ids] = 0
            self.target_xy[ids] = self.home_xy[ids]
            if args.booster_walk:
                self.walk_last_action[ids] = 0.
                self.walk_phase[ids] = 0.
                self.walking[ids] = False
            if args.move_stage:
                sign = torch.where(self.noise((n,), 1.) > 0., 1., -1.)
                mid = (args.lateral_min + args.lateral_max) * .5
                half_range = (args.lateral_max - args.lateral_min) * .5
                self.target_xy[ids, 1] += sign * (mid + self.noise((n,), half_range))
                if args.planar_stage or args.ball_stage:
                    self.target_xy[ids, 0] += self.noise((n,), args.fore_aft_range)
            if args.paper_footwork:
                angles = self.noise((n, 1), torch.pi) + torch.arange(footwork_targets, device=self.device) * torch.pi
                angles = angles + self.noise((n, footwork_targets), .35)
                midpoint = (args.footwork_target_min + args.footwork_target_max) / 2.
                half_range = (args.footwork_target_max - args.footwork_target_min) / 2.
                radius = midpoint + self.noise((n, footwork_targets), half_range)
                offset = radius[..., None] * torch.stack((angles.cos(), angles.sin()), dim=-1)
                self.waypoints[ids] = self.home_xy[ids, None] + offset
                self.target_xy[ids] = self.waypoints[ids, 0]
                self.waypoints_reached[ids] = 0
                self.waypoints_settled[ids] = 0
                self.foot_air_time[ids] = 0.
                self.foot_has_contact[ids] = False
                if args.learn_steps:
                    self.has_stance_sample[ids] = False
                    self.advancing_steps[ids] = 0.
            if args.ball_stage:
                self.crossed[ids] = False
                self.ball_settled[ids] = False
                self.intercept_error[ids] = 0.
                self.intercept_body_xy[ids] = 0.
                self.intercept_prediction_error[ids] = 0.
                self.actual_ball_time[ids] = 0.
                self.intercept_balance[ids] = 0.
                self.reset_feed(ids)
            if args.booster_walk and args.walk_side_phase:
                negative_goal = self.target_xy[ids, 1] < self.home_xy[ids, 1]
                self.walk_phase[ids, 0] = .5 * negative_goal

        @torch.inference_mode()
        def reset(self, seed=None, initialize_scene=False):
            if seed is not None:
                self.generator.manual_seed(seed)
            if initialize_scene:
                self.sim.reset(seed=args.seed)
            self.reset_indices(self.all_ids)
            self.sim.scene.write_data_to_sim()
            self.sim.sim.forward()
            return self.get_observations()

        def get_observations(self):
            data = self.robot.data
            home_error = self.target_xy - data.root_pos_w[:, :2]
            sweet_pos = data.body_link_pos_w[:, self.sweet_id] - data.root_pos_w
            normal = quat_apply(data.body_link_quat_w[:, self.racket_id], self.forward)
            sweet_velocity = data.body_link_lin_vel_w[:, self.sweet_id]
            # Coordinates of the deployed target use the same court frame as these racket features.
            # Future target fields are active, sweet-to-target xyz, target normal xyz, and seconds to hit.
            reserved = self.zeros(8)
            if args.paper_footwork:
                reserved[:, 0] = 1. - self.episode_length_buf.remainder(self.target_steps) / self.target_steps
                reserved[:, 1:3] = quat_apply(yaw_quat(data.root_quat_w), self.forward)[:, :2]
                reserved[:, 3:5] = self.foot_has_contact
            if args.ball_stage:
                reserved[:, -1] = self.ball_eta
                if args.trajectory_prior:
                    reserved[:, -2] = self.trajectory_step() * self.sim.step_dt
            joints = data.joint_pos - self.poses[self.pose_name][0]
            joint_velocity = .1 * data.joint_vel
            lin_velocity, ang_velocity, gravity = data.root_lin_vel_b, .25 * data.root_ang_vel_b, data.projected_gravity_b
            last_action = self.last_action
            if args.mirror_lateral:
                reflected = self.target_xy[:, 1:2] < self.home_xy[:, 1:2]
                joints, joint_velocity, last_action = (
                    self.reflect_joints(x, reflected) for x in (joints, joint_velocity, last_action)
                )
                sign = torch.where(reflected, -1., 1.)
                home_error = torch.cat((home_error[:, :1], sign * home_error[:, 1:]), dim=1)
                polar = torch.cat((torch.ones_like(sign), sign, torch.ones_like(sign)), dim=1)
                lin_velocity, gravity = lin_velocity * polar, gravity * polar
                ang_velocity = ang_velocity * sign * polar
                # The right-hand racket is asymmetric; omit it for the mirrored movement controller.
                sweet_pos, normal, sweet_velocity = self.zeros(3), self.zeros(3), self.zeros(3)
            obs = torch.cat((joints, joint_velocity, lin_velocity, ang_velocity, gravity,
                             last_action, home_error, sweet_pos, normal, .2 * sweet_velocity,
                             reserved), dim=1)
            return TensorDict({"policy": obs}, batch_size=[self.num_envs])

        def reflect_joints(self, values, reflected):
            mirrored = values[:, self.mirror_indices] * self.mirror_joint_signs
            return torch.where(reflected, mirrored, values)

        def booster_targets(self):
            state = self.robot.data
            yaw = yaw_quat(state.root_quat_w)
            delta = self.target_xy - state.root_pos_w[:, :2]
            distance = delta.norm(dim=1)
            speed = state.root_lin_vel_w[:, :2].norm(dim=1)
            self.walking |= distance > .065
            self.walking &= (distance > .035) | (speed > .14)
            velocity = args.walk_position_gain * delta - args.walk_velocity_damping * state.root_lin_vel_w[:, :2]
            velocity = velocity.clamp(-.6, .6) * self.walking[:, None]
            command = quat_apply_inverse(yaw, torch.cat((velocity, self.zeros(1)), dim=1))
            facing = quat_apply(yaw, self.forward)
            command[:, 2] = (-2. * torch.atan2(facing[:, 1], facing[:, 0])).clamp(-.6, .6)
            phase = self.walk_phase * (2 * torch.pi)
            gait = torch.cat((phase.cos(), phase.sin()), 1) * self.walking[:, None]
            obs = torch.cat((state.projected_gravity_b, state.root_ang_vel_b, command, gait,
                             state.joint_pos[:, self.walk_joints] - self.walk_default,
                             .1 * state.joint_vel[:, self.walk_joints], self.walk_last_action), dim=1)
            action = self.walk_policy(obs).clamp(-1., 1.)
            self.walk_last_action.copy_(action)
            self.walk_phase.add_(self.sim.step_dt * 1.5 * self.walking[:, None]).remainder_(1.)
            target = self.poses[self.pose_name][0].expand(self.num_envs, -1).clone()
            joint_target = self.walk_default + action
            if args.walk_torque_match:
                position = state.joint_pos[:, self.walk_joints]
                velocity = state.joint_vel[:, self.walk_joints]
                requested = self.vendor_kp * (joint_target - position) - self.vendor_kd * velocity
                requested = requested.clamp(-self.vendor_limits, self.vendor_limits)
                joint_target = position + ((requested + self.walk_kd * velocity) / self.walk_kp).clamp(-.65, .65)
            target[:, self.walk_joints] = joint_target
            limits = state.soft_joint_pos_limits
            return target.clamp(limits[..., 0], limits[..., 1])

        @torch.inference_mode()
        def step(self, actions):
            bounded = actions.clamp(-1., 1.)
            if args.trajectory_prior:
                phase = self.trajectory_step()
                if args.tempo_match_eta:
                    first = phase.floor().long()
                    last = (first + 1).clamp_max(self.max_episode_length - 1)
                    prior = torch.lerp(self.prior_commands[first], self.prior_commands[last], (phase - first)[:, None])
                else:
                    prior = self.prior_commands[phase.round().long()]
                bounded *= args.prior_residual_scale
                bounded[:, self.prior_joints] += prior
                bounded.clamp_(-1., 1.)
            if args.mirror_lateral:
                bounded = self.reflect_joints(bounded, self.target_xy[:, 1:2] < self.home_xy[:, 1:2])
            residual = bounded * self.action_scale
            if args.move_stage:
                state = self.robot.data
                bounded = bounded * self.moving_joints
                bounded = torch.lerp(self.last_action, bounded, args.leg_action_alpha)
                residual = bounded * self.action_scale
                g = state.projected_gravity_b
                pitch_error = (torch.atan2(g[:, 0], -g[:, 2]) - self.initial_pitch
                               + .12 * state.root_ang_vel_b[:, 1]).clamp(-.5, .5)
                position_error = ((state.root_pos_w[:, 0] - self.target_xy[:, 0])
                                  + .20 * state.root_lin_vel_w[:, 0]).clamp(-.3, .3)
                if args.paper_footwork:
                    position_error.zero_()
                residual[:, self.hip_pitch] += (self.feedback[0] * pitch_error).clamp(-.20, .20)[:, None]
                residual[:, self.ankle_pitch] += (self.feedback[1] * pitch_error
                                                 + self.feedback[2] * position_error).clamp(-.20, .20)[:, None]
                residual_limit = args.leg_action_scale if args.learn_steps else .32
                residual.clamp_(-residual_limit, residual_limit)
                goal_delta = self.target_xy - state.root_pos_w[:, :2]
                previous_distance = goal_delta.norm(dim=1)
            q = self.booster_targets() if args.booster_walk else self.poses[self.pose_name][0] + residual
            raw = (q - self.term._offset) / self.term._scale
            if args.ball_stage:
                old_ball = self.sim._shuttle.data.root_pos_w.clone()
                was_crossed = self.crossed.clone()
            self.sim.step(torch.cat((raw, self.opp_action), dim=1))
            data = self.robot.data
            self.episode_length_buf += 1
            root_height = data.root_pos_w[:, 2] - self.sim.scene.env_origins[:, 2]
            fallen = has_fallen(data.projected_gravity_b, root_height)
            racket_clearance = self.sim.lowest_racket_clearance.clone()
            racket_on_floor = racket_clearance <= .002
            nonfoot = self.sim.nonfoot_ground.clone() if args.move_stage else torch.zeros_like(fallen)
            failed = fallen | racket_on_floor | nonfoot
            timeout = (self.episode_length_buf >= self.max_episode_length) & ~failed
            done = failed | timeout
            drift = (data.root_pos_w[:, :2] - self.target_xy).norm(dim=1)
            tilt = torch.rad2deg((-data.projected_gravity_b[:, 2]).clamp(-1., 1.).acos())
            speed = data.root_lin_vel_w[:, :2].norm(dim=1)
            heading = quat_apply(yaw_quat(data.root_quat_w), self.forward)[:, 0]
            calm = torch.exp(-((speed / .30).square() + (data.root_ang_vel_b.norm(dim=1) / 1.3).square()))
            staying = torch.exp(-(drift / .16).square())
            terms = torch.stack((self.sim.step_dt * torch.exp(-(tilt / 22.).square()),
                                 .75 * self.sim.step_dt * staying * calm,
                                 -.05 * self.sim.step_dt * (bounded - self.last_action).square().mean(dim=1),
                                 -2. * fallen,
                                 -2. * (racket_on_floor & ~fallen)), dim=1)
            if args.move_stage:
                radius = footwork_radius if args.paper_footwork else .075
                at_rest = (drift <= radius) & (speed <= .15) & ~failed & (heading >= .94)
                self.target_hold.copy_(torch.where(at_rest, self.target_hold + 1, 0))
                first_settled = (self.target_hold == self.target_hold_steps) & ~failed
                proximity = torch.exp(-(drift / .11).square())
                impact = torch.zeros_like(drift)
                hold_reward = torch.zeros_like(drift)
                if args.ball_stage:
                    self.update_ball_target(old_ball, at_rest, failed, speed, heading)
                    new_cross = self.crossed & ~was_crossed
                    impact = new_cross * (1.5 * self.ball_settled
                                          + .5 * torch.exp(-(self.intercept_error / .10).square()))
                    upright_hold = torch.exp(-((drift / .075).square() + (speed / .18).square()
                                               + (tilt / 12.).square()))
                    hold_reward = (self.sim.step_dt * args.post_intercept_stop_weight * upright_hold
                                   * was_crossed * ~failed)
                command = 3. * goal_delta
                command *= (.45 / command.norm(dim=1).clamp_min(.45))[:, None]
                command = torch.where((previous_distance <= .035)[:, None], 0., command)
                velocity_error = (data.root_lin_vel_w[:, :2] - command).square().sum(dim=1)
                moving = self.sim.step_dt * args.velocity_guidance_weight * torch.exp(-velocity_error / .22**2) * ~failed
                terms = torch.stack((7. * (previous_distance - drift).clamp(-.05, .05),
                                     self.sim.step_dt * args.settle_weight * proximity * calm + .5 * first_settled
                                     + impact + hold_reward,
                                     self.sim.step_dt * (.50 * torch.exp(-(tilt / 18.).square()) + .05 * heading),
                                     -.03 * self.sim.step_dt * (bounded - self.last_action).square().mean(dim=1),
                                     -3. * failed, moving), dim=1)
            if args.paper_footwork:
                dt = self.sim.step_dt
                contact_force = self.sim.feet_view.get_contact_force_matrix(dt=self.sim.physics_dt)
                contact = contact_force.reshape(self.num_envs, 2, 3)[..., 2] > 5.
                foot_velocity = data.body_link_lin_vel_w[:, self.foot_ids]
                touchdown = contact & ~self.foot_has_contact & (self.foot_air_time > .06)
                moving_goal = drift > footwork_radius
                useful_air = (self.foot_air_time - .06).clamp(0., .20)
                landing_bonus = .5 * (touchdown * useful_air).sum(dim=1) * moving_goal
                slip = (contact * foot_velocity[..., :2].square().sum(dim=-1)).sum(dim=1)
                double_flight = ~contact.any(dim=1)
                hard_landing = (touchdown * foot_velocity[..., 2].clamp_max(0.).square()).sum(dim=1)
                self.foot_air_time.copy_(torch.where(contact, 0., self.foot_air_time + dt))
                self.foot_has_contact.copy_(contact)
                if args.learn_steps:
                    direction = goal_delta / previous_distance.clamp_min(1e-5)[:, None]
                    foot_xy = data.body_link_pos_w[:, self.foot_ids, :2]
                    forward_step = ((foot_xy - self.last_stance_xy) * direction[:, None]).sum(dim=-1)
                    advancing = (touchdown & self.has_stance_sample & (forward_step >= .07)
                                 & (previous_distance > footwork_radius)[:, None] & ~failed[:, None])
                    self.advancing_steps.add_(advancing)
                    landing_bonus = 3. * (advancing * forward_step.clamp(0., .40)).sum(dim=1)
                    self.last_stance_xy.copy_(torch.where(contact[..., None], foot_xy, self.last_stance_xy))
                    self.has_stance_sample |= contact
                if args.footwork_progress:
                    progress = (previous_distance - footwork_radius).clamp_min(0.) - (drift - footwork_radius).clamp_min(0.)
                    approach = args.footwork_progress_weight * progress
                else:
                    approach = dt * 4. * torch.exp(-4. * (drift - footwork_radius).clamp_min(0.))
                terms = torch.stack((
                    approach,
                    dt * 1.5 * ~moving_goal * calm,
                    dt * (.65 * torch.exp(-(tilt / 18.).square()) + .25 * heading
                          + .35 * torch.exp(-((root_height - .62) / .10).square())),
                    landing_bonus - dt * (.4 * slip + .5 * double_flight + .1 * hard_landing),
                    -3. * failed,
                    -.08 * dt * (bounded - self.last_action).square().mean(dim=1),
                ), dim=1)
                if args.learn_steps:
                    desired_speed = (1.5 * (previous_distance - footwork_radius)).clamp(0., .65)
                    velocity_error = (data.root_lin_vel_w[:, :2] - desired_speed[:, None] * direction).square().sum(dim=1)
                    settled_posture = terms[:, 2] * ~moving_goal
                    terms[:, 2] = settled_posture - .6 * dt * (tilt / 30.).square()
                    velocity_gain = 1.5 * dt * (torch.exp(-velocity_error / .35**2)
                                                - torch.exp(-desired_speed.square() / .35**2))
                    terms = torch.cat((terms, (velocity_gain * ~failed)[:, None]), dim=1)
                boundary = self.episode_length_buf.remainder(self.target_steps) == 0
                self.waypoints_reached.add_(boundary & ~failed & ~moving_goal)
                self.waypoints_settled.add_(boundary & ~failed & (self.target_hold >= self.target_hold_steps))
                next_ids = (boundary & ~done).nonzero().flatten()
                self.target_xy[next_ids] = self.waypoints[next_ids, self.episode_length_buf[next_ids] // self.target_steps]
                self.target_hold[next_ids] = 0
            self.episode_reward += terms
            self.last_action.copy_(bounded)
            extras = {"time_outs": timeout, "drift": drift, "tilt": tilt, "fallen": fallen,
                      "speed": speed, "root_height": root_height, "racket_on_floor": racket_on_floor,
                      "racket_clearance": racket_clearance}
            if args.move_stage:
                extras["settled_at_finish"] = (self.target_hold >= self.target_hold_steps) & timeout
                extras["nonfoot_ground"] = nonfoot
                extras["lateral_displacement"] = data.root_pos_w[:, 1] - self.home_xy[:, 1]
            if args.paper_footwork:
                extras["waypoints_reached"] = self.waypoints_reached.clone()
                extras["waypoints_settled"] = self.waypoints_settled.clone()
                if args.learn_steps:
                    extras["advancing_steps"] = self.advancing_steps.clone()
            if args.ball_stage:
                extras["interception"] = (self.ball_settled & timeout).clone()
                extras["crossed"] = self.crossed.clone()
                extras["intercept_body_xy"] = self.intercept_body_xy.clone()
                extras["intercept_prediction_error"] = self.intercept_prediction_error.clone()
                extras["intercept_times"] = torch.stack((self.first_ball_eta, self.actual_ball_time), dim=1)
                extras["intercept_balance"] = self.intercept_balance.clone()
            if done.any():
                extras["log"] = {
                    ("Stand/survived_episode" if args.paper_footwork else "Stand/survived_3s"): timeout[done].float().mean(),
                    "Stand/final_drift_m": drift[done].mean(),
                    "Stand/final_tilt_deg": tilt[done].mean(),
                    "Stand/racket_on_floor": racket_on_floor[done].float().mean(),
                    **{f"StandReward/{key}": self.episode_reward[done, i].mean()
                       for i, key in enumerate(self.reward_keys)},
                }
                if args.move_stage:
                    extras["log"].update({"Move/settled_at_finish": extras["settled_at_finish"][done].float().mean(),
                                          "Move/final_error_m": drift[done].mean(), "Move/nonfoot_ground": nonfoot[done].float().mean()})
                if args.ball_stage:
                    extras["log"]["Move/ready_at_intercept"] = extras["interception"][done].float().mean()
                if args.paper_footwork:
                    extras["log"]["Footwork/region_rate"] = (self.waypoints_reached[done].float() / footwork_targets).mean()
                    extras["log"]["Footwork/settled_rate"] = (self.waypoints_settled[done].float() / footwork_targets).mean()
                    extras["log"]["Footwork/survived_episode"] = timeout[done].float().mean()
                    if args.learn_steps:
                        counts = self.advancing_steps[done]
                        extras["log"]["Footwork/advancing_steps"] = counts.sum(dim=1).mean()
                        extras["log"]["Footwork/both_feet_step_rate"] = (counts > 0).all(dim=1).float().mean()
                self.reset_indices(done.nonzero().flatten())
                self.sim.scene.write_data_to_sim()
                self.sim.sim.forward()
            return self.get_observations(), terms.sum(dim=1), done, extras

    @torch.inference_mode()
    def evaluate(env, policy, seed, perturb, record_trace=False):
        env.perturb = perturb
        obs = env.reset(seed)
        active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        if args.move_stage:
            original_targets = (env.target_xy[:, 1] - env.home_xy[:, 1]).clone()
            settled = torch.zeros_like(active)
            nonfoot_failures = torch.zeros_like(active)
            final_error = env.zeros(1).flatten()
            min_error = torch.full_like(final_error, float("inf"))
            final_displacement = torch.zeros_like(final_error)
        if args.ball_stage:
            intercepted = torch.zeros_like(active)
            crossed = torch.zeros_like(active)
            intercept_xy = env.zeros(2)
            prediction_error = env.zeros(2)
            intercept_times = env.zeros(2)
            intercept_balance = env.zeros(3)
        survived = torch.zeros_like(active)
        if args.paper_footwork:
            reached_waypoints = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
            settled_waypoints = torch.zeros_like(reached_waypoints)
            if args.learn_steps:
                advancing_steps = env.zeros(2)
        racket_grounded = torch.zeros_like(active)
        times = env.zeros(1).flatten()
        peak_drift, peak_tilt, end_speed = (torch.zeros_like(times) for _ in range(3))
        minimum_clearance = torch.full_like(times, float("inf"))
        if record_trace:
            trace = []
            origin = env.sim.scene.env_origins
        for step in range(env.max_episode_length):
            if record_trace:
                state = env.robot.data
                pose = (state.root_pos_w - origin, state.root_quat_w, state.joint_pos)
                target = env.target_xy - origin[:, :2]
                if args.paper_footwork:
                    trace.append(torch.cat((*pose, target), dim=1))
                else:
                    trace.append(torch.cat((*pose, env.sim._shuttle.data.root_pos_w - origin,
                                            target, env.ball_eta[:, None]), dim=1))
            actions = env.zeros(env.num_actions) if policy is None else policy(obs)
            obs, _, done, extras = env.step(actions)
            peak_drift = torch.where(active, torch.maximum(peak_drift, extras["drift"]), peak_drift)
            peak_tilt = torch.where(active, torch.maximum(peak_tilt, extras["tilt"]), peak_tilt)
            minimum_clearance = torch.where(active, torch.minimum(minimum_clearance, extras["racket_clearance"]),
                                            minimum_clearance)
            finish = active & done
            if args.paper_footwork:
                reached_waypoints[finish] = extras["waypoints_reached"][finish]
                settled_waypoints[finish] = extras["waypoints_settled"][finish]
                if args.learn_steps:
                    advancing_steps[finish] = extras["advancing_steps"][finish]
            times[finish] = (step + 1) * env.sim.step_dt
            end_speed[finish] = extras["speed"][finish]
            survived |= finish & extras["time_outs"]
            racket_grounded |= finish & extras["racket_on_floor"]
            if args.move_stage:
                settled |= finish & extras["settled_at_finish"]
                nonfoot_failures |= finish & extras["nonfoot_ground"]
                final_error[finish] = extras["drift"][finish]
                min_error = torch.where(active, torch.minimum(min_error, extras["drift"]), min_error)
                final_displacement[finish] = extras["lateral_displacement"][finish]
            if args.ball_stage:
                intercepted |= finish & extras["interception"]
                crossed |= finish & extras["crossed"]
                intercept_xy[finish] = extras["intercept_body_xy"][finish]
                prediction_error[finish] = extras["intercept_prediction_error"][finish]
                intercept_times[finish] = extras["intercept_times"][finish]
                intercept_balance[finish] = extras["intercept_balance"][finish]
            active &= ~done
            if not active.any():
                break
        result = {"seed": seed, "perturbed": perturb, "trials": env.num_envs,
                "survived_3s": int(survived.sum()),
                "survived_3s_with_drift_le_10cm": int((survived & (peak_drift <= .10)).sum()),
                "racket_floor_failures": int(racket_grounded.sum()),
                "mean_duration_s": float(times.mean()), "mean_peak_drift_m": float(peak_drift.mean()),
                "mean_peak_tilt_deg": float(peak_tilt.mean()), "mean_end_speed_ms": float(end_speed.mean()),
                "episodes": [{"duration_s": t, "survived": s, "peak_drift_m": d, "peak_tilt_deg": a,
                              "end_speed_ms": v, "racket_on_floor": r, "minimum_racket_clearance_m": c}
                             for t, s, d, a, v, r, c in zip(times.tolist(), survived.tolist(), peak_drift.tolist(),
                                                           peak_tilt.tolist(), end_speed.tolist(),
                                                           racket_grounded.tolist(), minimum_clearance.tolist(), strict=True)]}
        if args.move_stage:
            result.update(settled_at_target=int(settled.sum()), nonfoot_ground_failures=int(nonfoot_failures.sum()),
                          mean_final_error_m=float(final_error.mean()),
                          settled_negative_y=int((settled & (original_targets < 0.)).sum()),
                          settled_positive_y=int((settled & (original_targets > 0.)).sum()))
            for row, y, at_target, error, closest, moved, touched in zip(
                result["episodes"], original_targets.tolist(), settled.tolist(), final_error.tolist(),
                min_error.tolist(), final_displacement.tolist(), nonfoot_failures.tolist(), strict=True
            ):
                row.update(target_offset_y_m=y, settled=at_target, final_error_m=error, closest_error_m=closest,
                           final_lateral_displacement_m=moved, nonfoot_ground=touched)
        if args.ball_stage:
            result.update(actual_crossings=int(crossed.sum()), ready_at_intercept=int(intercepted.sum()))
            if crossed.any():
                result["mean_initial_prediction_error_m"], result["mean_recent_prediction_error_m"] = (
                    prediction_error[crossed].mean(dim=0).tolist())
            for row, actual, ready, xy, errors, times_pair, balance in zip(
                result["episodes"], crossed.tolist(), intercepted.tolist(), intercept_xy.tolist(),
                prediction_error.tolist(), intercept_times.tolist(), intercept_balance.tolist(), strict=True
            ):
                row.update(ball_crossed=actual, ready_at_intercept=ready, ball_relative_xy_m=xy if actual else None,
                           prediction_error_initial_m=errors[0] if actual else None,
                           prediction_error_recent_m=errors[1] if actual else None,
                           initial_eta_s=times_pair[0], actual_intercept_s=times_pair[1] if actual else None,
                           speed_at_intercept_ms=balance[0] if actual else None,
                           dwell_at_intercept_s=balance[1] if actual else None,
                           heading_at_intercept_cos=balance[2] if actual else None)
        if args.paper_footwork:
            result["survived_full_episode"] = result.pop("survived_3s")
            result.pop("survived_3s_with_drift_le_10cm")
            result.update(waypoint_opportunities=env.num_envs * footwork_targets,
                          reached_waypoints=int(reached_waypoints.sum()), settled_waypoints=int(settled_waypoints.sum()))
            for row, reached, stopped in zip(result["episodes"], reached_waypoints.tolist(), settled_waypoints.tolist(), strict=True):
                row.update(reached_waypoints=reached, settled_waypoints=stopped)
            if args.learn_steps:
                result.update(mean_advancing_steps=float(advancing_steps.sum(dim=1).mean()),
                              trials_both_feet_stepped=int((advancing_steps > 0).all(dim=1).sum()))
                for row, counts in zip(result["episodes"], advancing_steps.int().tolist(), strict=True):
                    row["advancing_steps_by_foot"] = counts
        if record_trace and args.paper_footwork:
            sample = 0
            episode = result["episodes"][sample]
            count = round(episode["duration_s"] / env.sim.step_dt)
            values = torch.stack(trace)[:count:2, sample].tolist()
            frames = [{"t": step * 2 * env.sim.step_dt, "root": row[:3], "quat": row[3:7],
                       "q": row[7:-2], "target_xy": row[-2:]} for step, row in enumerate(values)]
            write_json("footwork-trace.json", {"seed": seed, "court": sample, "joint_names": env.robot.joint_names,
                                              "episode": episode, "target_interval_s": footwork_interval,
                                              "target_radius_m": footwork_radius, "frames": frames})
        elif record_trace:
            ready = [i for i, row in enumerate(result["episodes"]) if row["ready_at_intercept"]]
            if ready:
                sample = min(ready, key=lambda i: result["episodes"][i]["final_error_m"])
                fields = torch.stack(trace)[:, sample].tolist()
                last_joint = 7 + env.num_actions
                frames = [{"t": step * env.sim.step_dt, "root": row[:3], "quat": row[3:7],
                           "q": row[7:last_joint], "ball": row[last_joint:last_joint + 3],
                           "target_xy": row[last_joint + 3:last_joint + 5], "ball_eta_s": row[-1]}
                          for step, row in enumerate(fields)]
                write_json("ball-trace.json", {"seed": seed, "court": sample, "joint_names": env.robot.joint_names,
                                              "episode": result["episodes"][sample], "frames": frames})
        return result

    def write_json(name, data):
        target = args.output / name
        target.with_suffix(".tmp").write_text(json.dumps(data, indent=2) + "\n")
        target.with_suffix(".tmp").replace(target)

    def search_lateral_steps(env):
        if env.num_envs < 12:
            raise ValueError("Lateral search needs at least 12 courts")
        joint_suffixes = ("Hip_Roll", "Ankle_Roll", "Hip_Pitch", "Knee_Pitch", "Ankle_Pitch")
        joints = [env.robot.joint_names.index(side + "_" + name)
                  for side in ("Left", "Right") for name in joint_suffixes]
        generator = torch.Generator(device=env.device).manual_seed(args.seed)
        checked = json.loads(args.check_trajectory.read_text()) if args.check_trajectory else None
        if checked is not None:
            if checked["leg_action_scale"] != args.leg_action_scale:
                raise ValueError("Trajectory check must keep the original action scale")
            if checked.get("ball_stage", False) and not args.ball_stage:
                raise ValueError("A ball trajectory check requires an active shuttle")
        knot_steps = tuple(checked["knot_steps"]) if checked is not None else (
            (0, 13, 29, 52) if args.ball_stage else (0, 16, 35, 60)
        )
        if args.settle_at_intercept_search:
            knot_steps = (0, 12, 25, 40)

        def trajectory_policy(trajectories):
            commands = trajectory_commands(trajectories, knot_steps, env.max_episode_length)
            court_indices = torch.arange(env.num_envs, device=env.device)

            def policy(_observations):
                actions = env.zeros(env.num_actions)
                if args.tempo_match_eta:
                    step = env.trajectory_step()
                    first = step.floor().long()
                    last = (first + 1).clamp_max(env.max_episode_length - 1)
                    actions[:, joints] = torch.lerp(commands[first, court_indices], commands[last, court_indices],
                                                    (step - first)[:, None])
                else:
                    actions[:, joints] = commands[env.episode_length_buf, court_indices]
                return actions

            return policy

        if checked is not None:
            candidate = checked["best"][0]
            knots = env.tensor(candidate["knots"])
            trajectory = torch.cat((knots.new_zeros(1, len(joints)), knots), dim=0)
            result = evaluate(env, trajectory_policy(trajectory.expand(env.num_envs, -1, -1)),
                              args.evaluation_seed, True, args.record_ball_trace)
            write_json("trajectory-check.json", dict(candidate, evaluation=result, control={
                "tempo_match_eta": args.tempo_match_eta, "fore_aft_range_m": args.fore_aft_range,
                "ball_stage": args.ball_stage, "long_ball_feed": args.long_ball_feed,
                "lateral_range_m": [args.lateral_min, args.lateral_max], "leg_action_scale": args.leg_action_scale,
            }))
            print("TRAJECTORY_CHECK", {key: value for key, value in result.items() if key != "episodes"}, flush=True)
            return

        def score(row):
            score = (-4 * float(not row["survived"]) - 6 * row["final_error_m"] - min(row["end_speed_ms"], 1.)
                     - .02 * row["peak_tilt_deg"] + .8 * float(row["settled"]))
            if args.ball_stage:
                xy = row["ball_relative_xy_m"]
                if xy is None:
                    return score - 2.
                error = (env.tensor(xy) - env.racket_reach_xy).norm().item()
                score += 2. * float(row["ready_at_intercept"]) - 4. * error
                if args.settle_at_intercept_search:
                    near = np.exp(-(error / .12) ** 2)
                    slow = np.exp(-(row["speed_at_intercept_ms"] / .18) ** 2)
                    score += 2. * near * slow + min(row["dwell_at_intercept_s"] / .10, 1.)
            return score

        mean = env.tensor([[0.] * len(joints)] * 3)
        std = torch.full_like(mean, .26)
        if args.initial_lateral_trajectory:
            candidates = json.loads(args.initial_lateral_trajectory.read_text())
            initial = max(candidates, key=lambda row: (row["evaluation"]["settled_at_target"],
                                                       -row["evaluation"]["mean_final_error_m"]))
            mean = env.tensor(initial["knots"])
            std.fill_(.16)
        best = []
        rounds = []
        repeats = 2 if args.settle_at_intercept_search else 1
        population = env.num_envs // repeats
        if env.num_envs % repeats:
            raise ValueError("Trajectory candidates need an even number of paired trials")
        for generation in range(args.search_lateral_steps):
            sampled = (mean + std * torch.randn((population, 3, len(joints)), device=env.device,
                                               generator=generator)).clamp(-1., 1.)
            sampled[0] = mean
            sampled[1] = env.tensor(best[0]["knots"]) if best else 0.
            trajectories = torch.cat((sampled.new_zeros(population, 1, len(joints)), sampled), dim=1)
            trajectories = trajectories.repeat_interleave(repeats, dim=0)
            result = evaluate(env, trajectory_policy(trajectories), args.evaluation_seed, False)
            groups = [result["episodes"][i * repeats:(i + 1) * repeats] for i in range(population)]
            scores = [sum(score(row) for row in group) / repeats for group in groups]
            ranked = sorted(range(population), key=scores.__getitem__, reverse=True)
            elite = sampled[ranked[:max(4, population // 6)]]
            mean = torch.lerp(mean, elite.mean(0), .75)
            std = torch.lerp(std, elite.std(0, unbiased=False), .6).clamp_min(.045)
            candidates = [{"knots": sampled[i].tolist(), "score": scores[i], "episodes": groups[i],
                           "generation": generation} for i in ranked]
            unique = {tuple(value for knot in row["knots"] for value in knot): row
                      for row in sorted(best + candidates, key=lambda row: row["score"])}
            best = sorted(unique.values(), key=lambda row: row["score"], reverse=True)[:8]
            rounds.append(result)
            write_json("search.json", {"seed": args.seed, "evaluation_seed": args.evaluation_seed,
                                       "joint_names": [env.robot.joint_names[i] for i in joints],
                                       "knot_steps": knot_steps, "leg_action_scale": args.leg_action_scale,
                                       "ball_stage": args.ball_stage, "long_ball_feed": args.long_ball_feed,
                                       "fore_aft_range_m": args.fore_aft_range,
                                       "settle_at_intercept_search": args.settle_at_intercept_search,
                                       "initial_trajectory": str(args.initial_lateral_trajectory) if args.initial_lateral_trajectory else None,
                                       "lateral_m": [args.lateral_min, args.lateral_max], "rounds": rounds, "best": best})
            print("LATERAL_SEARCH", generation, result["settled_at_target"], result["survived_3s"],
                  result["mean_final_error_m"], best[0]["score"], flush=True)

        validated = []
        for candidate in best[:4]:
            knots = env.tensor(candidate["knots"])
            trajectory = torch.cat((knots.new_zeros(1, len(joints)), knots), dim=0)
            result = evaluate(env, trajectory_policy(trajectory.expand(env.num_envs, -1, -1)),
                              args.evaluation_seed + 997, True)
            validated.append(dict(candidate, evaluation=result))
            write_json("trajectory-validation.json", validated)
            print("LATERAL_SEARCH_VALIDATED", result["settled_at_target"], result["survived_3s"],
                  result["settled_negative_y"], result["settled_positive_y"], result["mean_final_error_m"],
                  result.get("ready_at_intercept"), flush=True)

    def screen(env, seed):
        """Evaluate candidate joint targets concurrently with identical control."""
        hip = [env.robot.joint_names.index(f"{side}_Hip_Pitch") for side in ("Left", "Right")]
        ankle = [env.robot.joint_names.index(f"{side}_Ankle_Pitch") for side in ("Left", "Right")]
        limits = env.robot.data.soft_joint_pos_limits[0]

        def offsets(bases, angles, heights):
            candidates = []
            for base_name, pitch, h, a, dz in product(bases, angles, angles, angles, heights):
                q, z, quat = bases[base_name]
                q = q.clone()
                q[hip] += h
                q[ankle] += a
                q = q.clamp(limits[:, 0], limits[:, 1])
                rotation = quat_from_euler_xyz(env.tensor(0.), env.tensor(pitch), env.tensor(0.))
                candidates.append((dict(base=base_name, pitch_rad=pitch, hip_rad=h, ankle_rad=a, dz_m=dz),
                                   q, z + dz, quat_mul(rotation, quat)))
            return candidates

        def run_batch(candidates, seed):
            if len(candidates) != env.num_envs:
                raise ValueError(f"Pose screening requires {len(candidates)} courts")
            env.poses["batch"] = tuple(torch.stack(xs) for xs in zip(*(c[1:] for c in candidates)))
            env.pose_name = "batch"
            nominal = evaluate(env, None, seed, False)["episodes"]
            perturbed = evaluate(env, None, seed, True)["episodes"]
            records = []
            for candidate, exact, noisy in zip(candidates, nominal, perturbed):
                changes, q, z, quat = candidate
                records.append(dict(changes=changes, q=q.tolist(), height=float(z), quat=quat.tolist(),
                                    nominal=exact, perturbed=noisy))
            return records

        def score(record):
            samples = (record["nominal"], record["perturbed"])
            return (sum(r["survived"] for r in samples), min(r["duration_s"] for r in samples),
                    -max(r["peak_drift_m"] for r in samples), -max(r["peak_tilt_deg"] for r in samples))

        coarse = sorted(run_batch(offsets(env.poses, (-.14, 0., .14), (-.02, .02)), seed),
                        key=score, reverse=True)
        write_json("coarse.json", coarse)
        print("POSE_SCREEN_COARSE", [(r["changes"], score(r)) for r in coarse[:4]], flush=True)
        distinct = []
        for row in coarse:
            if all(torch.linalg.vector_norm(env.tensor(row["q"]) - q) > .08 for _, q, _, _ in distinct):
                distinct.append((f"coarse_{len(distinct)}", *(env.tensor(row[k]) for k in ("q", "height", "quat"))))
            if len(distinct) == 2:
                break
        fine_bases = {name: (q, height, quat) for name, q, height, quat in distinct}
        refined = sorted(run_batch(offsets(fine_bases, (-.055, 0., .055), (-.012, .012)), seed + 1),
                         key=score, reverse=True)
        write_json("refined.json", refined)
        ranked = sorted(coarse + refined, key=score, reverse=True)
        selected = dict(ranked[0], joint_names=env.robot.joint_names, screen_seed=seed)
        write_json("selected_pose.json", selected)
        print("POSE_SCREEN_SELECTED", selected["changes"], score(selected), flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    cfg = DualAgentBadmintonEnvCfg()
    cfg.seed, cfg.scene.num_envs, cfg.sim.device = args.seed, args.courts, args.device
    # Move the shuttle to the far half for this robot-only experiment.
    cfg.scene.shuttle.init_state.pos = (4., 0., 1.55)
    if args.sidestep_velocity:
        cfg.events.reset_shuttle_pose.params["canonical_position"] = (-4., 4., .20)
    sim = StandScene(cfg)
    try:
        env = StandEnv(sim)
        env.reset(initialize_scene=True)
        if args.move_stage:
            from isaacsim.core.utils.stage import get_current_stage
            ground = [str(prim.GetPath()) for prim in get_current_stage().Traverse()
                      if str(prim.GetPath()).startswith("/World/ground/") and prim.GetTypeName() == "Plane"]
            if not ground:
                raise RuntimeError("Cannot detect the court collision plane")
            nonfoot = [name for name in env.robot.body_names if name not in ("left_foot_link", "right_foot_link", "racket_link")]
            sim.nonfoot_view = sim.sim.physics_sim_view.create_rigid_contact_view(
                "/World/envs/env_*/Robot0/(" + "|".join(nonfoot) + ")", filter_patterns=ground,
                max_contact_data_count=16 * len(nonfoot) * env.num_envs)
            sim.nonfoot_ground = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            if args.paper_footwork:
                sim.feet_view = sim.sim.physics_sim_view.create_rigid_contact_view(
                    "/World/envs/env_*/Robot0/(left_foot_link|right_foot_link)", filter_patterns=ground,
                    max_contact_data_count=32 * env.num_envs)
                if sim.feet_view.sensor_count != 2 * env.num_envs:
                    raise RuntimeError("Expected two foot contact sensors per court")
        if args.sidestep_velocity:
            if not args.move_stage or args.booster_walk or args.ball_stage:
                raise ValueError("Sidesteps require no-ball movement ")
            from train_wholebody_move import run

            run(env, args, ground, write_json, has_fallen)
            return
        checks = {}
        eval_seed = args.evaluation_seed
        if args.screen_poses:
            screen(env, eval_seed)
            return
        if args.search_lateral_steps or args.check_trajectory:
            search_lateral_steps(env)
            return
        if args.booster_walk:
            write_json("walk-config.json", {"model": str(args.booster_walk), "seed": args.seed,
                                           "evaluation_seed": eval_seed, "courts": args.courts,
                                           "physics_dt": sim.physics_dt, "control_dt": sim.step_dt,
                                           "ball_stage": args.ball_stage, "long_ball_feed": args.long_ball_feed,
                                           "planar_stage": args.planar_stage, "spawn_height_m": args.walk_spawn_height,
                                           "lateral_range_m": [args.lateral_min, args.lateral_max],
                                           "position_gain": args.walk_position_gain, "velocity_damping": args.walk_velocity_damping,
                                           "torque_match": args.walk_torque_match, "side_phase": args.walk_side_phase})
            result = {"nominal": evaluate(env, None, eval_seed, False),
                      "perturbed": evaluate(env, None, eval_seed, True)}
            write_json("evaluation.json", result)
            print("BOOSTER_EVAL", {name: {k: v for k, v in data.items() if k != "episodes"}
                                   for name, data in result.items()}, flush=True)
            return
        if args.skip_baseline or args.benchmark_footwork:
            print("SKIP_BASELINE fixed validated pose", env.pose_name, flush=True)
        elif args.reuse_baseline:
            saved = json.loads((args.output / "baseline.json").read_text())
            if saved.get("racket_floor_check") != "collision_box_2mm_at_physics_rate":
                raise ValueError("Cached baseline predates the racket-to-floor check")
            checks = saved["zero_action"]
            if set(checks) != set(env.poses) or any(
                result["trials"] != env.num_envs or result["seed"] != eval_seed
                for pose in checks.values() for result in pose.values()
            ):
                raise ValueError("Cached baseline does not match the requested courts and seed")
        else:
            for name in env.poses:
                env.pose_name = name
                checks[name] = {"nominal": evaluate(env, None, eval_seed, False),
                                "perturbed": evaluate(env, None, eval_seed, True)}
                print("BASELINE_POSE_COMPLETE", name, flush=True)
        def baseline_score(name):
            sample = checks[name]["perturbed"]
            if args.paper_footwork:
                return sample["settled_waypoints"], sample["survived_full_episode"]
            return sample["survived_3s_with_drift_le_10cm"], sample["survived_3s"], sample["mean_duration_s"], -sample["mean_peak_drift_m"]
        if checks:
            env.pose_name = max(env.poses, key=baseline_score)
            write_json("baseline.json", {"selected_pose": env.pose_name, "zero_action": checks,
                                         "racket_floor_check": "collision_box_2mm_at_physics_rate"})
            print("BASELINE", env.pose_name, {name: baseline_score(name) for name in checks}, flush=True)
        if args.updates == 0 and not args.evaluate_checkpoint:
            return
        cfg_runner = RslRlOnPolicyRunnerCfg(
            num_steps_per_env=24, max_iterations=args.updates, save_interval=10, seed=args.seed,
            device=env.device, experiment_name="receive_stage1_move" if args.move_stage else "receive_stage1_stand",
            logger="tensorboard",
            obs_groups={"policy": ["policy"], "critic": ["policy"]},
            policy=RslRlPpoActorCriticCfg(init_noise_std=args.noise_std, noise_std_type="log",
                                        actor_obs_normalization=True, critic_obs_normalization=True,
                                        actor_hidden_dims=[128, 128], critic_hidden_dims=[128, 128], activation="elu"),
            algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1., use_clipped_value_loss=True, clip_param=.2,
                                         entropy_coef=.001, num_learning_epochs=4, num_mini_batches=4,
                                         learning_rate=3e-4, schedule="adaptive", gamma=.99, lam=.95,
                                         desired_kl=.01, max_grad_norm=1.),
        ).to_dict()
        write_json("config.json", {"selected_pose": env.pose_name, "low_pose_file": str(args.low_pose),
                                   "seed": args.seed, "evaluation_seed": eval_seed, "courts": args.courts,
                                   "obs_dim": env.get_observations()["policy"].shape[1],
                                   "joint_names": env.robot.joint_names, "action_center_rad": env.poses[env.pose_name][0].tolist(),
                                   "action_scale_rad": env.action_scale.tolist(), "physics_dt": sim.physics_dt,
                                   "control_dt": sim.step_dt, "episode_s": env.max_episode_length * sim.step_dt, "runner": cfg_runner,
                                   "paper_footwork": dict(targets=footwork_targets, target_interval_s=footwork_interval,
                                                          target_radius_m=footwork_radius,
                                                          initial_distance_m=[args.footwork_target_min, args.footwork_target_max],
                                                          learn_steps=args.learn_steps,
                                                          contact_threshold_n=5.,
                                                          approach_reward="signed_progress" if args.footwork_progress else "proximity",
                                                          progress_weight=args.footwork_progress_weight if args.footwork_progress else None) if args.paper_footwork else None,
                                   "racket_floor_failure_clearance_m": .002,
                                   "movement": dict(axis="xy" if args.planar_stage or args.ball_stage else "y",
                                                    target_offset_range_m=[args.lateral_min, args.lateral_max], position_tolerance_m=.075,
                                                    fore_aft_range_m=args.fore_aft_range,
                                                    speed_tolerance_ms=.15, hold_seconds=.20, nonfoot_force_limit_n=2.,
                                                    settle_weight=args.settle_weight, hip_ankle_feedback=env.feedback.tolist(),
                                                    leg_action_alpha=args.leg_action_alpha,
                                                    velocity_guidance_weight=args.velocity_guidance_weight,
                                                    post_intercept_stop_weight=args.post_intercept_stop_weight,
                                                    ball_stage=args.ball_stage, long_ball_feed=args.long_ball_feed,
                                                    intercept_height_m=env.intercept_height,
                                                    racket_reach_xy_m=env.racket_reach_xy.tolist()) if args.move_stage else None,
                                   "resume_checkpoint": str(args.resume_checkpoint) if args.resume_checkpoint else None,
                                   "resume_optimizer": args.resume_optimizer,
                                   "trajectory_prior": str(args.trajectory_prior) if args.trajectory_prior else None,
                                   "prior_residual_scale": args.prior_residual_scale if args.trajectory_prior else None,
                                   "tempo_match_eta": args.tempo_match_eta,
                                   "mirror_lateral": args.mirror_lateral,
                                   "zero_output": args.zero_output, "pose_source": str(args.pose_json) if args.pose_json else None})
        env.perturb = True
        env.reset(args.seed)
        print("PPO_START", args.updates, flush=True)
        runner = OnPolicyRunner(env, cfg_runner, log_dir=str(args.output / "ppo"), device=env.device)
        if args.resume_checkpoint:
            runner.load(str(args.resume_checkpoint), load_optimizer=args.resume_optimizer, map_location=env.device)
            with torch.no_grad():
                if args.resume_optimizer:
                    runner.current_learning_iteration += 1
                else:
                    runner.alg.policy.log_std.fill_(float(np.log(args.noise_std)))
                if args.ball_stage and not args.evaluate_checkpoint:
                    for normalizer in (runner.alg.policy.actor_obs_normalizer, runner.alg.policy.critic_obs_normalizer):
                        inactive = normalizer._var[..., -1] < .0001
                        normalizer._var[..., -1] = torch.where(inactive, 1., normalizer._var[..., -1])
                        normalizer._std[..., -1] = torch.where(inactive, 1., normalizer._std[..., -1])
        elif args.zero_output:
            output_layer = [layer for layer in runner.alg.policy.actor.modules() if isinstance(layer, torch.nn.Linear)][-1]
            with torch.no_grad():
                output_layer.weight.zero_()
                output_layer.bias.zero_()
        if not args.evaluate_checkpoint:
            runner.learn(num_learning_iterations=args.updates)
        if args.benchmark_footwork:
            return
        policy = runner.get_inference_policy(device=env.device)
        if args.record_footwork_trace:
            result = {"perturbed": evaluate(env, policy, eval_seed, True, True)}
        else:
            result = {"nominal": evaluate(env, policy, eval_seed, False),
                      "perturbed": evaluate(env, policy, eval_seed, True, args.record_ball_trace)}
        write_json("evaluation.json", result)
        print("DETERMINISTIC_EVAL", {name: {k: v for k, v in data.items() if k != "episodes"}
                                     for name, data in result.items()}, flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    options = parser.parse_args()
    if options.courts is None:
        sidestep_training = options.sidestep_velocity and not (options.sidestep_smoke or options.evaluate_checkpoint)
        options.courts = 2048 if sidestep_training else 32
    app = AppLauncher(options).app
    try:
        main(options)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()
