"""Train a shared 8330 policy on both sides of the official badminton court."""

import argparse
import importlib.util
import json
from math import expm1
from pathlib import Path
import sys


def exponential_error_fraction(normalized_distance):
    """Convert a nonnegative distance to an increasing cost fraction capped at one."""
    return normalized_distance.clamp_max(1.).expm1() / expm1(1.)


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original 8330 run directory")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume-optimizer", action="store_true", help="Restore optimizer when continuing PPO")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--courts", type=int, default=32)
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--rally-seconds", type=float, default=12.0)
    parser.add_argument("--legal-hit-reward", type=float, default=3.0)
    parser.add_argument("--over-net-reward", type=float, default=2.0)
    parser.add_argument("--in-court-reward", type=float, default=1.0)
    parser.add_argument("--net-height-reward-weight", type=float, default=3.0)
    parser.add_argument("--receive-zone-reward-weight", type=float, default=5.0)
    parser.add_argument("--net-height-target-m", type=float, default=2.35)
    parser.add_argument("--net-height-width-m", type=float, default=.35)
    parser.add_argument("--reference-pose-weight", type=float,
                        help="Override the source run's reference pose reward weight")
    parser.add_argument("--foot-movement-weight", type=float, default=0.0,
                        help="Penalty per second for each foot that moves away from its starting position")
    parser.add_argument("--foot-horizontal-scale-m", type=float, default=.08,
                        help="Horizontal displacement scale for the foot movement penalty")
    parser.add_argument("--root-movement-weight", type=float, default=0.,
                        help="Per-second cost per 10 cm of horizontal root displacement past 5 cm")
    parser.add_argument("--player-reset", choices=("submission", "official-default"), default="submission",
                        help="Use the 8330 submission reset on both sides or the default play example reset")
    parser.add_argument("--eval-rallies", type=int, default=0, help="Deterministic full rallies before PPO")
    parser.add_argument("--video-rallies", type=int, default=0, help="Record deterministic rallies on one court")
    parser.add_argument("--export-policy", type=Path,
                        help="Export the loaded checkpoint as an official 123-to-23 TorchScript policy")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not 0 <= args.net_height_reward_weight < float("inf") or not 0 < args.net_height_width_m < float("inf"):
        parser.error("Expected a finite nonnegative net-height weight and positive width")
    if not 0 <= args.receive_zone_reward_weight < float("inf"):
        parser.error("Expected a finite nonnegative receive-zone weight")
    if not 0 < args.net_height_target_m < float("inf"):
        parser.error("Expected a finite positive net-height target")
    if args.foot_movement_weight < 0:
        parser.error("Foot movement weight must be nonnegative")
    if not 0 <= args.root_movement_weight < float("inf"):
        parser.error("Root movement weight must be finite and nonnegative")
    if not 0. < args.foot_horizontal_scale_m < float("inf"):
        parser.error("Foot horizontal scale must be finite and positive")
    if args.courts < 1 or args.updates < 0 or args.rally_seconds < .02 or args.eval_rallies < 0:
        parser.error("Expected positive courts and rally duration and nonnegative updates/eval rallies")
    if args.video_rallies:
        if args.video_rallies < 1 or args.courts != 1 or args.updates or args.eval_rallies:
            parser.error("Video requires one court, no updates and no separate evaluation")
        args.enable_cameras = True
    app = AppLauncher(args).app
    run(args)
    app.close()


def run(args):
    import torch
    from badmintonlab_game.assets.court import crossed_net, is_out_of_bounds
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env import DualAgentBadmintonEnv
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import DualAgentBadmintonEnvCfg
    from isaaclab.managers import EventTermCfg
    from isaaclab.utils.math import quat_apply
    from mixed_receive_rewards import predict_unopposed_landing
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    source = json.loads((args.source / "run.json").read_text())
    weights = source["rewards"]
    if args.reference_pose_weight is not None:
        weights = {**weights, "reference_pose_weight": args.reference_pose_weight}
    zone_weight = args.receive_zone_reward_weight
    zone_height = float(source["anchor_sweet_xyz"][2])
    zone_widths = (.30, .22)
    acceleration_threshold = 60.
    acceleration_weight = .15
    foot_tolerance = .015
    foot_horizontal_scale = args.foot_horizontal_scale_m
    foot_lift_scale = .05
    root_tolerance = .05
    root_horizontal_scale = .10
    spec = importlib.util.spec_from_file_location("coop_8330_player0_cfg", Path(__file__).resolve().parents[1] / "common/player_cfg.py")
    player = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = player
    spec.loader.exec_module(player)
    cfg = DualAgentBadmintonEnvCfg()
    drop = cfg.events.reset_shuttle_pose.params["canonical_position"]
    zone_center = tuple(drop[i] - player.REFERENCE["start_position"][0][i] for i in range(2))

    class RallyCourt(DualAgentBadmintonEnv):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.age = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.max_steps = round(args.rally_seconds / self.step_dt)
            self.hit_counts = torch.zeros((self.num_envs, 2), dtype=torch.long, device=self.device)
            self.step_hits = torch.zeros_like(self.hit_counts)
            self.step_crossings = torch.zeros_like(self.age)
            self.shot_crossed = torch.zeros_like(self.age, dtype=torch.bool)
            self.in_court = torch.zeros_like(self.shot_crossed)
            self.fell = torch.zeros_like(self.hit_counts, dtype=torch.bool)
            self.fell_in_rally = torch.zeros_like(self.fell)
            self.timed_out = torch.zeros_like(self.shot_crossed)
            self.crossing_hitter = torch.full_like(self.age, -1)
            self.crossing_position = self.scene.env_origins.clone()
            self.crossing_velocity = torch.zeros_like(self.crossing_position)
            self.crossing_receiver_xy = torch.zeros_like(self.crossing_position[:, :2])
            self.crossing_receiver_heading = torch.zeros_like(self.crossing_receiver_xy)
            self.robots = [self.scene[f"robot_{side}"] for side in range(2)]
            if args.root_movement_weight:
                self.start_root_xy = self.crossing_position.new_zeros((self.num_envs, 2, 2))
            if args.foot_movement_weight:
                self.foot_ids = [
                    [robot.body_names.index(name) for name in ("left_foot_link", "right_foot_link")]
                    for robot in self.robots
                ]
                self.sole_offset = self.crossing_position.new_tensor([.0101079, 0., -.0432508])
                self.start_feet = self.age.new_zeros((self.num_envs, 2, 2, 3), dtype=torch.float)
            self.forward_local = torch.zeros_like(self.crossing_position)
            self.forward_local[:, 0] = 1.
            self.zone_center = self.crossing_position.new_tensor(zone_center)
            self.zone_widths = self.crossing_position.new_tensor(zone_widths)
            self.zone_pass = torch.zeros_like(self.shot_crossed)
            self.record_details = bool(args.eval_rallies or args.video_rallies)
            self.track_crossing_height = self.record_details or bool(args.net_height_reward_weight)
            if self.track_crossing_height:
                self.step_net_height_sum = torch.zeros_like(self.age, dtype=torch.float)
            if args.net_height_reward_weight:
                self.step_net_height_reward = torch.zeros_like(self.step_net_height_sum)
            if self.record_details:
                self.rally_net_heights = self.step_net_height_sum.new_zeros((self.num_envs, 32))
                self.sweet_ids = [robot.body_names.index("racket_sweet_spot") for robot in self.robots]
                self.first_crossed = torch.zeros_like(self.shot_crossed)
                self.first_closest = torch.full_like(self.age, float("inf"), dtype=torch.float)
                self.first_low_ball = torch.full_like(self.crossing_position, float("nan"))
                self.first_low_height = torch.zeros_like(self.shot_crossed)

        def reset(self, **kwargs):
            self.age.zero_()
            self.hit_counts.zero_()
            self.shot_crossed.zero_()
            return super().reset(**kwargs)

        def step(self, actions):
            if args.root_movement_weight:
                self.start_root_xy.copy_(torch.where(
                    (self.age == 0)[:, None, None], self.root_positions_xy(), self.start_root_xy,
                ))
            if args.foot_movement_weight:
                self.start_feet.copy_(torch.where(
                    (self.age == 0)[:, None, None, None], self.foot_positions(), self.start_feet,
                ))
            self.age += 1
            self.step_hits.zero_()
            self.step_crossings.zero_()
            if self.track_crossing_height:
                self.step_net_height_sum.zero_()
            if args.net_height_reward_weight:
                self.step_net_height_reward.zero_()
            self.in_court.zero_()
            self.timed_out.zero_()
            self.fell.zero_()
            self.crossing_hitter.fill_(-1)
            self.end_joints = None
            return super().step(actions)

        def _update_hits(self):
            previous_hits = self.just_hit.clone()
            self.just_hit.zero_()
            super()._update_hits()
            self.step_hits += self.just_hit
            self.hit_counts += self.just_hit
            self.shot_crossed &= ~self.just_hit.any(1)
            self.just_hit |= previous_hits

        def _update_rally_result(self):
            active = ~self.rally_resolved
            super()._update_rally_result()
            local = self.curr_shuttle_pos_w - self.scene.env_origins
            previous = self.prev_shuttle_pos_w - self.scene.env_origins
            half = (local[:, 0] >= self.cfg.court.net_x).long()
            opposite_half = (self.last_hitter >= 0) & (half != self.last_hitter)
            crossed = active & ~self.rally_resolved & opposite_half & ~self.shot_crossed
            crossed &= crossed_net(previous, local, self.cfg.court)
            self.shot_crossed |= crossed
            self.step_crossings += crossed
            if self.track_crossing_height:
                delta_x = local[:, 0] - previous[:, 0]
                safe_dx = torch.where(delta_x.abs() > 1e-8, delta_x, 1.)
                fraction = ((self.cfg.court.net_x - previous[:, 0]) / safe_dx).clamp(0., 1.)
                height = torch.lerp(previous[:, 2], local[:, 2], fraction)
                self.step_net_height_sum += torch.where(crossed, height, 0.)
                if args.net_height_reward_weight:
                    error = (height - args.net_height_target_m).abs() / args.net_height_width_m
                    self.step_net_height_reward += torch.where(
                        crossed, -args.net_height_reward_weight * exponential_error_fraction(error), 0.,
                    )
                if self.record_details:
                    shot = self.hit_counts.sum(dim=1, keepdim=True) - 1
                    record_height = crossed[:, None] & (shot < self.rally_net_heights.shape[1])
                    index = shot.clamp(0, self.rally_net_heights.shape[1] - 1)
                    old_height = self.rally_net_heights.gather(1, index)
                    self.rally_net_heights.scatter_(1, index, torch.where(record_height, height[:, None], old_height))
            first_crossing = crossed & (self.crossing_hitter < 0)
            receiver = torch.where(
                (self.last_hitter == 0)[:, None],
                self.robots[1].data.root_pos_w[:, :2], self.robots[0].data.root_pos_w[:, :2],
            ) - self.scene.env_origins[:, :2]
            self.crossing_hitter.copy_(torch.where(first_crossing, self.last_hitter, self.crossing_hitter))
            self.crossing_position.copy_(torch.where(first_crossing[:, None], local, self.crossing_position))
            self.crossing_velocity.copy_(torch.where(
                first_crossing[:, None], self._shuttle.data.root_lin_vel_w, self.crossing_velocity,
            ))
            self.crossing_receiver_xy.copy_(torch.where(
                first_crossing[:, None], receiver, self.crossing_receiver_xy,
            ))
            receiver_quat = torch.where(
                (self.last_hitter == 0)[:, None],
                self.robots[1].data.root_quat_w, self.robots[0].data.root_quat_w,
            )
            heading = quat_apply(receiver_quat, self.forward_local)[:, :2]
            heading = heading / heading.norm(dim=1, keepdim=True).clamp_min(1e-6)
            self.crossing_receiver_heading.copy_(torch.where(
                first_crossing[:, None], heading, self.crossing_receiver_heading,
            ))
            self.in_court |= active & opposite_half & self.shot_crossed & self.shuttle_landed
            self.in_court &= ~is_out_of_bounds(local, self.cfg.court) | ~active
            if self.record_details:
                first_shot = self.hit_counts.sum(1) == 1
                self.first_crossed |= crossed & first_shot
                receiving = active & first_shot & self.first_crossed & opposite_half
                distance = torch.stack([
                    (robot.data.body_link_pos_w[:, body] - self.curr_shuttle_pos_w).norm(dim=1)
                    for robot, body in zip(self.robots, self.sweet_ids)
                ], dim=1).gather(1, self.next_hitter[:, None]).squeeze(1)
                self.first_closest.copy_(torch.where(
                    receiving, torch.minimum(self.first_closest, distance), self.first_closest,
                ))
                at_height = receiving & ~self.first_low_height & (local[:, 2] <= .55)
                low_offset = (local - torch.cat((receiver, torch.zeros_like(receiver[:, :1])), dim=1))
                self.first_low_ball.copy_(torch.where(at_height[:, None], low_offset, self.first_low_ball))
                self.first_low_height |= at_height

            if self._sim_step_counter % self.cfg.decimation == 0:
                self.end_joints = self.joint_state()
                if args.root_movement_weight:
                    self.end_root_xy = self.root_positions_xy()
                if args.foot_movement_weight:
                    self.end_feet = self.foot_positions()
                for side, robot in enumerate(self.robots):
                    z = robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
                    fallen = (z < .39) | (robot.data.projected_gravity_b[:, 2] > -.6)
                    self.fell[:, side] = fallen & ~self.fell_in_rally[:, side]
                    self.fell_in_rally[:, side] |= fallen
                self.upright = ~self.fell_in_rally
                self.timed_out.copy_(~self.rally_resolved & (self.age >= self.max_steps))
                self.rally_resolved |= self.timed_out

        def _reset_idx(self, ids):
            super()._reset_idx(ids)
            if hasattr(self, "age"):
                self.extras["coop_finished_hits"] = self.hit_counts.clone()
                self.extras["coop_finished_age"] = self.age.clone()
                self.age[ids] = 0
                self.hit_counts[ids] = 0
                self.shot_crossed[ids] = False
                self.fell_in_rally[ids] = False
                if self.record_details:
                    self.extras["coop_net_heights"] = self.rally_net_heights.clone()
                    self.rally_net_heights[ids] = 0.
                    self.extras["coop_first_crossed"] = self.first_crossed.clone()
                    self.extras["coop_first_closest"] = self.first_closest.clone()
                    self.extras["coop_first_low_ball"] = self.first_low_ball.clone()
                    self.first_crossed[ids] = False
                    self.first_closest[ids] = float("inf")
                    self.first_low_ball[ids] = float("nan")
                    self.first_low_height[ids] = False

        def joint_state(self):
            return torch.stack([
                torch.stack((robot.data.joint_pos, robot.data.joint_vel), dim=1) for robot in self.robots
            ], dim=1)

        def foot_positions(self):
            positions = []
            for robot, ids in zip(self.robots, self.foot_ids):
                data = robot.data
                quaternions = data.body_link_quat_w[:, ids]
                offsets = self.sole_offset.expand_as(data.body_link_pos_w[:, ids])
                positions.append(data.body_link_pos_w[:, ids] + quat_apply(quaternions, offsets))
            return torch.stack(positions, dim=1)

        def root_positions_xy(self):
            return torch.stack([robot.data.root_pos_w[:, :2] for robot in self.robots], dim=1)

        def receive_zone_reward(self):
            penalty = torch.zeros_like(self.age, dtype=torch.float)
            self.zone_pass.zero_()
            ids = (self.crossing_hitter >= 0).nonzero(as_tuple=True)[0]
            if ids.numel() > 0:
                intercept, reached_height = predict_unopposed_landing(
                    self.crossing_position[ids], self.crossing_velocity[ids],
                    self.cfg.shuttle_drag_k / self.cfg.shuttle_mass, -self.cfg.gravity_z,
                    zone_height,
                )
                on_receiver_half = (intercept[:, 0] >= self.cfg.court.net_x).long() != self.crossing_hitter[ids]
                valid = reached_height & on_receiver_half & ~is_out_of_bounds(intercept, self.cfg.court)
                delta = intercept[:, :2] - self.crossing_receiver_xy[ids]
                heading = self.crossing_receiver_heading[ids]
                left = torch.stack((-heading[:, 1], heading[:, 0]), dim=1)
                relative = torch.stack(((delta * heading).sum(1), (delta * left).sum(1)), dim=1)
                error = ((relative - self.zone_center) / self.zone_widths).norm(dim=1)
                self.zone_pass[ids] = valid & (error <= 1.)
                penalty[ids] = -zone_weight * torch.where(valid, exponential_error_fraction(error), 1.)
            return penalty

    class SharedPolicyEnv:
        def __init__(self, sim):
            self.sim = sim
            self.device = sim.device
            self.num_envs = 2 * sim.num_envs
            self.num_actions = 23
            self.max_episode_length = sim.max_steps
            self.cfg = sim.cfg
            self.action_terms = [sim.action_manager.get_term(f"player_{i}") for i in range(2)]
            legs = tuple(f"{side}_{joint}_" for side in ("Left", "Right") for joint in ("Hip", "Knee", "Ankle"))
            self.clips = []
            self.scales = []
            self.body_masks = []
            self.limb_masks = []
            for robot, term in zip(sim.robots, self.action_terms):
                assert robot.joint_names == term._joint_names
                self.clips.append(torch.tensor([
                    source["leg_action_clip"] if name.startswith(legs) else source["upper_action_clip"]
                    for name in robot.joint_names
                ], device=self.device))
                self.scales.append(player.reference_data(robot)[1])
                self.body_masks.append([
                    i for i, name in enumerate(robot.joint_names)
                    if name.startswith(legs) or name == "Waist"
                ])
                self.limb_masks.append([
                    i for i, name in enumerate(robot.joint_names)
                    if name.startswith(legs + ("Left_Shoulder_", "Right_Shoulder_", "Left_Elbow_", "Right_Elbow_"))
                ])
            self.accumulated_rewards = {}
            self.zone_passes = torch.zeros_like(sim.age)
            self.net_passes = torch.zeros_like(sim.age)
            if sim.track_crossing_height:
                self.net_height_sum = torch.zeros_like(sim.step_net_height_sum)
            if args.foot_movement_weight:
                self.max_foot_slide = torch.zeros_like(sim.age, dtype=torch.float)
                self.max_foot_lift = torch.zeros_like(self.max_foot_slide)
            if args.root_movement_weight:
                self.max_root_displacement = torch.zeros_like(sim.age, dtype=torch.float)

        @staticmethod
        def players_first(value):
            return value.transpose(0, 1).flatten(0, 1)

        @property
        def episode_length_buf(self):
            return sim.age.repeat(2)

        def get_observations(self):
            obs = torch.cat([sim.obs_buf[f"player_{side}"] for side in range(2)])
            assert obs.shape == (self.num_envs, 123)
            return TensorDict({"policy": obs}, batch_size=[self.num_envs])

        def step(self, actions):
            action_by_side = actions.reshape(2, sim.num_envs, self.num_actions)
            raw_actions = []
            joint_before = sim.joint_state()
            references = []
            tilt, low_root = [], []
            dt = sim.step_dt
            for side, (robot, term) in enumerate(zip(sim.robots, self.action_terms)):
                reference = sim.obs_buf[f"player_{side}"][:, 46:69]
                residual = action_by_side[side].clamp(-self.clips[side], self.clips[side])
                target = reference + self.scales[side] * residual
                raw_actions.append((target - term._offset) / term._scale)
                indices = self.body_masks[side]
                error = (robot.data.joint_pos[:, indices] - reference[:, indices]).square().mean(1)
                references.append(dt * weights["reference_pose_weight"] * torch.exp(-error / .04))
                tilt.append(-2.3 * dt * (1. + robot.data.projected_gravity_b[:, 2]))
                height = robot.data.root_pos_w[:, 2] - sim.scene.env_origins[:, 2]
                low_root.append(-3. * dt * (.55 - height).clamp_min(0.))

            _, info = sim.step(torch.cat(raw_actions, dim=1))
            done = info["rally_resolved"]
            dq, dv = (sim.end_joints - joint_before).unbind(dim=2)
            team_hits = sim.step_hits.sum(1)
            zone_reward = sim.receive_zone_reward()
            self.zone_passes += sim.zone_pass
            self.net_passes += sim.step_crossings
            if sim.track_crossing_height:
                self.net_height_sum += sim.step_net_height_sum
            limb_accel = torch.stack([
                dv[:, side, mask].abs() / dt for side, mask in enumerate(self.limb_masks)
            ], dim=1)
            excess_accel = (limb_accel / acceleration_threshold - 1.).clamp_min(0.)
            terms = {
                "cooperative_hit": args.legal_hit_reward * team_hits[:, None].expand(-1, 2),
                "receive_zone": zone_reward[:, None].expand(-1, 2),
                "over_net": args.over_net_reward * sim.step_crossings[:, None].expand(-1, 2),
                "in_court": args.in_court_reward * sim.in_court[:, None].expand(-1, 2),
                "reference_pose": torch.stack(references, dim=1),
                "root_tilt": torch.stack(tilt, dim=1),
                "low_root": torch.stack(low_root, dim=1),
                "fall": -weights["fall_penalty"] * sim.fell,
                "duration_s": dt * weights["post_hit_upright_per_second"] * sim.upright,
                "joint_angle_change": -dt * weights["joint_angle_change_weight"] * (dq / .08).square().mean(2),
                "joint_velocity_change": -dt * weights["joint_velocity_change_weight"] * dv.square().mean(2),
                "excess_limb_acceleration": -dt * acceleration_weight * excess_accel.square().mean(2),
                "serve_fault": -(info["serve_height_fault"] | info["double_hit_fault"]).float()[:, None].expand(-1, 2),
            }
            if args.net_height_reward_weight:
                terms["net_height"] = sim.step_net_height_reward[:, None].expand(-1, 2)
            if args.root_movement_weight:
                displacement = (sim.end_root_xy - sim.start_root_xy).norm(dim=-1)
                excess = (displacement - root_tolerance).clamp_min(0.) / root_horizontal_scale
                terms["root_movement"] = -dt * args.root_movement_weight * excess * sim.upright
                self.max_root_displacement.copy_(torch.maximum(
                    self.max_root_displacement, (displacement * sim.upright).amax(dim=1),
                ))
            if args.foot_movement_weight:
                offset = sim.end_feet - sim.start_feet
                sliding = offset[..., :2].norm(dim=-1)
                lifting = offset[..., 2].clamp_min(0.)
                slide_cost = (sliding - foot_tolerance).clamp_min(0.) / foot_horizontal_scale
                lift_cost = (lifting - foot_tolerance).clamp_min(0.) / foot_lift_scale
                terms["foot_movement"] = -dt * args.foot_movement_weight * (
                    slide_cost + lift_cost
                ).sum(dim=-1) * sim.upright
                self.max_foot_slide.copy_(torch.maximum(
                    self.max_foot_slide, (sliding * sim.upright[..., None]).amax(dim=(1, 2)),
                ))
                self.max_foot_lift.copy_(torch.maximum(
                    self.max_foot_lift, (lifting * sim.upright[..., None]).amax(dim=(1, 2)),
                ))
            rewards = torch.stack(tuple(terms.values())).sum(0)
            extras = {"time_outs": sim.timed_out.repeat(2)}
            for name, value in terms.items():
                if name not in self.accumulated_rewards:
                    self.accumulated_rewards[name] = torch.zeros_like(value)
                self.accumulated_rewards[name] += value
            if done.any():
                hits = info["coop_finished_hits"][done]
                length = hits.sum(1)
                logs = {
                    "Rally/length": length.float(),
                    "Rally/returns": (length - 1).clamp_min(0).float(),
                    "Rally/at_least_3_hits": (length >= 3).float(),
                    "Rally/player_0_hits": hits[:, 0].float(),
                    "Rally/player_1_hits": hits[:, 1].float(),
                    "Rally/duration_s": info["coop_finished_age"][done] * dt,
                    "Rally/fell": (~sim.upright[done]).any(1).float(),
                    "Rally/receive_zone_fraction": (self.zone_passes[done] / self.net_passes[done].clamp_min(1)),
                }
                self.zone_passes[done] = 0
                if sim.track_crossing_height:
                    crossed = done & (self.net_passes > 0)
                    if crossed.any():
                        logs["Rally/mean_net_height_m"] = self.net_height_sum[crossed] / self.net_passes[crossed]
                    self.net_height_sum[done] = 0.
                self.net_passes[done] = 0
                if args.foot_movement_weight:
                    logs["Rally/max_foot_slide_m"] = self.max_foot_slide[done]
                    logs["Rally/max_foot_lift_m"] = self.max_foot_lift[done]
                    self.max_foot_slide[done] = 0.
                    self.max_foot_lift[done] = 0.
                if args.root_movement_weight:
                    logs["Rally/max_root_displacement_m"] = self.max_root_displacement[done]
                    self.max_root_displacement[done] = 0.
                for name, total in self.accumulated_rewards.items():
                    logs[f"Reward/{name}"] = total[done].mean(1)
                    total[done] = 0.
                logs["Reward/total"] = torch.stack([logs[f"Reward/{name}"] for name in terms]).sum(0)
                extras["log"] = logs
                if sim.record_details:
                    extras["rally_details"] = {
                        "legal_hits": hits,
                        "first_serve_over": info["coop_first_crossed"][done],
                        "receiver_closest_m": info["coop_first_closest"][done],
                        "ball_at_055_relative_to_receiver_xy_m": info["coop_first_low_ball"][done, :2],
                        "fell": (~sim.upright[done]).any(1),
                        "terminal_in_court": sim.in_court[done],
                        "double_hit_fault": info["double_hit_fault"][done],
                        "height_fault": info["serve_height_fault"][done],
                        "net_heights_by_shot_m": info["coop_net_heights"][done],
                    }
                    if args.net_height_reward_weight:
                        extras["rally_details"]["net_height_reward"] = logs["Reward/net_height"]
                    if args.root_movement_weight:
                        extras["rally_details"].update({
                            "max_root_displacement_m": logs["Rally/max_root_displacement_m"],
                            "root_movement_reward": logs["Reward/root_movement"],
                        })
                    if args.foot_movement_weight:
                        extras["rally_details"].update({
                            "max_foot_slide_m": logs["Rally/max_foot_slide_m"],
                            "max_foot_lift_m": logs["Rally/max_foot_lift_m"],
                            "foot_movement_reward": logs["Reward/foot_movement"],
                        })
            return self.get_observations(), self.players_first(rewards), done.repeat(2), extras

    cfg.scene.num_envs = args.courts
    cfg.sim.device = args.device
    cfg.seed = args.seed
    if args.video_rallies:
        cfg.viewer.eye = (4., -10., 4.1)
        cfg.viewer.lookat = (0., 0., .85)
        cfg.viewer.resolution = (960, 540)
        cfg.sim.render.antialiasing_mode = "DLAA"
        cfg.sim.render.enable_shadows = True
    for side in range(2):
        name = f"player_{side}"
        observations = player.ObsCfg()
        observations.rally.params.update(side=side, include_opponent_xy=True, continuous_residual=True)
        setattr(cfg.observations, name, observations)
        if args.player_reset == "submission":
            setattr(cfg.events, f"reset_{name}_root", None)
            setattr(cfg.events, f"reset_{name}_joints", None)
            setattr(cfg.events, f"reset_{name}_serve",
                    EventTermCfg(func=player.reset_serve_robot, mode="reset", params={"side": side}))

    sim = RallyCourt(cfg)
    sim.reset(seed=args.seed)
    if args.player_reset == "submission":
        with torch.no_grad():
            for side, robot in enumerate(sim.robots):
                root = robot.data.root_pos_w - sim.scene.env_origins
                q, _ = player.reference_data(robot)
                torch.testing.assert_close(
                    root, root.new_tensor(player.REFERENCE["start_position"][side]).expand_as(root),
                    atol=5e-5, rtol=0.,
                )
                torch.testing.assert_close(robot.data.joint_pos, q[0].expand_as(robot.data.joint_pos),
                                           atol=5e-5, rtol=0.)
            print("Verified both submission reset positions and joint poses in all courts.", flush=True)
    env = SharedPolicyEnv(sim)
    args.output.mkdir(parents=True, exist_ok=True)
    runner_cfg = source["runner"]
    runner_cfg.update(seed=args.seed, device=env.device, save_interval=10, experiment_name="cooperative_rally")
    summary = {
        "checkpoint": str(args.checkpoint), "source": str(args.source), "seed": args.seed,
        "courts": args.courts, "player_samples_per_step": env.num_envs, "updates": args.updates,
        "rally_seconds": args.rally_seconds, "step_dt": sim.step_dt, "physics_dt": sim.physics_dt,
        "obs_dim": 123, "action_dim": env.num_actions, "cooperative_hit_reward": args.legal_hit_reward,
        "over_net_reward": args.over_net_reward, "in_court_reward": args.in_court_reward,
        "net_height": {"weight": args.net_height_reward_weight, "target_m": args.net_height_target_m,
                       "width_m": args.net_height_width_m, "penalty": "capped_exponential"},
        "receive_zone": {"weight": zone_weight, "height_m": zone_height, "penalty": "capped_exponential",
                         "center_forward_left_m": zone_center, "widths_m": zone_widths},
        "excess_limb_acceleration": {"threshold_rad_s2": acceleration_threshold, "weight": acceleration_weight},
        "foot_movement": {"weight": args.foot_movement_weight, "tolerance_m": foot_tolerance,
                          "horizontal_scale_m": foot_horizontal_scale, "lift_scale_m": foot_lift_scale},
        "root_movement": {"weight": args.root_movement_weight, "tolerance_m": root_tolerance,
                          "horizontal_scale_m": root_horizontal_scale},
        "player_reset": args.player_reset,
        "reset_events": sim.event_manager.active_terms["reset"],
        "official_shuttle_drop": cfg.events.reset_shuttle_pose.params["canonical_position"],
        "new_optimizer": not args.resume_optimizer, "base_rewards": weights, "runner": runner_cfg,
    }
    (args.output / "config.json").write_text(json.dumps(summary, indent=2) + "\n")
    runner = OnPolicyRunner(env, runner_cfg, str(args.output / "ppo"), device=env.device)
    runner.load(str(args.checkpoint), load_optimizer=args.resume_optimizer, map_location=env.device)
    if args.export_policy:
        from copy import deepcopy
        from match_3999_5850 import MatchPolicy

        inference = runner.get_inference_policy()
        saved_policy = runner.alg.policy
        offsets = [term._offset for term in env.action_terms]
        action_scales = [term._scale for term in env.action_terms]
        for values in (env.clips, env.scales, offsets, action_scales):
            torch.testing.assert_close(values[0], values[1])
        export = MatchPolicy(deepcopy(saved_policy.actor), deepcopy(saved_policy.actor_obs_normalizer),
                             env.scales[0], env.clips[0], offsets[0], action_scales[0]).cpu().eval()
        example = env.get_observations()["policy"]
        probe_generator = torch.Generator(device=example.device).manual_seed(4141)
        probes = torch.cat((example, torch.randn((32, 123), device=example.device, generator=probe_generator)))
        with torch.inference_mode():
            normalized_input = TensorDict({"policy": probes}, batch_size=[len(probes)])
            residual = inference(normalized_input).clamp(-env.clips[0], env.clips[0])
            expected = (probes[:, 46:69] + env.scales[0] * residual - offsets[0]) / action_scales[0]
            compiled = torch.jit.freeze(torch.jit.trace(export, probes.cpu()))
            assert expected.shape == (len(probes), 23) and torch.isfinite(expected).all()
            torch.testing.assert_close(compiled(probes.cpu()), expected.cpu())
            torch.testing.assert_close(compiled(probes[:1].cpu()), expected[:1].cpu())
            args.export_policy.parent.mkdir(parents=True, exist_ok=True)
            compiled.save(str(args.export_policy))
        print(f"OFFICIAL_POLICY_EXPORT_OK {args.export_policy} {len(probes)} parity probes", flush=True)
    if args.video_rallies:
        from record_cooperative_rally import record

        record(env, runner.get_inference_policy(), args, rally_details)
    if args.eval_rallies:
        policy = runner.get_inference_policy()
        lengths = []
        details = []
        with torch.no_grad():
            obs = env.get_observations()
            for _ in range(sim.max_steps * (1 + args.eval_rallies // args.courts)):
                actions = policy(obs)
                obs, rewards, _, extras = env.step(actions)
                assert torch.isfinite(actions).all() and torch.isfinite(rewards).all()
                if "log" in extras:
                    logs = extras["log"]
                    torch.testing.assert_close(logs["Reward/cooperative_hit"],
                                               args.legal_hit_reward * logs["Rally/length"])
                    lengths.extend(logs["Rally/length"].int().tolist())
                    details.extend(rally_details(extras))
                    if len(lengths) >= args.eval_rallies:
                        break
        assert len(lengths) >= args.eval_rallies
        (args.output / "initial-evaluation.json").write_text(json.dumps({
            "seed": args.seed, "deterministic": True, "lengths": lengths[:args.eval_rallies],
            "rallies": details[:args.eval_rallies],
        }, indent=2) + "\n")
        if args.updates:
            sim.reset(seed=args.seed)
            env.accumulated_rewards.clear()
            env.zone_passes.zero_()
            env.net_passes.zero_()
            if sim.track_crossing_height:
                env.net_height_sum.zero_()
            if args.foot_movement_weight:
                env.max_foot_slide.zero_()
                env.max_foot_lift.zero_()
            if args.root_movement_weight:
                env.max_root_displacement.zero_()
    if args.updates:
        runner.current_learning_iteration += 1
        runner.learn(num_learning_iterations=args.updates)
    sim.close()
    (args.output / "complete").touch()


def rally_details(extras):
    tensor_columns = extras["rally_details"]
    columns = {}
    for name, values in tensor_columns.items():
        finite = values.isfinite()
        columns[name] = [value if row_finite else None for value, row_finite in zip(
            values.tolist(), finite.reshape(len(values), -1).all(dim=1).tolist(),
        )]
    rows = [dict(zip(columns, row)) for row in zip(*columns.values())]
    for row in rows:
        row["net_heights_by_shot_m"] = [
            height if height > 0. else None
            for height in row["net_heights_by_shot_m"][:sum(row["legal_hits"])]
        ]
    return rows


if __name__ == "__main__":
    main()
