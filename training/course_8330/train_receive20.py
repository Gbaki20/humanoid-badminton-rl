"""Train a fixed-stance return against simulated incoming shots."""

import argparse
from copy import deepcopy
import importlib.util
from itertools import product
import json
from math import isfinite
from pathlib import Path
import sys

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reference", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--courts", type=int, default=64)
parser.add_argument("--updates", type=int, default=300)
parser.add_argument("--seed", type=int, default=41)
parser.add_argument("--resume", type=Path, help="Load policy and critic, then train with a new optimizer")
parser.add_argument("--player-cfg", type=Path, help="Use the deployed rally observation adapter")
parser.add_argument("--reward-config", type=Path, help="Reuse the reward parameters of an earlier receive run")
parser.add_argument("--upper-clip", type=float, default=1., help="Raw action clip for joints outside the legs")
parser.add_argument("--leg-clip", type=float, default=1., help="Raw action clip for leg joints")
parser.add_argument("--recovery-seconds", type=float, default=1., help="Standing window after each legal hit")
parser.add_argument("--benchmark", action="store_true", help="Run PPO without evaluation passes")
parser.add_argument("--mixed-rally", action="store_true", help="Mix vertical serves with incoming returns")
parser.add_argument("--official-serve-layout", action="store_true",
                    help="Align opening drop and serving robot with the official play reset")
parser.add_argument("--multi-feed", action="store_true", help="Continue successful shots for up to five feeds per episode")
parser.add_argument("--expanded-feed-probability", type=float, default=0.,
                    help="Conditional probability of drawing a receive from the expanded feed bank")
parser.add_argument("--receive-spawn-radius", type=float, default=0.,
                    help="Randomize the receiving robot around the official serve start and condition the feed on it")
parser.add_argument("--receive-target-jitter", type=float, default=.30,
                    help="Regular receive offset in meters: legacy per-axis jitter up to .35, otherwise radial limit up to 2")
parser.add_argument("--receive-outlier-probability", type=float, default=.08,
                    help="Fraction of spatially out-of-reach receiving targets")
parser.add_argument("--receive-prefer-long-flight", action="store_true",
                    help="Prefer 1.5–2 seconds of flight on targets at least 1 m away")
parser.add_argument("--receive-preview-clips", type=int, default=0,
                    help="Record a diverse set of opening receives instead of full sequences")
parser.add_argument("--continuous-residual", action="store_true", help="Apply policy residuals during the ready pose too")
parser.add_argument("--continue-mixed", action="store_true", help="Restore a 123-feature mixed PPO checkpoint, including its optimizer")
parser.add_argument("--legacy-approach-clock", action="store_true", help="Keep the previous approach reward timing for a weights-only comparison")
parser.add_argument("--check-mixed-config", action="store_true", help="Verify the mixed setup without PPO updates")
parser.add_argument("--record-mixed-rollout", action="store_true", help="Record mixed-policy replay without PPO updates")
parser.add_argument("--check-residual-clip", action="store_true", help="Measure action saturation without PPO updates")
AppLauncher.add_app_launcher_args(parser)

SERVE_PROBABILITY = .30
OPPONENT_X_RANGE = (1.25, 5.70)
OPPONENT_Y_RANGE = (-2., 2.)
PLACEMENT_WEIGHT = 3.
PLACEMENT_SATURATION_M = 3.
RALLY_CLOCK_INDEX = 113
IDLE_CLOCK = -8.
MAX_FEEDS = 5
SWEET_WINDOW_S = .08
SWEET_DISTANCE_M = .10


def deployed_observations(path, side, include_opponent=False, continuous_residual=False):
    name = f"training_player{side}_cfg"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    observations = module.ObsCfg()
    if include_opponent:
        observations.rally.params["include_opponent_xy"] = True
    if continuous_residual:
        observations.rally.params["continuous_residual"] = True
    return observations


def load_with_opponent_input(runner, checkpoint):
    """Expand a 121-feature checkpoint with two initially inactive inputs."""
    import torch

    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    policy = runner.alg.policy
    destination = policy.state_dict()
    expanded = {}
    for name, value in saved["model_state_dict"].items():
        expected = destination[name]
        if value.shape != expected.shape:
            if not value.ndim or not expected.ndim or value.shape[-1] != 121 or expected.shape[-1] != 123 or value.shape[:-1] != expected.shape[:-1]:
                raise ValueError(f"Unexpected checkpoint shape for {name}: {value.shape}")
            result = expected.clone()
            if name in ("actor.0.weight", "critic.0.weight"):
                result.zero_()
            elif "_obs_normalizer." not in name:
                raise ValueError(f"Cannot expand {name}")
            result[..., :121] = value
            value = result
        expanded[name] = value
    policy.load_state_dict(expanded, strict=True)
    runner.current_learning_iteration = int(saved["iter"]) + 1


def incoming_bank(contact, drag, gravity, dt, wide=False, expanded=False):
    """Work backward from plausible returns and keep feeds that clear the net."""
    import numpy as np

    bank = []
    heights = (contact[2],)
    if expanded:
        grid = ((-1.95, -2.60, -3.45), (-3.55, -4.65, -5.60), (.50, .61, .75),
                (-.24, 0., .24), (-.22, 0., .22), (-.50, 0., .50))
        heights = (.47, contact[2], .66)
    elif wide:
        grid = ((-2.15, -2.60, -3.05), (-4.15, -4.65, -5.10), (.54, .61, .68),
                (-.10, 0., .10), (-.08, 0., .08), (-.22, 0., .22))
    else:
        grid = ((-2.35, -2.60, -2.85), (-4.4, -4.65, -4.9), (.54, .60, .66), (-.018, 0., .018), (0.,), (0.,))
    for speed_x, speed_z, lead, lateral, fore, speed_y, height in product(*grid, heights):
        velocity = np.array([speed_x, speed_y, speed_z])
        position = np.array([contact[0] + fore, lateral, height])
        net_height = None
        for _ in range(round(lead / dt)):
            previous = position - dt * velocity
            if position[0] < 0. <= previous[0]:
                u = -position[0] / (previous[0] - position[0])
                net_height = position[2] + u * (previous[2] - position[2])
            acceleration = -drag * np.linalg.norm(velocity) * velocity
            acceleration[2] -= gravity
            velocity = velocity - dt * acceleration
            position = previous
        if net_height is not None and net_height > 1.60 and position[0] > .12 and position[2] < 3.2:
            bank.append(np.concatenate((position, velocity)))
    if not bank:
        raise ValueError("No incoming feeds match the contact point and net clearance")
    return np.stack(bank)


def sample_receive_target_disk(anchor, low, high, radius):
    """Sample a direction and a legal radial offset, without accumulating targets on court edges."""
    import torch

    center = anchor.clamp(low, high)
    available = (radius - (center - anchor).norm(dim=1, keepdim=True)).clamp_min(0.)
    angle, fraction = torch.rand((2, len(anchor)), device=anchor.device, dtype=anchor.dtype)
    angle *= 2. * torch.pi
    direction = torch.stack((angle.cos(), angle.sin()), dim=1)
    to_edge = torch.where(direction >= 0., high - center, center - low)
    to_edge /= direction.abs().clamp_min(1e-6)
    limit = torch.minimum(available, to_edge.amin(dim=1, keepdim=True))
    return center + direction * (limit * fraction[:, None])


class CourtFeedProfiles:
    """Ballistic shapes relative to contact, reused at each sampled court position."""

    dx = .025

    def __init__(self, sim):
        import numpy as np

        self.court = sim.cfg.court
        drag, gravity = sim._drag_k / sim._mass, -sim.cfg.gravity_z
        rng = np.random.default_rng(1041)
        scale = rng.random((1536, 3))
        random_vel = np.array([-4.4, -1.3, -6.2]) + scale * [2.7, 2.6, 2.8]
        reserve = np.array(list(product((-1.55, -2.0, -2.5, -3.1, -3.7, -4.4, -4.9), (0.,),
                                        (-3.2, -4.0, -4.8, -5.7, -6.7))))
        # Includes the measured 3999 velocity at the reference height, and its lateral mirror.
        examples = np.array([[-2.3725, -.4902, -4.2726], [-2.3725, .4902, -4.2726]])
        impact = np.concatenate((random_vel, examples, reserve))
        self.random_count = len(random_vel) + len(examples)
        z = sim.anchor_sweet_xyz[2]
        offsets = np.broadcast_to([0., z], (len(impact), 2)).copy()
        velocity = impact.copy()
        travel = np.zeros((len(impact), 1))
        profiles = [np.hstack((offsets, velocity, travel))]
        for _ in range(400):
            dt_back = self.dx / -velocity[:, 0:1]
            offsets -= velocity[:, 1:] * dt_back
            velocity += (drag * np.linalg.norm(velocity, axis=1, keepdims=True) * velocity + [0., 0., gravity]) * dt_back
            travel += dt_back
            profiles.append(np.hstack((offsets, velocity, travel)))
        speed = np.linalg.norm(impact, axis=1)
        dt = .002
        landing = np.zeros((len(impact), 3)); landing[:, 2] = z
        velocity = impact.copy()
        for _ in range(450):
            airborne = landing[:, 2:3] > .03
            if not airborne.any():
                break
            velocity += dt * (-drag * np.linalg.norm(velocity, axis=1, keepdims=True) * velocity - [0., 0., gravity])
            landing += dt * velocity * airborne
        assert np.isfinite(profiles).all() and (speed > 0).all()
        profiles = np.stack(profiles, axis=1)
        self.profiles = sim.tensor(profiles)
        # At each launch height locate the ascending side of the same trajectory.
        heights = np.array([.45, .70, .95, 1.20, 1.45])
        altitude = profiles[:, :, 1, None]
        reached = (altitude <= heights) & (profiles[:, :, 4, None] > .8)
        first = reached.argmax(axis=1)
        row = np.arange(len(impact))[:, None]
        prev = profiles[row, np.maximum(0, first - 1)]
        nxt = profiles[row, first]
        alpha = np.clip((prev[..., 1] - heights) / np.maximum(prev[..., 1] - nxt[..., 1], 1e-8), 0., 1.)
        self.launch_depth = sim.tensor(np.where(reached.any(axis=1), (first - 1 + alpha) * self.dx, -1.))
        self.landing_xy = sim.tensor(landing[:, :2])

    def sample(self, target, far_target=None):
        import torch

        n = len(target)
        random = torch.randint(self.random_count, (n, 128), device=target.device)
        height_count = self.launch_depth.shape[1]
        reserve = torch.arange(self.random_count, len(self.profiles), device=target.device)
        reserve = reserve.repeat_interleave(height_count).expand(n, -1)
        shape = torch.cat((random, reserve), dim=1)
        height = torch.cat((torch.randint(height_count, random.shape, device=target.device),
                            torch.arange(height_count, device=target.device).repeat(reserve.shape[1] // height_count)
                            .expand(n, -1)), dim=1)
        net_depth = (self.court.net_x - target[:, 0:1]).expand_as(shape)
        launch_depth = self.launch_depth[shape, height]
        release_x = target[:, 0:1] + launch_depth

        def profile(depth):
            index = depth / self.dx
            lo = index.long().clamp(0, self.profiles.shape[1] - 2)
            frac = (index - lo).clamp(0., 1.)[..., None]
            return torch.lerp(self.profiles[shape, lo], self.profiles[shape, lo + 1], frac)

        net, launch = profile(net_depth), profile(launch_depth)
        net_y = target[:, 1:2] + net[..., 0]
        land = target[:, None, :] + self.landing_xy[shape]
        valid = ((release_x >= .65) & (release_x <= self.court.half_length - .2)
                 & (net[..., 1] > 1.60) & (net_y.abs() < self.court.singles_half_width)
                 & ((target[:, 1:2] + launch[..., 0]).abs() < self.court.singles_half_width - .01)
                 & (launch[..., 4] > .8) & (launch[..., 2:5].norm(dim=-1) <= 30.)
                 & (land[..., 0] >= -self.court.half_length) & (land[..., 1].abs() <= self.court.singles_half_width))
        torch._assert_async(valid.any(1).all(), "No legal incoming profile for a reachable target")
        which = valid.long().argmax(dim=1)
        if far_target is not None:
            duration = launch[..., 5]
            preferred = valid & (duration >= 1.5) & (duration <= 2.)
            longest = duration.masked_fill(~valid, -1.).argmax(dim=1)
            selected = torch.where(preferred.any(1), preferred.long().argmax(dim=1), longest)
            which = torch.where(far_target, selected, which)
        row = torch.arange(n, device=target.device)
        chosen = launch[row, which]
        state = torch.stack((release_x[row, which], target[:, 1] + chosen[:, 0], chosen[:, 1],
                             chosen[:, 2], chosen[:, 3], chosen[:, 4]), dim=1)
        return state, self.profiles[shape[row, which], 0, 2:5], land[row, which]


def sequence_shot_masks(attempted, successful):
    """Expand episode totals into per-shot reach and success indicators."""
    import torch

    shot_numbers = torch.arange(1, MAX_FEEDS + 1, device=attempted.device)
    return attempted[:, None] >= shot_numbers, successful[:, None] >= shot_numbers


def sequence_shot_logs(attempted, successful):
    reached, succeeded = sequence_shot_masks(attempted, successful)
    logs = {}
    for number, (reach, success) in enumerate(zip(reached.T, succeeded.T, strict=True), start=1):
        tag = f"Sequence/shot_{number}"
        logs[f"{tag}/reached"] = reach.float()
        # Omit the conditional rate if no episode reached this shot.
        if reach.any():
            logs[f"{tag}/success_given_reached"] = success[reach].float()
    return logs


def sequence_totals_logs(totals, attempted, successful, fell):
    """Summarize each completed episode before pooling across episodes."""
    duration, upright, upright_after_hit, over_net, in_court, distance = totals.unbind(1)
    logs = {"Sequence/duration_s": duration, "Sequence/upright_total_s": upright,
            "Sequence/upright_after_hit_total_s": upright_after_hit,
            "Sequence/over_net_rate": over_net / attempted,
            "Sequence/in_court_rate": in_court / attempted,
            "Sequence/in_court_no_recovery_fall_rate": successful / attempted,
            "Sequence/fell": fell.float()}
    landed = in_court > 0
    if landed.any():
        logs["Sequence/actual_landing_distance_m"] = distance[landed] / in_court[landed]
    return logs


class SweetSpotWindow:
    def __init__(self, template, step_dt, weight, half_width_s=SWEET_WINDOW_S):
        self.dt = step_dt
        self.weight = weight
        self.half_width_s = half_width_s
        self.started = template.bool().clone()
        self.paid = self.started.clone()
        self.swing = self.started.clone()
        self.remaining = template.clone()
        self.closest = template.clone()
        self.reset()

    def reset(self, mask=slice(None)):
        self.started[mask] = False
        self.paid[mask] = False
        self.swing[mask] = False
        self.remaining[mask] = 0.
        self.closest[mask] = float("inf")

    def sample(self, clock, distance, already_hit, forecast=None):
        import torch

        active = ~already_hit & (clock != IDLE_CLOCK)
        self.swing |= active
        eta = torch.where(active, clock, forecast) if forecast is not None else clock
        start = ~already_hit & ~self.started & (eta.abs() <= self.half_width_s)
        self.remaining.copy_(torch.where(start, (eta + self.half_width_s).clamp_min(0.), self.remaining))
        self.started |= start
        collect = self.started & ~self.paid & ~already_hit
        self.closest.copy_(torch.where(collect, torch.minimum(self.closest, distance), self.closest))
        self.remaining -= self.dt * collect

    def settle(self, hit, done):
        import torch

        commit = self.started & ~self.paid & (hit | done | (self.remaining <= 1e-6))
        reward = self.weight * torch.exp(-(self.closest / SWEET_DISTANCE_M).square()) * commit
        self.paid |= commit
        return reward


class ReceiveSupportCenter:
    """Estimate the center of vertical foot support with contact hysteresis."""

    def __init__(self, center, dt):
        import torch
        from math import exp

        self.center = center.clone()
        self.has_center = torch.zeros(len(center), device=center.device, dtype=torch.bool)
        self.supported = self.has_center[:, None].expand(-1, 2).clone()
        self.contact_steps = torch.zeros_like(self.supported, dtype=torch.long)
        self.alpha = 1. - exp(-dt / .10)

    def reset(self, ids=slice(None)):
        self.has_center[ids] = False
        self.supported[ids] = False
        self.contact_steps[ids] = 0

    def update(self, feet, force, body_weight):
        import torch

        fraction = force.clamp_min(0.) / body_weight[:, None].clamp_min(1.)
        self.contact_steps.copy_(torch.where(fraction >= .08, self.contact_steps + 1, 0).clamp_max(2))
        self.supported.copy_((self.supported & (fraction >= .04)) | (self.contact_steps >= 2))
        weights = fraction * self.supported
        supported = self.supported.any(1)
        center = (feet * weights[..., None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(1e-6)
        current = torch.where(self.has_center[:, None], self.center.lerp(center, self.alpha), center)
        self.center.copy_(torch.where(supported[:, None], current, self.center))
        self.has_center |= supported
        return torch.where(self.has_center[:, None], self.center, feet.mean(1))


def receive_movement_penalties(distance, speed, active, spent, budget, dt, move_weight, stop_weight):
    """Score travel and stopping separately, with a finite movement charge per shot."""
    outside = (distance - .25).clamp(0., 1.)
    charge = (dt * move_weight * (outside / .50).expm1()).minimum((budget - spent).clamp_min(0.))
    charge *= active
    return -charge, receive_stop_penalty(distance, speed, active, dt, stop_weight)


def receive_stop_penalty(distance, speed, active, dt, weight):
    speed_excess = ((speed - .35) / .65).clamp(0., 1.)
    return -dt * weight * speed_excess.square() * active * (distance <= .25)


def receive_movement_progress(previous, current, goal, active, weight):
    import torch

    before = ((goal - previous).norm(dim=1) - .25).clamp_min(0.)
    after = ((goal - current).norm(dim=1) - .25).clamp_min(0.)
    return torch.where(active, weight * (before - after), 0.)


def receive_absolute_distance_penalty(distance, active, dt, weight, scale_m):
    import torch

    outside = (distance - .25).clamp(0., 3.)
    return torch.where(active, -dt * weight * (outside / scale_m).expm1(), 0.)


def evaluate_sequences(env, policy, seed):
    import torch

    with torch.inference_mode():
        obs = env.reset(seed)
        pending = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
        fields = ("finished", "legal_hit", "over_net", "in_court", "fell", "in_court_no_recovery_fall")
        totals = torch.zeros((2, len(fields)), device=env.device, dtype=torch.long)
        sequence_totals = torch.zeros(3, device=env.device, dtype=torch.long)
        per_shot = torch.zeros((2, MAX_FEEDS), device=env.device, dtype=torch.long)
        for _ in range(env.max_episode_length):
            obs, _, done, extras = env.step(policy(obs))
            shot = extras["serve"]
            for index, mode in enumerate((shot["serve_round"], ~shot["serve_round"])):
                mask = pending & shot["finished"] & mode
                totals[index] += torch.stack([(mask & shot[key]).sum() for key in fields])
            terminal = pending & done
            if terminal.any():
                sequence = extras["sequence"]
                sequence_totals += torch.stack([sequence[key][terminal].sum() for key in
                                                ("attempted", "successful", "all_five_success")])
                reached, succeeded = sequence_shot_masks(sequence["attempted"][terminal], sequence["successful"][terminal])
                per_shot += torch.stack((reached.sum(0), succeeded.sum(0)))
            pending &= ~done
            if not pending.any():
                break
        complete = int((~pending).sum())
        attempted, successful, all_five = sequence_totals.tolist()
        by_shot = {str(i): {"reached": reach, "successful": success,
                            "success_given_reached": success / reach if reach else None}
                   for i, (reach, success) in enumerate(zip(*per_shot.tolist(), strict=True), start=1)}
        return {"courts": env.num_envs, "completed_episodes": complete, "attempted_shots": attempted,
                "successful_shots": successful, "five_shot_successes": all_five, "by_shot": by_shot,
                **{mode: dict(zip(fields, counts, strict=True))
                   for mode, counts in zip(("serve", "receive"), totals.tolist(), strict=True)}}


def train(args):
    import torch
    from tensordict import TensorDict
    from badmintonlab_game.assets.court import is_out_of_bounds
    if args.mixed_rally:
        from mixed_receive_rewards import placement_bonus, predict_unopposed_landing
    from train_serve20 import (DualAgentBadmintonEnvCfg, OpeningDropEnv, ServeOnPolicyRunner, ServePolicyEnv,
                               RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg,
                               evaluate, has_fallen, save_json)

    if args.multi_feed and not (args.mixed_rally and args.player_cfg):
        raise ValueError("Multiple feeds require the mixed rally observation adapter")
    if not isfinite(args.recovery_seconds) or args.recovery_seconds <= 0.:
        raise ValueError("The recovery window must be finite and greater than zero")
    if not 0. <= args.receive_spawn_radius <= 2. or (args.receive_spawn_radius and not args.multi_feed):
        raise ValueError("Receive spawn radius must be in [0, 2] and requires multi-feed training")
    if not 0. <= args.receive_target_jitter <= 2. or not 0. <= args.receive_outlier_probability <= .20:
        raise ValueError("Regular receive jitter must be at most 2 m and outlier probability at most .20")
    if args.receive_preview_clips and not (args.record_mixed_rollout and args.receive_spawn_radius):
        raise ValueError("Receive previews require recorded rollout and randomized receiving positions")

    class IncomingEnv(OpeningDropEnv):
        contact_x = -1.45

        def __init__(self, cfg):
            super().__init__(cfg, args.reference, shot_quality=True, anchor_frame=20,
                             recovery_seconds=args.recovery_seconds)
            contact = (self.contact_x, 0., self.anchor_sweet_xyz[2])
            feed_physics = (contact, self._drag_k / self._mass, -self.cfg.gravity_z, self.physics_dt)
            self.feeds = self.tensor(incoming_bank(*feed_physics, wide=args.multi_feed))
            self.expanded_feeds = (self.tensor(incoming_bank(*feed_physics, expanded=True))
                                   if args.expanded_feed_probability else None)
            self.court_feed_profiles = CourtFeedProfiles(self) if args.receive_spawn_radius else None
            if self.court_feed_profiles is not None:
                self.receive_target_xy = self.tensor([[0., 0.]]).repeat(self.num_envs, 1)
                self.receive_target_offset_xy = self.receive_target_xy.clone()
                self.receive_landing_relative_xy = self.receive_target_xy.clone()
                self.receive_impact_velocity = self.tensor([[0., 0., 0.]]).repeat(self.num_envs, 1)
                self.receive_outlier = torch.zeros_like(self.rally_resolved)
            self.jitter = 0.
            if args.mixed_rally:
                self.serve_round = torch.zeros_like(self.legal_hit)
                self.opponent_at_hit = self.tensor([[0., 0.]]).repeat(self.num_envs, 1)
                self.net_flight = torch.zeros_like(self.launch)
                self.landing_distance = torch.zeros_like(self.closest)
                self.finished_serve_round = self.serve_round.clone()
                self.finished_opponent_at_hit = self.opponent_at_hit.clone()
                self.finished_net_flight = self.net_flight.clone()
                self.finished_landing_distance = self.landing_distance.clone()
            if args.multi_feed:
                self.shot_number = torch.ones_like(self.age)
                self.finished_shot_number = torch.zeros_like(self.age)
                self.finished_shot_success = torch.zeros_like(self.legal_hit)
                self.continued = torch.zeros_like(self.legal_hit)
                self.finished_duration_s = torch.zeros_like(self.closest)
                self.finished_upright_s = torch.zeros_like(self.closest)

        def clear_step_metrics(self):
            super().clear_step_metrics()
            if args.multi_feed and hasattr(self, "continued"):
                self.continued.zero_()

        def _update_rally_result(self):
            super()._update_rally_result()
            if args.multi_feed:
                newly_fallen = self.fell & ~self.rally_resolved
                self.rally_winner[newly_fallen] = 1 - self.opening_side[newly_fallen]
                self.rally_resolved |= newly_fallen

        def opening_alignment_position(self, env_ids):
            pos = self.scene.env_origins[env_ids].clone()
            pos[:, 0] += self.contact_x * (1 - 2 * self.next_hitter[env_ids])
            return pos

        def shot_reset_ready(self, env_ids):
            ready = super().shot_reset_ready(env_ids)
            if args.multi_feed:
                ready |= ~self.in_court[env_ids] | self.fell[env_ids]
            return ready

        def _reset_idx(self, env_ids):
            if not hasattr(self, "feeds"):
                super()._reset_idx(env_ids)
                return
            if self._during_step:
                if args.multi_feed:
                    gravity_b = self.opening([r.data.projected_gravity_b for r in self.robots])[env_ids]
                    height = self.opening([r.data.root_pos_w for r in self.robots])[env_ids, 2]
                    self.record_fall(has_fallen(gravity_b, height - self.scene.env_origins[env_ids, 2]), env_ids)
                env_ids = env_ids[self.shot_reset_ready(env_ids)]
            if not env_ids.numel():
                return
            if args.mixed_rally:
                self.finished_serve_round[env_ids] = self.serve_round[env_ids]
                self.finished_opponent_at_hit[env_ids] = self.opponent_at_hit[env_ids]
                self.finished_net_flight[env_ids] = self.net_flight[env_ids]
                self.finished_landing_distance[env_ids] = self.landing_distance[env_ids]
            carry = env_ids[:0]
            if args.multi_feed:
                if self._during_step:
                    good = (self.legal_hit[env_ids] & self.in_court[env_ids] & ~self.fell[env_ids]
                            & ~self.serve_height_fault[env_ids] & ~self.double_hit_fault[env_ids])
                    self.finished_shot_number[env_ids] = self.shot_number[env_ids]
                    self.finished_shot_success[env_ids] = good
                    duration = self.age[env_ids]
                    standing = torch.where(self.fell[env_ids], self.first_fall_age[env_ids], duration)
                    self.finished_duration_s[env_ids] = duration * self.step_dt
                    self.finished_upright_s[env_ids] = standing.clamp_min(0) * self.step_dt
                    next_feed = good & (self.shot_number[env_ids] < MAX_FEEDS)
                    carry = env_ids[next_feed]
                    env_ids = env_ids[~next_feed]
                self.shot_number[env_ids] = 1
            if env_ids.numel():
                super()._reset_idx(env_ids)
                self.feed_shuttle(env_ids, first_shot=True)
            if carry.numel():
                self.snapshot_shot(carry)
                self.clear_shot_state(carry)
                self.continued[carry] = True
                self.shot_number[carry] += 1
                self.next_hitter[carry] = self.opening_side[carry]
                self.just_hit[carry] = False
                self.just_hit[carry, 1 - self.opening_side[carry]] = True
                self.rally_resolved[carry] = False
                self.rally_winner[carry] = -1
                self.shuttle_landed[carry] = False
                self._in_contact[carry] = False
                self.serve_height_fault[carry] = False
                self.double_hit_fault[carry] = False
                self.feed_shuttle(carry, first_shot=False)

        def feed_shuttle(self, env_ids, first_shot):
            feed = self.feeds[torch.randint(len(self.feeds), (len(env_ids),), device=self.device)].clone()
            if self.expanded_feeds is not None:
                use_expanded = torch.rand(len(env_ids), device=self.device) < args.expanded_feed_probability
                expanded = self.expanded_feeds[torch.randint(len(self.expanded_feeds), (len(env_ids),),
                                                           device=self.device)]
                feed = torch.where(use_expanded[:, None], expanded, feed)
            sign = (1 - 2 * self.opening_side[env_ids])[:, None]
            if args.mixed_rally:
                serve = ((torch.rand(len(env_ids), device=self.device) < SERVE_PROBABILITY) if first_shot
                         else torch.zeros(len(env_ids), device=self.device, dtype=torch.bool))
                self.serve_round[env_ids] = serve
                self.opponent_at_hit[env_ids] = 0.
                self.net_flight[env_ids] = 0.
                self.landing_distance[env_ids] = 0.
                if args.official_serve_layout:
                    drop = self.cfg.events.reset_shuttle_pose.params["canonical_position"]
                    self.align_official_server(env_ids[serve], drop)
                else:
                    drop = (self.contact_x, 0., 2.2)
                serve_ball = feed.new_tensor([*drop, 0., 0., 0.])
                feed = torch.where(serve[:, None], serve_ball, feed)
                if self.court_feed_profiles is not None and (~serve).any():
                    receivers = env_ids[~serve]
                    feed[~serve] = self.sample_court_receive(receivers, first_shot)
                self.randomize_opponent(env_ids, sign)
            feed[:, :2] *= sign
            feed[:, 3:5] *= sign
            pos = feed[:, :3] + self.scene.env_origins[env_ids]
            quat = self._shuttle.data.root_quat_w[env_ids]
            self._shuttle.write_root_pose_to_sim(torch.cat((pos, quat), dim=1), env_ids=env_ids)
            vel = torch.cat((feed[:, 3:], torch.zeros_like(feed[:, 3:])), dim=1)
            self._shuttle.write_root_velocity_to_sim(vel, env_ids=env_ids)
            self.prev_shuttle_pos_w[env_ids] = pos
            self.curr_shuttle_pos_w[env_ids] = pos
            # The feed represents a shot already played by the other side.
            last_hitter = 1 - self.opening_side[env_ids]
            self.last_hitter[env_ids] = torch.where(serve, -1, last_hitter) if args.mixed_rally else last_hitter

        def sample_court_receive(self, env_ids, first_shot):
            from isaaclab.utils.math import quat_apply

            sign = (1 - 2 * self.opening_side[env_ids])[:, None]
            origins = self.scene.env_origins[env_ids]
            root = self.opening([robot.data.root_pos_w for robot in self.robots])[env_ids] - origins
            quat = self.opening([robot.data.root_quat_w for robot in self.robots])[env_ids]
            if first_shot:
                # Sample a disk in the receiver's court frame around the official serve start.
                theta, area = torch.rand((2, len(env_ids)), device=self.device)
                theta *= 2. * torch.pi
                offset = torch.stack((theta.cos(), theta.sin()), dim=1) * (args.receive_spawn_radius * area.sqrt())[:, None]
                drop = self.cfg.events.reset_shuttle_pose.params["canonical_position"]
                root = self.start_pos[0] + self.tensor([drop[0], drop[1], 0.])
                root = root.expand(len(env_ids), -1).clone()
                root[:, :2] += offset
                root[:, :2] *= sign
                for side, robot in enumerate(self.robots):
                    mask = self.opening_side[env_ids] == side
                    ids = env_ids[mask]
                    if ids.numel():
                        pose = torch.cat((root[mask] + origins[mask], self.start_quat[side].expand(len(ids), -1)), dim=1)
                        robot.write_root_pose_to_sim(pose, env_ids=ids)
                quat = self.start_quat[self.opening_side[env_ids]]
            heading = quat_apply(quat, self.tensor([[1., 0., 0.]]).expand(len(env_ids), -1))[:, :2]
            heading = sign * heading / heading.norm(dim=1, keepdim=True).clamp_min(1e-6)
            lateral = torch.stack((-heading[:, 1], heading[:, 0]), dim=1)
            anchor = root[:, :2] * sign - self.start_pos[0, 0] * heading - self.start_pos[0, 1] * lateral
            low, high = self.tensor([-5.45, -2.25]), self.tensor([-.58, 2.25])
            if args.receive_target_jitter > .35:
                target = sample_receive_target_disk(anchor, low, high, args.receive_target_jitter)
            else:
                offsets = (2. * torch.rand_like(anchor) - 1.) * args.receive_target_jitter
                target = anchor + offsets[:, 0:1] * heading + offsets[:, 1:2] * lateral
                target = target.clamp(low, high)
            tail = torch.rand(len(env_ids), device=self.device) < args.receive_outlier_probability
            # Choose a legal direction first so clamping cannot turn a hard feed into a near feed.
            directions = torch.stack((-heading, heading, -lateral, lateral), dim=1)
            lengths = (.62 + .35 * torch.rand((len(env_ids), 4), device=self.device))
            lengths[:, 0] += .42  # The deep option can arrive behind the current root position.
            options = anchor[:, None, :] + directions * lengths[..., None]
            feasible = ((options >= low) & (options <= high)).all(dim=2)
            choice = (torch.rand_like(lengths) * feasible).argmax(dim=1)
            tail &= feasible.any(dim=1)
            target = torch.where(tail[:, None], options[torch.arange(len(env_ids), device=self.device), choice], target)
            actual = target - anchor
            self.receive_target_xy[env_ids] = target
            self.receive_target_offset_xy[env_ids] = torch.stack(((actual * heading).sum(1),
                                                                  (actual * lateral).sum(1)), dim=1)
            self.receive_outlier[env_ids] = tail
            far_target = actual.norm(dim=1) >= 1. if args.receive_prefer_long_flight else None
            feed, impact, landing = self.court_feed_profiles.sample(target, far_target)
            relative_landing = landing - root[:, :2] * sign
            self.receive_landing_relative_xy[env_ids] = torch.stack(((relative_landing * heading).sum(1),
                                                                     (relative_landing * lateral).sum(1)), dim=1)
            self.receive_impact_velocity[env_ids] = impact
            return feed

        def align_official_server(self, env_ids, drop):
            """Move the server with its vertical drop, preserving the relative strike geometry."""
            if not env_ids.numel():
                return
            alignment = self.tensor([drop[0], drop[1], 0.])
            for side, robot in enumerate(self.robots):
                ids = env_ids[self.opening_side[env_ids] == side]
                if ids.numel():
                    root_pos = self.scene.env_origins[ids] + (1 - 2 * side) * alignment + self.start_pos[side]
                    root_pose = torch.cat((root_pos, self.start_quat[side].expand(len(ids), -1)), dim=1)
                    robot.write_root_pose_to_sim(root_pose, env_ids=ids)

        def randomize_opponent(self, env_ids, sign):
            low = self.tensor([OPPONENT_X_RANGE[0], OPPONENT_Y_RANGE[0]])
            high = self.tensor([OPPONENT_X_RANGE[1], OPPONENT_Y_RANGE[1]])
            xy = torch.lerp(low, high, torch.rand((len(env_ids), 2), device=self.device)) * sign
            for side, robot in enumerate(self.robots):
                mask = self.opening_side[env_ids] != side
                ids = env_ids[mask]
                state = robot.data.default_root_state[ids].clone()
                state[:, :3] += self.scene.env_origins[ids]
                state[:, :2] = self.scene.env_origins[ids, :2] + xy[mask]
                robot.write_root_pose_to_sim(state[:, :7], env_ids=ids)
                robot.write_root_velocity_to_sim(torch.zeros_like(state[:, 7:]), env_ids=ids)

        def record_shot_events(self, new_hit, new_over, new_landing, position):
            if not hasattr(self, "net_flight"):
                return
            side = self.opening_side
            origins = self.scene.env_origins[:, :2]
            opponent = self.robots[1].data.root_pos_w[:, :2]
            opponent = torch.where((side == 0)[:, None], opponent, self.robots[0].data.root_pos_w[:, :2])
            self.opponent_at_hit.copy_(torch.where(new_hit[:, None], opponent - origins, self.opponent_at_hit))
            velocity = self._shuttle.data.root_lin_vel_w
            self.net_flight.copy_(torch.where(new_over[:, None], torch.cat((position, velocity), 1), self.net_flight))
            actual_distance = (position[:, :2] - self.opponent_at_hit).norm(dim=1)
            self.landing_distance.copy_(torch.where(new_landing, actual_distance, self.landing_distance))

    class ReceivePolicyEnv(ServePolicyEnv):
        def __init__(self, sim, reference_pose_body_only=False, sweet_spot_window_weight=0.,
                     sweet_spot_window_half_width_s=SWEET_WINDOW_S, move_toward_weight=0.,
                     receive_stop_weight=0., move_reference_offset_xy=None,
                     move_progress_weight=0., move_absolute_weight=0., move_absolute_scale_m=1.,
                     move_prediction_seconds=1.2, **kwargs):
            super().__init__(sim, **kwargs)
            if not 0. < sweet_spot_window_half_width_s <= 1.:
                raise ValueError("Sweet-spot time window must have positive half-width no greater than one second")
            self.sweet_window = (SweetSpotWindow(sim.closest.new_zeros(sim.num_envs), sim.step_dt, sweet_spot_window_weight,
                                                sweet_spot_window_half_width_s)
                                 if sweet_spot_window_weight else None)
            if self.sweet_window is not None and not (args.multi_feed and args.player_cfg):
                raise ValueError("Sweet-spot timing requires the multi-feed rally observation adapter")
            self.sweet_receive_predict = (sys.modules["training_player0_cfg"].predict_receive_intercept
                                          if self.sweet_window is not None and sweet_spot_window_half_width_s > .4 else None)
            self.move_toward_weight = move_toward_weight
            self.move_progress_weight = move_progress_weight
            self.move_absolute_weight = move_absolute_weight
            if not isfinite(move_absolute_scale_m) or move_absolute_scale_m <= 0.:
                raise ValueError("Absolute distance scale must be finite and positive")
            self.move_absolute_scale_m = move_absolute_scale_m
            self.move_prediction_seconds = move_prediction_seconds
            self.receive_stop_weight = receive_stop_weight
            self.support = None
            movement_weights = (move_toward_weight, move_progress_weight, move_absolute_weight)
            if sum(weight != 0. for weight in movement_weights) > 1:
                raise ValueError("Choose one receive movement reward")
            if any(movement_weights) or receive_stop_weight:
                if not (args.player_cfg and args.mixed_rally and move_reference_offset_xy is not None):
                    raise ValueError("Receive movement rewards require a rally adapter and a support-to-racket offset")
                self.support = ReceiveSupportCenter(sim.tensor([[0., 0.]]).expand(sim.num_envs, -1), sim.step_dt)
                self.support_views = None
                self.move_offset = sim.tensor(move_reference_offset_xy)
                self.move_spent = torch.zeros_like(sim.closest)
                self.move_previous_center = self.support.center.clone()
                self.move_seen = torch.zeros_like(sim.legal_hit)
                self.move_reached = torch.zeros_like(sim.legal_hit)
                if move_prediction_seconds > 1.2:
                    self.move_predict = sys.modules["training_player0_cfg"].predict_receive_intercept
                    self.move_prediction_steps = int(move_prediction_seconds / .03) + 1
                self.move_terms = {name: torch.zeros_like(sim.closest) for name in ("move_toward", "receive_stop")}
                self.move_distance = torch.zeros_like(sim.closest)
                self.move_active = torch.zeros_like(sim.legal_hit)
            if args.multi_feed:
                self.max_episode_length *= MAX_FEEDS
                self.sequence_totals = sim.closest.new_zeros((sim.num_envs, 6))
            self.reference_pose_mask = None
            if reference_pose_body_only and not args.player_cfg:
                raise ValueError("Body-only pose tracking requires the rally observation adapter")
            if args.mixed_rally:
                self.placement_distance = torch.zeros_like(sim.closest)
                self.placement_in_bounds = torch.zeros_like(sim.legal_hit)
            if args.player_cfg:
                leg = sim.tensor([name.startswith(("Left_Hip_", "Right_Hip_", "Left_Knee_", "Right_Knee_",
                                                    "Left_Ankle_", "Right_Ankle_"))
                                  for name in sim.robots[0].joint_names]).bool()
                if int(leg.sum()) != 12:
                    raise ValueError("Expected twelve leg joints for 3999")
                self.residual_clip = torch.where(leg, args.leg_clip, args.upper_clip)
                if reference_pose_body_only:
                    waist = sim.tensor([name == "Waist" for name in sim.robots[0].joint_names]).bool()
                    if int(waist.sum()) != 1:
                        raise ValueError("Expected one waist joint for body-only pose tracking")
                    self.reference_pose_mask = leg | waist

        def deployed_features(self):
            return self.sim.opening([self.sim.obs_buf[f"player_{side}"] for side in (0, 1)])

        def reset(self, seed=None):
            observation = super().reset(seed)
            if getattr(self, "support", None) is not None:
                self.support.reset()
                self.move_spent.zero_()
                self.move_active.zero_()
                self.move_seen.zero_()
                self.move_reached.zero_()
            if getattr(self, "sweet_window", None) is not None:
                self.sweet_window.reset()
            if hasattr(self, "sequence_totals"):
                self.sequence_totals.zero_()
            if hasattr(self, "placement_distance"):
                self.placement_distance.zero_()
                self.placement_in_bounds.zero_()
            return observation

        def initialize_receive_support(self):
            from isaacsim.core.utils.stage import get_current_stage

            sim = self.sim
            ground = [str(prim.GetPath()) for prim in get_current_stage().Traverse()
                      if str(prim.GetPath()).startswith("/World/ground/") and prim.GetTypeName() == "Plane"]
            if not ground:
                raise RuntimeError("Cannot detect the court collision plane")
            names = ("left_foot_link", "right_foot_link")
            self.support_views = []
            self.support_ids = []
            self.support_terms = []
            weights = []
            for side, robot in enumerate(sim.robots):
                views = [sim.sim.physics_sim_view.create_rigid_contact_view(
                    f"/World/envs/env_*/Robot{side}/{name}", filter_patterns=ground,
                    max_contact_data_count=16 * sim.num_envs) for name in names]
                if any(view.sensor_count != sim.num_envs for view in views):
                    raise RuntimeError(f"Expected one contact view per foot for player {side}")
                self.support_views.append(views)
                self.support_ids.append([robot.body_names.index(name) for name in names])
                term = sim.observation_manager._group_obs_term_cfgs[f"player_{side}"][0].func
                self.support_terms.append(term)
                weights.append(robot.root_physx_view.get_masses().sum(1).to(sim.device) * -sim.cfg.gravity_z)
            self.support_weight = sim.tensor(torch.stack(weights, dim=1))
            self.sole_offset = sim.tensor([.0101079, 0., -.0432508]).expand(sim.num_envs, 2, 3)

        def update_receive_movement(self, already_hit):
            from isaaclab.utils.math import quat_apply

            sim = self.sim
            if self.support_views is None:
                self.initialize_receive_support()
            feet, forces = [], []
            for robot, ids, views in zip(sim.robots, self.support_ids, self.support_views, strict=True):
                data = robot.data
                sole = data.body_link_pos_w[:, ids] + quat_apply(data.body_link_quat_w[:, ids], self.sole_offset)
                feet.append(sole[:, :, :2] - sim.scene.env_origins[:, None, :2])
                forces.append(torch.stack([v.get_contact_force_matrix(dt=sim.physics_dt)[..., 2].sum(1)
                                           for v in views], dim=1))
            weight = self.support_weight[sim.ids, sim.opening_side]
            center = self.support.update(sim.opening(feet), sim.opening(forces), weight)
            eta = sim.opening([term.incoming_eta for term in self.support_terms])
            intercept = sim.opening([term.incoming_intercept for term in self.support_terms])
            sign = (1 - 2 * sim.opening_side)[:, None]
            ball_velocity = sim._shuttle.data.root_lin_vel_w
            incoming = (~already_hit & ~sim.serve_round & ~sim.fell & ~sim.rally_resolved
                        & (sim.next_hitter == sim.opening_side) & (ball_velocity[:, 0] * sign[:, 0] < -.05))
            if self.move_prediction_seconds > 1.2:
                missing = incoming & ~torch.isfinite(eta)
                if missing.any():
                    eta[missing], intercept[missing] = self.move_predict(
                        sim._shuttle.data.root_pos_w[missing], ball_velocity[missing],
                        sim.scene.env_origins[missing, 2] + sim.anchor_sweet_xyz[2],
                        sim._drag_k / sim._mass, -sim.cfg.gravity_z, self.move_prediction_steps)
            goal = intercept[:, :2] - sim.scene.env_origins[:, :2] - sign * self.move_offset
            distance = (goal - center).norm(dim=1)
            speed = sim.opening([robot.data.root_lin_vel_w for robot in sim.robots])[:, :2].norm(dim=1)
            active = (incoming & torch.isfinite(eta) & (eta > 0.)
                      & (eta <= self.move_prediction_seconds) & self.support.has_center)
            if self.move_progress_weight:
                move = receive_movement_progress(self.move_previous_center, center, goal,
                                                 self.move_active & active, self.move_progress_weight)
                stop = receive_stop_penalty(distance, speed, active, sim.step_dt, self.receive_stop_weight)
                self.move_previous_center.copy_(center)
            elif self.move_absolute_weight:
                move = receive_absolute_distance_penalty(distance, active, sim.step_dt, self.move_absolute_weight,
                                                         self.move_absolute_scale_m)
                stop = receive_stop_penalty(distance, speed, active, sim.step_dt, self.receive_stop_weight)
            else:
                urgent = (distance - .25).clamp_min(0.) > 1.5 * eta
                if hasattr(sim, "receive_outlier"):
                    urgent |= sim.receive_outlier
                budget = torch.where(urgent, .5, 1.5)
                move, stop = receive_movement_penalties(distance, speed, active, self.move_spent,
                                                         budget, sim.step_dt, self.move_toward_weight,
                                                         self.receive_stop_weight)
                self.move_spent -= move
            self.move_seen |= active
            self.move_reached |= active & (distance <= .25)
            self.move_terms.update(move_toward=move, receive_stop=stop)
            self.move_distance.copy_(distance)
            self.move_active.copy_(active)

        def get_observations(self):
            if not args.player_cfg:
                return super().get_observations()
            return TensorDict({"policy": self.deployed_features()}, batch_size=[self.num_envs])

        def features(self):
            if not args.player_cfg:
                return super().features()
            sim = self.sim
            observation = self.deployed_features()
            ball = sim._shuttle.data.root_pos_w
            if args.mixed_rally and not args.legacy_approach_clock:
                eta = observation[:, RALLY_CLOCK_INDEX]
            else:
                eta, _, _ = self.intercept_features(ball, sim._shuttle.data.root_lin_vel_w)
            sweet = sim.opening([robot.data.body_link_pos_w[:, i] for robot, i in zip(sim.robots, sim.sweet_ids)])
            base = sim.opening([robot.data.root_pos_w for robot in sim.robots])
            pose_delta = observation[:, :self.num_actions]
            if self.reference_pose_mask is not None:
                pose_delta = pose_delta[:, self.reference_pose_mask]
            return (observation, observation[:, 46:69], eta, pose_delta.square().mean(1),
                    (ball - sweet).norm(dim=1), observation[:, 69:72], base, observation[:, 114] * sim.fps,
                    observation[:, 23:46] * 10.)

        def residual_for_step(self, observation, actions):
            residual = super().residual_for_step(observation, actions)
            if args.player_cfg and not args.continuous_residual:
                residual = residual * (observation[:, RALLY_CLOCK_INDEX:RALLY_CLOCK_INDEX + 1] != IDLE_CLOCK)
            return residual

        def prepare_extra_rewards(self, observation, distance, already_hit):
            if self.support is not None:
                self.update_receive_movement(already_hit)
            if self.sweet_window is not None:
                clock = observation[:, RALLY_CLOCK_INDEX]
                forecast = None
                if self.sweet_receive_predict is not None:
                    sim = self.sim
                    velocity = sim._shuttle.data.root_lin_vel_w
                    moving_in = velocity[:, 0] * (1 - 2 * sim.opening_side) < -.05
                    pending = (~self.sweet_window.started & ~sim.serve_round & ~already_hit & moving_in
                               & (sim.next_hitter == sim.opening_side) & (clock == IDLE_CLOCK))
                    forecast = torch.full_like(clock, float("inf"))
                    if pending.any():
                        eta, _ = self.sweet_receive_predict(
                            sim._shuttle.data.root_pos_w[pending], velocity[pending],
                            sim.scene.env_origins[pending, 2] + sim.anchor_sweet_xyz[2],
                            sim._drag_k / sim._mass, -sim.cfg.gravity_z)
                        forecast[pending] = eta
                self.sweet_window.sample(clock, distance, already_hit, forecast)

        def extra_reward_terms(self, done, new_over, metrics, new_hit=None):
            if not args.mixed_rally:
                return {}
            sim = self.sim
            bonus = torch.zeros_like(sim.closest)
            if new_over.any():
                flight = torch.where(done[:, None], sim.finished_net_flight, sim.net_flight)[new_over]
                opponent = torch.where(done[:, None], sim.finished_opponent_at_hit,
                                       sim.opponent_at_hit)[new_over]
                landing, reached_ground = predict_unopposed_landing(
                    flight[:, :3], flight[:, 3:], sim._drag_k / sim._mass,
                    -sim.cfg.gravity_z, sim.cfg.shuttle_landing_detection_height
                )
                # The net snapshot is already on the outgoing half. Compare the two sides
                # explicitly so an unusual backwards prediction cannot qualify.
                net_x = sim.cfg.court.net_x
                same_half = ((landing[:, 0] - net_x) * flight[:, 3]) > 0.
                inside = reached_ground & same_half & ~is_out_of_bounds(landing, sim.cfg.court)
                bonus[new_over], self.placement_distance[new_over] = placement_bonus(
                    landing, opponent, inside, PLACEMENT_WEIGHT, PLACEMENT_SATURATION_M
                )
                self.placement_in_bounds[new_over] = inside
            metrics["serve_round"] = torch.where(done, sim.finished_serve_round, sim.serve_round)
            metrics["placement_in_bounds"] = self.placement_in_bounds.clone()
            metrics["predicted_placement_distance_m"] = self.placement_distance.clone()
            metrics["actual_landing_distance_m"] = torch.where(done, sim.finished_landing_distance, sim.landing_distance)
            self.placement_in_bounds[done] = False
            self.placement_distance[done] = 0.
            terms = {"placement_distance": bonus}
            if self.support is not None:
                terms.update(self.move_terms)
            if self.sweet_window is not None and new_hit is not None:
                terms["sweet_spot_window"] = self.sweet_window.settle(new_hit, done)
            return terms

        def step(self, actions):
            observation, reward, done, extras = super().step(actions)
            if not args.mixed_rally or not done.any():
                return observation, reward, done, extras
            metrics = extras["serve"]
            logs = extras["log"]
            if self.support is not None:
                active = done & self.move_active
                if active.any():
                    logs["Receive/striking_support_distance_m"] = self.move_distance[active]
                seen = done & self.move_seen
                if seen.any():
                    logs["Receive/entered_striking_radius"] = self.move_reached[seen].float()
                self.move_spent[done] = 0.
                self.move_active[done] = False
                self.move_seen[done] = False
                self.move_reached[done] = False
                self.support.reset(done & ~self.sim.continued)
            for tag in [key for key in logs if key.startswith("Serve/")]:
                logs[f"Mixed/{tag.split('/',1)[1]}"] = logs.pop(tag)
            for label, mode in (("Serve", metrics["serve_round"]), ("Receive", ~metrics["serve_round"])):
                sample = done & mode
                if sample.any():
                    for key in ("legal_hit", "over_net", "in_court", "fell", "in_court_no_recovery_fall", "closest_m"):
                        logs[f"{label}/{key}"] = metrics[key][sample].float()
                    placed = sample & metrics["placement_in_bounds"]
                    if placed.any():
                        logs[f"{label}/predicted_placement_distance_m"] = metrics["predicted_placement_distance_m"][placed]
                    landed = sample & metrics["in_court"]
                    if landed.any():
                        logs[f"{label}/actual_landing_distance_m"] = metrics["actual_landing_distance_m"][landed]
            if args.multi_feed:
                sim = self.sim
                shot_done = done
                if self.sweet_window is not None:
                    window = self.sweet_window
                    for number in range(1, MAX_FEEDS + 1):
                        sample = shot_done & (sim.finished_shot_number == number)
                        tag = f"Sequence/shot_{number}"
                        if sample.any():
                            logs[f"{tag}/swing_triggered"] = window.swing[sample].float()
                            logs[f"{tag}/legal_hit"] = metrics["legal_hit"][sample].float()
                        observed = sample & window.started
                        if observed.any():
                            logs[f"{tag}/sweet_spot_min_m"] = window.closest[observed]
                    window.reset(shot_done)
                shot_totals = torch.stack((sim.finished_duration_s, sim.finished_upright_s,
                                           sim.before_reset["upright_after_hit_s"] * metrics["legal_hit"],
                                           metrics["over_net"].float(), metrics["in_court"].float(),
                                           metrics["actual_landing_distance_m"] * metrics["in_court"]), dim=1)
                self.sequence_totals[shot_done] += shot_totals[shot_done]
                done = done & ~sim.continued
                successful = sim.finished_shot_number - (~sim.finished_shot_success).long()
                extras["sequence"] = {"attempted": sim.finished_shot_number, "successful": successful,
                                      "all_five_success": (successful == MAX_FEEDS) & done}
                if done.any():
                    attempted, completed = sim.finished_shot_number[done], successful[done]
                    logs["Sequence/attempted"] = attempted.float()
                    logs["Sequence/successful"] = completed.float()
                    logs["Sequence/all_five_success"] = (completed == MAX_FEEDS).float()
                    logs.update(sequence_shot_logs(attempted, completed))
                    logs.update(sequence_totals_logs(self.sequence_totals[done], attempted, completed, metrics["fell"][done]))
                    self.sequence_totals[done] = 0.
            return observation, reward, done, extras

        def intercept_features(self, ball, velocity):
            sim = self.sim
            if args.mixed_rally:
                drop_eta, drop_past, drop_intercept = super().intercept_features(ball, velocity)
            plane_x = sim.scene.env_origins[:, 0] + sim.contact_x * self.sign[:, 0]
            offset = (ball[:, 0] - plane_x) * self.sign[:, 0]
            moving_in = (velocity[:, 0] * self.sign[:, 0]) < -.05
            already_past = offset <= 0.
            flight = ball
            intercept = ball.clone()
            estimate = torch.full_like(offset, .72)
            pending = (offset > 0.) & moving_in & ~sim.legal_hit
            dt = .06
            for i in range(12):
                drag = (sim._drag_k / sim._mass) * velocity.norm(dim=1, keepdim=True)
                velocity = velocity * (1. - drag * dt).clamp_min(0.)
                velocity[:, 2] += sim.cfg.gravity_z * dt
                past = flight + dt * velocity
                distance = (flight[:, 0] - plane_x) * self.sign[:, 0]
                advance = -velocity[:, 0] * self.sign[:, 0] * dt
                fraction = (distance / advance.clamp_min(1e-6)).clamp(0., 1.)
                crossing = pending & (distance <= advance)
                intercept = torch.where(crossing[:, None], torch.lerp(flight, past, fraction[:, None]), intercept)
                estimate = torch.where(crossing, (i + fraction) * dt, estimate)
                pending &= ~crossing
                flight = past
            after = sim.legal_hit | already_past
            if args.mixed_rally:
                estimate = torch.where(sim.serve_round, drop_eta, estimate)
                after = torch.where(sim.serve_round, drop_past, after)
                intercept = torch.where(sim.serve_round[:, None], drop_intercept, intercept)
            return estimate, after, intercept

    if not 0. <= args.expanded_feed_probability <= 1. or (args.expanded_feed_probability and not args.multi_feed):
        raise ValueError("Expanded feed probability must be in [0, 1] and requires multi-feed training")
    if not 1. <= args.upper_clip < float("inf") or (args.upper_clip != 1. and not args.player_cfg):
        raise ValueError("Nonstandard clipping requires the deployed observations and a finite limit")
    if args.mixed_rally and not args.player_cfg:
        raise ValueError("Mixed rallies require the player configuration")
    if args.official_serve_layout and not args.mixed_rally:
        raise ValueError("The official serve layout requires mixed-rally training")
    if args.check_mixed_config and not args.mixed_rally:
        raise ValueError("Mixed configuration check requires --mixed-rally")
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = DualAgentBadmintonEnvCfg()
    cfg.scene.num_envs = args.courts
    cfg.seed = args.seed
    if args.device is not None:
        cfg.sim.device = args.device
    if args.player_cfg:
        cfg.observations.player_0 = deployed_observations(args.player_cfg, 0, args.mixed_rally, args.continuous_residual)
        cfg.observations.player_1 = deployed_observations(args.player_cfg, 1, args.mixed_rally, args.continuous_residual)
    sim = IncomingEnv(cfg)
    try:
        rewards = dict(event_bonuses=True, reference_pose_weight=.6, fall_penalty=.5,
                       launch_up_reward_weight=1., net_height_penalty_weight=.25, residual_clip_rad=.3)
        if args.reward_config:
            rewards = json.loads(args.reward_config.read_text())["rewards"]
        if args.mixed_rally:
            rewards.setdefault("racket_approach_weight", .5)
            rewards["shot_shaping_scale"] = .25
            if not rewards.get("reference_pose_body_only", False):
                rewards["reference_pose_weight"] = 0.
        env = ReceivePolicyEnv(sim, **rewards)
        runner_cfg = RslRlOnPolicyRunnerCfg(
            num_steps_per_env=24, max_iterations=args.updates, save_interval=10, seed=args.seed,
            device=env.device, experiment_name="receive_mid20", logger="tensorboard",
            obs_groups={"policy": ["policy"], "critic": ["policy"]},
            policy=RslRlPpoActorCriticCfg(
                init_noise_std=.35, noise_std_type="log", actor_obs_normalization=True,
                critic_obs_normalization=True, actor_hidden_dims=[128,128], critic_hidden_dims=[128,128],
                activation="elu"),
            algorithm=RslRlPpoAlgorithmCfg(
                value_loss_coef=1., use_clipped_value_loss=True, clip_param=.2, entropy_coef=.001,
                num_learning_epochs=4, num_mini_batches=4, learning_rate=3e-4, schedule="adaptive",
                gamma=.99, lam=.95, desired_kl=.01, max_grad_norm=1.),
        ).to_dict()
        evaluation_seed = args.seed + 1000
        save_json(args.output / "config.json", {
            "task": "mixed_rally_mid20" if args.mixed_rally else "receive_mid20",
            "seed": args.seed, "evaluation_seed": evaluation_seed, "courts": args.courts,
            "reference": str(args.reference), "anchor_frame": 20, "anchor_sweet_xyz": sim.anchor_sweet_xyz,
            "contact_x_court_m": sim.contact_x, "feed_bank": sim.feeds.cpu().tolist(), "physics_dt": sim.physics_dt,
            "step_dt": sim.step_dt, "recovery_seconds": sim.recovery_seconds, "rewards": rewards, "runner": runner_cfg,
            "resume": str(args.resume) if args.resume else None,
            "player_cfg": str(args.player_cfg) if args.player_cfg else None,
            "upper_action_clip": args.upper_clip if args.player_cfg else None,
            "leg_action_clip": args.leg_clip if args.player_cfg else None,
            "max_feeds_per_episode": MAX_FEEDS if args.multi_feed else 1,
            "wide_incoming_bank": args.multi_feed,
            "official_serve_layout": args.official_serve_layout,
            "expanded_feed_probability": args.expanded_feed_probability,
            "receive_spawn_radius_m": args.receive_spawn_radius,
            "receive_target_jitter_m": args.receive_target_jitter if args.receive_spawn_radius else 0.,
            "receive_target_jitter_is_radial": bool(args.receive_spawn_radius and args.receive_target_jitter > .35),
            "receive_prefer_long_flight": args.receive_prefer_long_flight,
            "receive_outlier_probability": args.receive_outlier_probability if args.receive_spawn_radius else 0.,
            "receive_sampler": "court_conditioned_ballistic" if args.receive_spawn_radius else "fixed_position_bank",
            "expanded_feed_bank": sim.expanded_feeds.cpu().tolist() if sim.expanded_feeds is not None else [],
            "continuous_residual": args.continuous_residual,
            "obs_dim": env.get_observations()["policy"].shape[1],
            "mixed_rally": ({"serve_probability": SERVE_PROBABILITY, "vertical_drop_height_m": 2.2,
                             "opponent_x_range_m": OPPONENT_X_RANGE, "opponent_y_range_m": OPPONENT_Y_RANGE,
                             "opponent_resampling": "every_feed" if args.multi_feed else "episode_reset",
                             "placement_weight": PLACEMENT_WEIGHT,
                             "placement_saturation_m": PLACEMENT_SATURATION_M,
                             "placement_event": "first_actual_net_crossing",
                             "opponent_snapshot": "first_legal_hit",
                             "racket_approach_clock": ("vertical_eta" if args.legacy_approach_clock else "reference_phase_eta")}
                            if args.mixed_rally else None),
        })
        if not (args.benchmark or args.resume or args.check_mixed_config):
            baseline = evaluate(env, None, evaluation_seed)
            save_json(args.output / "metrics.json", {"reference_only": baseline})
            print("REFERENCE_ONLY", baseline, flush=True)
        else:
            baseline = None
        env.reset(args.seed)
        runner = ServeOnPolicyRunner(env, deepcopy(runner_cfg), str(args.output / "ppo"), device=env.device)
        if args.resume:
            if args.mixed_rally and not args.continue_mixed:
                load_with_opponent_input(runner, args.resume)
            else:
                runner.load(str(args.resume), load_optimizer=args.continue_mixed)
                runner.current_learning_iteration += 1
        if args.record_mixed_rollout or args.check_residual_clip:
            if not (args.mixed_rally and args.resume and args.updates == 0):
                raise ValueError("Mixed diagnostics require a mixed checkpoint and zero updates")
            if args.check_residual_clip:
                from check_receive_clip import check_receive_clip

                check_receive_clip(env, runner, args, save_json, RALLY_CLOCK_INDEX, IDLE_CLOCK)
            else:
                from record_mixed_rollout import record_mixed_rollout

                record_mixed_rollout(env, runner.get_inference_policy(device=env.device), args, save_json)
            return
        if args.check_mixed_config:
            with torch.inference_mode():
                modes = sim.serve_round.clone()
                observations = env.get_observations()
                assert observations["policy"].shape == (args.courts, 123)
                assert modes.any() and (~modes).any()
                assert (sim.last_hitter[modes] == -1).all()
                assert (sim.last_hitter[~modes] == 1 - sim.opening_side[~modes]).all()
                assert (sim._shuttle.data.root_lin_vel_w[modes] == 0.).all()
                if args.official_serve_layout:
                    drop = sim.tensor(sim.cfg.events.reset_shuttle_pose.params["canonical_position"])
                    origins = sim.scene.env_origins
                    ball = sim._shuttle.data.root_pos_w - origins
                    root = sim.opening([robot.data.root_pos_w for robot in sim.robots]) - origins
                    for side in (0, 1):
                        serving = modes & (sim.opening_side == side)
                        receiving = ~modes & (sim.opening_side == side)
                        assert serving.any() and receiving.any()
                        sign = 1 - 2 * side
                        mirrored_drop = drop * sim.tensor([sign, sign, 1.])
                        torch.testing.assert_close(ball[serving], mirrored_drop.expand(int(serving.sum()), -1), atol=5e-5, rtol=0.)
                        expected = sim.start_pos[side] + mirrored_drop * sim.tensor([1., 1., 0.])
                        torch.testing.assert_close(root[serving], expected.expand(int(serving.sum()), -1), atol=5e-5, rtol=0.)
                        if args.receive_spawn_radius:
                            spread = (root[receiving, :2] - expected[:2]).norm(dim=1)
                            assert (spread <= args.receive_spawn_radius + 1e-4).all()
                            assert (spread > args.receive_spawn_radius * .5).any()
                            assert (ball[receiving, 0] * sign > 0.).all()
                        else:
                            expected = sim.start_pos[side] + sim.tensor([sign * sim.contact_x, 0., 0.])
                            torch.testing.assert_close(root[receiving], expected.expand(int(receiving.sum()), -1), atol=5e-5, rtol=0.)
                opponent_xy = observations["policy"][:, 121:123]
                assert (opponent_xy[:, 0] >= OPPONENT_X_RANGE[0] - 1e-4).all(), opponent_xy
                assert (opponent_xy[:, 0] <= OPPONENT_X_RANGE[1] + 1e-4).all(), opponent_xy
                if args.resume and not args.continue_mixed:
                    for name in ("actor.0.weight", "critic.0.weight"):
                        assert not runner.alg.policy.state_dict()[name][:, 121:].any()
                # Exercise event settlement without needing an untrained policy to hit a ball.
                sim.net_flight[:2] = sim.tensor([[.02, 0., 1.7, 5., 0., -1.],
                                               [.02, 2.85, 1.7, 5., 0., -1.]])
                sim.opponent_at_hit[:2] = sim.tensor([[5.2, 1.9], [5.2, 1.9]])
                no_landing = torch.zeros_like(sim.legal_hit)
                crossing = no_landing.clone()
                crossing[:2] = True
                checked = env.extra_reward_terms(no_landing, crossing, {})["placement_distance"]
                assert 0. < checked[0] <= PLACEMENT_WEIGHT
                assert checked[1] == 0.
                assert not env.extra_reward_terms(no_landing, no_landing, {})["placement_distance"].any()
                upright_report = {}
                if env.post_hit_upright_per_second:
                    sim.legal_hit[:4] = sim.tensor([1, 0, 1, 1]).bool()
                    sim.fell[:4] = sim.tensor([0, 0, 1, 0]).bool()
                    sim.hit_age[:4] = 0
                    sim.age[:4] = sim.tensor([0, 0, 0, sim.recovery_steps]).long()
                    standing = env.post_hit_upright_reward(sim.legal_hit)[:4]
                    per_step = env.post_hit_upright_per_second * sim.step_dt
                    expected = [per_step, per_step, 0., per_step] if env.upright_all_steps else [per_step, 0., 0., 0.]
                    torch.testing.assert_close(standing, sim.tensor(expected))
                    upright_report["upright_standing_no_contact_fallen_expired"] = standing.tolist()
                gravity = sim.tensor([[0., 0., -.8], [0., 0., -.8]])
                hit = sim.tensor([0, 1]).bool()
                low, tilt = env.balance_penalties(sim.tensor([.45, .45]), gravity, hit)
                scale = -sim.step_dt * env.recovery_balance_scale
                expected = sim.tensor([scale * .2 if env.balance_all_steps else 0., scale * .2])
                torch.testing.assert_close(low, expected)
                torch.testing.assert_close(tilt, expected * (2. if env.task_rewards else 1.))
                upright_report["balance_no_contact_and_contact"] = {"low_root": low.tolist(), "tilt": tilt.tolist()}
                env.reset(args.seed)
                observations = env.get_observations()
                policy = runner.get_inference_policy(device=env.device)
                if args.continuous_residual:
                    initial = observations["policy"]
                    idle = initial[:, RALLY_CLOCK_INDEX] == IDLE_CLOCK
                    assert idle.any()
                    probe = torch.full((args.courts, env.num_actions), .25, device=env.device)
                    target = initial[:, 46:69] + probe * sim.residual_scale
                    torch.testing.assert_close(env.residual_for_step(initial, probe)[idle], probe[idle])
                    active_side = sim.opening_side.clone()
                    _, _, _, probe_extras = env.step(probe)
                    # On a settling tick the reset event has already cleared the PD action buffer.
                    still_on_same_shot = ~probe_extras["serve"]["finished"]
                    for side, term in enumerate(sim.action_terms):
                        sample = idle & (active_side == side) & still_on_same_shot
                        assert sample.any()
                        actual = term.raw_actions * term._scale + term._offset
                        torch.testing.assert_close(actual[sample], target[sample])
                    env.reset(args.seed)
                    observations = env.get_observations()
                clock_checked = torch.zeros_like(modes)
                for _ in range(24):
                    current, _, eta, pose_error, *_ = env.features()
                    clock = current[:, RALLY_CLOCK_INDEX]
                    active = clock != IDLE_CLOCK
                    if args.legacy_approach_clock:
                        expected_eta, _, _ = env.intercept_features(sim._shuttle.data.root_pos_w, sim._shuttle.data.root_lin_vel_w)
                        assert torch.equal(eta, expected_eta)
                    else:
                        assert torch.equal(eta, clock)
                        assert not torch.exp(-eta[~active].square() / .14 ** 2).any()
                    clock_checked |= active
                    observations, reward, _, extras = env.step(policy(observations))
                    assert torch.isfinite(reward).all()
                    if env.reference_pose_mask is not None:
                        expected = current[:, :env.num_actions][:, env.reference_pose_mask].square().mean(1)
                        torch.testing.assert_close(pose_error, expected)
                        expected_reward = sim.step_dt * env.reference_pose_weight * torch.exp(-expected / .04)
                        torch.testing.assert_close(extras["reward_terms"]["reference_pose"], expected_reward)
                    if env.post_hit_upright_per_second:
                        name = "duration_s" if env.upright_all_steps else "post_hit_upright"
                        assert name in extras["reward_terms"]
                        if env.upright_all_steps:
                            assert "post_hit_upright" not in extras["reward_terms"]
                        assert "over_net" in extras["reward_terms"] and "in_court" in extras["reward_terms"]
                        if env.racket_approach_weight == 0.:
                            assert not extras["reward_terms"]["racket_approach"].any()
                if not args.continuous_residual:
                    assert (clock_checked & modes).any() and (clock_checked & ~modes).any()
                report = {"courts": args.courts, "vertical_serves": int(modes.sum()),
                          "incoming_returns": int((~modes).sum()), "obs_dim": 123,
                          "official_serve_layout_checked": args.official_serve_layout,
                          "receive_spawn_radius_m": args.receive_spawn_radius,
                          "next_iteration": runner.current_learning_iteration, "ppo_updates": 0,
                          "clock_checked_serves": int((clock_checked & modes).sum()),
                          "clock_checked_returns": int((clock_checked & ~modes).sum()),
                          "in_bounds_crossing_bonus": float(checked[0]), "out_of_bounds_crossing_bonus": float(checked[1]),
                          "repeat_bonus": 0., **upright_report}
                if env.reference_pose_mask is not None:
                    report["reference_pose_joints"] = [name for name, included in
                                                       zip(sim.robots[0].joint_names, env.reference_pose_mask.tolist(), strict=True)
                                                       if included]
                    report["reference_pose_weight"] = env.reference_pose_weight
                report["raw_clip_by_joint"] = dict(zip(sim.robots[0].joint_names, env.residual_clip.tolist(), strict=True))
                report["racket_approach_weight"] = env.racket_approach_weight
                if env.sweet_window is not None:
                    window = SweetSpotWindow(sim.closest.new_zeros(3), sim.step_dt, env.sweet_window.weight)
                    idle, active = sim.tensor([0, 0, 0]).bool(), sim.tensor([1, 1, 1]).bool()
                    window.sample(sim.tensor([.06, IDLE_CLOCK, .12]), sim.tensor([.05, .01, .01]), idle)
                    assert window.started.tolist() == [True, False, False]
                    first = window.settle(idle, active)
                    torch.testing.assert_close(first, sim.tensor([env.sweet_window.weight * .77880078, 0., 0.]))
                    assert not window.settle(active, active).any()
                    window.reset(active)
                    window.sample(sim.tensor([.06, IDLE_CLOCK, .12]), sim.tensor([.05, .01, .01]), idle)
                    for _ in range(8):
                        window.sample(sim.tensor([.4, IDLE_CLOCK, .12]), sim.tensor([.06, .01, .01]), idle)
                    torch.testing.assert_close(window.settle(idle, idle), first)
                    report.update(sweet_spot_window_weight=env.sweet_window.weight,
                                  sweet_spot_window_half_width_s=env.sweet_window.half_width_s,
                                  sweet_spot_once_per_shot=True, sweet_spot_clock_frozen=True)
                    if env.sweet_receive_predict is not None:
                        wide = SweetSpotWindow(sim.closest.new_zeros(3), sim.step_dt, env.sweet_window.weight,
                                               env.sweet_window.half_width_s)
                        half = wide.half_width_s
                        wide.sample(sim.tensor([IDLE_CLOCK] * 3), sim.tensor([0., .05, .01]), idle,
                                    forecast=sim.tensor([half - .05, half - .01, half + .01]))
                        assert wide.started.tolist() == [True, True, False]
                        assert not wide.swing.any()
                        scores = wide.settle(idle, sim.tensor([1, 0, 1]).bool())
                        torch.testing.assert_close(scores, sim.tensor([env.sweet_window.weight, 0., 0.]))
                        report["sweet_spot_opens_before_swing"] = True
                if env.support is not None and env.move_absolute_weight:
                    assert env.support_views is not None and env.support.has_center.any()
                    distance = sim.tensor([.20, .25, .50, 1., 1.5, 2., 2.])
                    flags = sim.tensor([1, 1, 1, 1, 1, 1, 0]).bool()
                    penalty = receive_absolute_distance_penalty(distance, flags, sim.step_dt,
                                                                env.move_absolute_weight, env.move_absolute_scale_m)
                    assert penalty[0] == penalty[1] == penalty[-1] == 0.
                    assert (penalty[2:6].diff() < 0.).all() and (penalty[2:6] < 0.).all()
                    report.update(receive_foot_contact_checked=True, move_absolute_weight=env.move_absolute_weight,
                                  move_absolute_scale_m=env.move_absolute_scale_m,
                                  move_prediction_seconds=env.move_prediction_seconds,
                                  receive_stop_weight=env.receive_stop_weight, fall_penalty=env.fall_penalty)
                elif env.support is not None and env.move_progress_weight:
                    assert env.support_views is not None and env.support.has_center.any()
                    center = sim.tensor([[1.8, 0.], [1.5, 0.], [.30, 0.], [.20, 0.], [1.8, 0.]])
                    following = sim.tensor([[1.5, 0.], [1.8, 0.], [.20, 0.], [.10, 0.], [1.5, 0.]])
                    goals = torch.zeros_like(center)
                    flags = sim.tensor([1, 1, 1, 1, 0]).bool()
                    progress = receive_movement_progress(center, following, goals, flags, env.move_progress_weight)
                    torch.testing.assert_close(progress, sim.tensor([.30, -.30, .05, 0., 0.]) * env.move_progress_weight)
                    assert not receive_movement_progress(center, center, goals, flags, env.move_progress_weight).any()
                    report.update(receive_foot_contact_checked=True, move_progress_weight=env.move_progress_weight,
                                  move_prediction_seconds=env.move_prediction_seconds,
                                  receive_stop_weight=env.receive_stop_weight, fall_penalty=env.fall_penalty)
                elif env.support is not None:
                    assert env.support_views is not None and env.support.has_center.any()
                    sample_distance = sim.tensor([.20, .50, 1., .20, 2.])
                    move, stop = receive_movement_penalties(
                        sample_distance, sim.tensor([1., 1., 1., .30, 1.]),
                        sim.tensor([1, 1, 1, 1, 0]).bool(), sim.tensor([0.] * 5),
                        sim.tensor([1.5] * 5), sim.step_dt, env.move_toward_weight, env.receive_stop_weight)
                    assert move[0] == move[3] == move[4] == 0. and move[2] < move[1] < 0.
                    torch.testing.assert_close(stop[0], sim.tensor(-sim.step_dt * env.receive_stop_weight))
                    assert not stop[1:].any()
                    report.update(receive_foot_contact_checked=True, move_toward_weight=env.move_toward_weight,
                                  receive_stop_weight=env.receive_stop_weight, fall_penalty=env.fall_penalty)
                if env.motion_smoothness:
                    frozen = torch.zeros((1, 2, env.num_actions), device=env.device)
                    moved = frozen.clone()
                    moved[:, 0] = .08
                    moved[:, 1] = 1.
                    penalty = env.joint_motion_penalties(frozen, moved)
                    torch.testing.assert_close(penalty["joint_angle_change"], sim.tensor([-sim.step_dt * env.joint_angle_change_weight]))
                    torch.testing.assert_close(penalty["joint_velocity_change"], sim.tensor([-sim.step_dt * env.joint_velocity_change_weight]))
                    report["joint_motion_smoothness"] = {name: value.item() for name, value in penalty.items()}
                if args.continuous_residual:
                    report["idle_residual_pd_checked_courts"] = int(idle.sum())
                if args.multi_feed:
                    assert env.reference_pose_weight == rewards["reference_pose_weight"]
                    env.reset(args.seed)
                    root_before = sim.opening([robot.data.root_pos_w for robot in sim.robots])[:1].clone()
                    side_before = sim.opening_side[0].clone()
                    old_opponent_xy = env.get_observations()["policy"][0, 121:123].clone()
                    opponent_at_hit = old_opponent_xy * (1 - 2 * side_before)
                    sim.opponent_at_hit[0] = opponent_at_hit
                    sim.shot_number[2] = MAX_FEEDS
                    sim.rally_resolved[:3] = True
                    sim.legal_hit[:3] = True
                    sim.over_net[[0, 2]] = True
                    sim.in_court[[0, 2]] = True
                    sim.age[[0, 2]] = sim.recovery_steps
                    if env.motion_smoothness:
                        motion_before = sim.joint_motion()
                    next_observations, _, terminated, extras = env.step(policy(env.get_observations()))
                    assert terminated[:3].tolist() == [False, True, True]
                    assert extras["sequence"]["all_five_success"][2]
                    assert sim.shot_number[0] == 2 and not sim.serve_round[0]
                    assert sim.opening_side[0] == side_before and sim.last_hitter[0] == 1 - side_before
                    root_after = sim.opening([robot.data.root_pos_w for robot in sim.robots])[:1]
                    torch.testing.assert_close(root_after, root_before, atol=.05, rtol=0.)
                    if args.receive_spawn_radius:
                        target = sim.receive_target_xy[0]
                        canonical_root = (root_after[0, :2] - sim.scene.env_origins[0, :2]) * (1 - 2 * side_before)
                        reach = (target - canonical_root).norm()
                        if sim.receive_outlier[0]:
                            assert sim.receive_target_offset_xy[0].norm() >= .60
                        elif args.receive_target_jitter > .35:
                            assert sim.receive_target_offset_xy[0].norm() <= args.receive_target_jitter + 1e-4
                        else:
                            assert .25 < float(reach) < 1.2
                        report["next_feed_relative_to_current_robot_checked"] = True
                    new_opponent_xy = next_observations["policy"][0, 121:123]
                    assert not torch.allclose(new_opponent_xy, old_opponent_xy)
                    assert OPPONENT_X_RANGE[0] - 1e-4 <= new_opponent_xy[0] <= OPPONENT_X_RANGE[1] + 1e-4
                    assert OPPONENT_Y_RANGE[0] - 1e-4 <= new_opponent_xy[1] <= OPPONENT_Y_RANGE[1] + 1e-4
                    torch.testing.assert_close(sim.finished_opponent_at_hit[0], opponent_at_hit)
                    if env.motion_smoothness:
                        terms = extras["reward_terms"]
                        assert "action_smoothness" not in terms
                        expected = env.joint_motion_penalties(motion_before, sim.finished_joint_motion)
                        for name, value in expected.items():
                            torch.testing.assert_close(terms[name][:3], value[:3])
                        report["joint_motion_cross_feed_checked"] = True
                    assert extras["reward_terms"]["in_court"][0] == env.in_court_reward
                    first_bonus = float(extras["reward_terms"]["in_court"][0])
                    sim.rally_resolved[0] = True
                    sim.legal_hit[0] = True
                    sim.over_net[0] = True
                    sim.in_court[0] = True
                    sim.age[0] = sim.recovery_steps - 1
                    assert not sim.shot_reset_ready(sim.ids[:1]).item()
                    _, _, terminated, extras = env.step(policy(env.get_observations()))
                    assert not terminated[0] and sim.shot_number[0] == 3
                    second_bonus = float(extras["reward_terms"]["in_court"][0])
                    assert second_bonus == first_bonus
                    sim.rally_resolved[0] = True
                    _, _, terminated, extras = env.step(policy(env.get_observations()))
                    assert terminated[0] and extras["sequence"]["attempted"][0] == 3
                    assert extras["sequence"]["successful"][0] == 2
                    sample = sequence_shot_logs(sim.tensor([1, 3, 5]).long(), sim.tensor([0, 2, 5]).long())
                    assert sample["Sequence/shot_2/reached"].tolist() == [0., 1., 1.]
                    assert sample["Sequence/shot_3/success_given_reached"].tolist() == [0., 1.]
                    assert sample["Sequence/shot_5/success_given_reached"].tolist() == [1.]
                    assert "Sequence/shot_4/success_given_reached" not in extras["log"]
                    torch.testing.assert_close(extras["log"]["Sequence/over_net_rate"], sim.tensor([2. / 3.]))
                    torch.testing.assert_close(extras["log"]["Sequence/in_court_rate"], sim.tensor([2. / 3.]))
                    torch.testing.assert_close(extras["log"]["Sequence/upright_after_hit_total_s"],
                                               sim.tensor([2. * sim.recovery_seconds]))
                    report.update(max_feeds=MAX_FEEDS, wide_feed_count=len(sim.feeds),
                                  reference_pose_weight=env.reference_pose_weight,
                                  success_continues=True, first_failure_ends=True, fifth_success_ends=True,
                                  per_shot_landing_bonus=[first_bonus, second_bonus],
                                  recovery_seconds=sim.recovery_seconds, sequence_shot_metrics_checked=True,
                                  opponent_resampling="every_feed", opponent_xy_before=old_opponent_xy.tolist(),
                                  opponent_xy_after=new_opponent_xy.tolist())
                save_json(args.output / "interface-check.json", report)
                print("MIXED_CONFIG_OK", report, flush=True)
                return
        print("PPO_START", args.courts, runner.current_learning_iteration, args.updates, flush=True)
        runner.learn(args.updates)
        if args.benchmark:
            return
        policy = runner.get_inference_policy(device=env.device)
        trained = (evaluate_sequences(env, policy, evaluation_seed) if args.multi_feed
                   else evaluate(env, policy, evaluation_seed))
        save_json(args.output / "metrics.json", {"reference_only": baseline, "trained": trained})
        print("TRAINING_COMPLETE", trained, flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    args = parser.parse_args()
    app = AppLauncher(args).app
    try:
        train(args)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()
