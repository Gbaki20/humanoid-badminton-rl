"""Placement feedback based on free flight from the first actual net crossing."""

import torch


@torch.jit.script
def predict_unopposed_landing(position: torch.Tensor, velocity: torch.Tensor, drag: float, gravity: float,
                              landing_height: float):
    dt = .02
    landed = position[:, 2] <= landing_height
    result = position.clone()
    for _ in range(200):
        acceleration = -drag * torch.linalg.vector_norm(velocity, dim=1, keepdim=True) * velocity
        acceleration[:, 2] -= gravity
        velocity = velocity + acceleration * dt
        advanced = position + velocity * dt
        newly_landed = ~landed & (advanced[:, 2] <= landing_height)
        fraction = ((position[:, 2] - landing_height)
                    / (position[:, 2] - advanced[:, 2]).clamp_min(1e-6)).clamp(0., 1.)
        result = torch.where(newly_landed[:, None], torch.lerp(position, advanced, fraction[:, None]), result)
        landed |= newly_landed
        position = advanced
    return result, landed


def placement_bonus(landing, opponent_xy, inside, weight, saturation_distance):
    distance = torch.linalg.vector_norm(landing[:, :2] - opponent_xy, dim=1)
    return weight * (distance / saturation_distance).clamp_max(1.) * inside, distance
