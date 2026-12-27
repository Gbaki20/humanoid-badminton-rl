import torch
WEIGHT=8.
SCALE_M=3.
def targets(court,ref):
    w=court.singles_half_width if court.use_singles_bounds else court.doubles_half_width
    return ref.new_tensor([[x,y] for x in (court.net_x,court.half_length) for y in (-w,w)])

def reset(env,ids):
    idx=torch.randint(4,(len(ids),),device=env.device,generator=env.corner_rng)
    env.corner_id[ids]=idx
    env.landing_target[ids]=env.corners[idx]
    env.landing_error[ids]=-1.
    env.sim.landing_xy[ids]=0.

def score(env,inside):
    dist=(env.sim.landing_xy-env.landing_target).norm(dim=1)
    env.landing_error.copy_(torch.where(inside,dist,env.landing_error))
    return WEIGHT*inside.float()*torch.exp(-dist/SCALE_M)
