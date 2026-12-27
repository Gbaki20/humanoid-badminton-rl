import curriculum
from movement_stage import speed_score
import torch, math

CONFIG=dict(move_fraction=.50, seed=90144, distance_m=[.5,3.], curriculum=curriculum.CONFIG,
            eta_bonus=15., speed_score='positive_along_over_required_clipped_0_1', eta_sigma_m=.35, task_split="fixed by court, evaluation all real",
            pd="shared original fore/backhand arm blend",distillation=False)

def install(e):
    e.drill_mask=torch.arange(e.num_envs,device=e.device)<round(CONFIG['move_fraction']*e.num_envs)
    e.drill_rng=torch.Generator(device=e.device).manual_seed(CONFIG['seed'])
    e.schedule=curriculum.Schedule(e.reference)
    e.eta_bonus_slot=e.reward_names.index('arrival_bonus')
    e.velocity_slot=e.reward_names.index('approach_velocity')
    e.keep_move=e.reference.new_tensor([float(i<18 or name=='approach_velocity')
                                       for i,name in enumerate(e.reward_names)])
    assert e.reward_names[17]=='upper_vel'

def mask(e):
    return torch.zeros_like(e.drill_mask) if e.evaluating else e.drill_mask

def draw(e,ids):
    # Sample distance and bearing first. Draw a legal starting point for that displacement.
    u=torch.rand((len(ids),6),device=e.device,generator=e.drill_rng)
    theta=u[:,0]*(2*math.pi)
    delta=(.5+2.5*u[:,1:2])*torch.stack((theta.cos(),theta.sin()),1)
    # Keep each target inside the player half, including the virtual racket point.
    offsets=e.xyz[:,30,:2]
    lo=e.lower+(-offsets.amin(0)).clamp_min(0.)
    hi=e.upper-offsets.amax(0).clamp_min(0.)
    low=torch.maximum(e.lower,lo-delta)
    high=torch.minimum(e.upper,hi-delta)
    start=low+(high-low)*u[:,2:4]
    target=start+delta
    # Pick the pose that the normal nearest-hand selector would retain.
    side=(delta@(offsets[0]-offsets[1])<0).long()
    point=target+offsets[side]
    speed=e.schedule.sample(u[:,4],u[:,5])
    eta=delta.norm(dim=1)/speed
    x=e.reference.new_zeros((len(ids),12))
    x[:,:3]=x.new_tensor([5.9,2.,.1]) # park unused shuttle on opposite side
    x[:,6:8]=point
    x[:,8]=.9
    x[:,9]=eta
    x[:,10:]=start
    return x

def reward(e,base,move,error,at,remaining,along,eta,failed):
    # Keep balance/footwork terms. No early braking, pose or shuttle outcome rewards.
    r=base*e.keep_move
    r[:,e.eta_bonus_slot]=CONFIG['eta_bonus']*torch.exp(-.5*(error/.35).square())*at
    target=(remaining/eta.clamp_min(.12)).clamp_max(3.)
    r[:,e.velocity_slot]=15*e.dt*speed_score(along,target)*(remaining>.2)*(eta>0)*~failed
    return torch.where(move[:,None],r,base)

def log_move(rows):
    for j,label in enumerate(['distance_m','required_ms','fell','within35_at_eta','return','eta_error_m','speed_at_eta','peak_speed']):
        x=rows[:,j]
        if j in (5,6): x=x[rows[:,2]==0]
        if len(x): yield 'MoveOnly/'+label,x.mean().item()
    yield 'MoveOnly/count',len(rows)
