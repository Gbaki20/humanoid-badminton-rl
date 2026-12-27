import torch

CONFIG=dict(center_after_s=.20, center_radius_m=.25, center_speed_cap=1.25, center_progress_per_m=6.,
            recovery_weight=5., early_arrival_weight=20., early_radius_m=.35,
            early_speed_ms=2.0, early_time_s=.25, early_sigma_s=.20,
            arrival_threshold_s=.30, approach_weight=15., approach_reserve_s=.4, approach_cap_ms=3.)

def speed_score(along,required):
    return (along/required.clamp_min(1e-6)).clamp(0.,1.)

def speed_rewards(distance,along,speed,eta,hit,failed,dt):
    required=((distance-.15).clamp_min(0)/(eta-.40).clamp_min(.10)).clamp_max(3.)
    before=~hit & ~failed & (eta>0)
    approaching=before & (distance>.20)
    fade=(eta/.4).clamp(0.,1.)
    approach=15.*dt*speed_score(along,required)*approaching*fade
    early=20.*dt*torch.exp(-(distance/.35).square()-(speed/CONFIG['early_speed_ms']).square()-((eta-.25)/.2).square())*before
    return required,approaching,approach,early

def home_rewards(center,old_xy,xy,vel,omega,tilt,active,dt):
    diff=center-xy
    dist=diff.norm(dim=1)
    gap=(dist-.25).clamp_min(0.)
    prior=((center-old_xy).norm(dim=1)-.25).clamp_min(0.)
    progress=6.*(prior-gap)*active
    v_goal=diff/dist[:,None].clamp_min(1e-6)*(gap*2.).clamp_max(1.25)[:,None]
    recovery=5.*dt*active*torch.exp(-((vel-v_goal)/.8).square().sum(1)-omega/2.25-(tilt/.35).square())
    return progress,recovery,dist

def install(e):
    e.center=e.sim.scene.env_origins[:,:2]+e.reference.new_tensor([-.5*e.sim.cfg.court.half_length,0.])
    e.center_feet=e.center[:,None,:]+e.foot_offsets
    e.walk_stats=e.reference.new_zeros((e.num_envs,10))
    e.lift_ticks=torch.zeros_like(e.air_steps)
    e.lift_anchor=e.target_feet_xy.clone()

def reset(e,ids):
    e.walk_stats[ids]=0.
    e.lift_ticks[ids]=0
    e.lift_anchor[ids]=e.foot_xy()[ids]

def go_home(e):
    return e.hit & ((e.age-e.capture_step)>=round(.20/e.dt))

def observe_goal(e):
    return torch.cat((torch.where(go_home(e)[:,None],e.center,e.goal[:,:2]),e.goal[:,2:]),1)

def measure(e,had_hit,feet,contact,speed,eta,remaining,failed,home_dist,recovering):
    m=e.walk_stats
    active=~had_hit & ~failed
    # First frame entering the 35 cm disk; count late arrivals until contact.
    entered=active & (remaining<=.35) & (m[:,0]==0)
    m[:,0]=torch.where(entered,e.age.float(),m[:,0])
    m[:,1]=torch.where(active,torch.maximum(m[:,1],speed),m[:,1])
    m[:,2]=torch.where(e.hit & ~had_hit,speed,m[:,2])
    airborne=~contact & active[:,None]
    lift=airborne & (e.lift_ticks==0) & e.stance_seen
    e.lift_anchor.copy_(torch.where(lift[...,None],e.last_stance[...,:2],e.lift_anchor))
    landed=contact & (e.lift_ticks>=3) & ((feet[...,:2]-e.lift_anchor).norm(dim=-1)>=.07) & active[:,None]
    m[:,3]+=landed.float().sum(1)
    e.lift_ticks.copy_(torch.where(airborne & e.stance_seen,e.lift_ticks+1,0))
    first=(e.lift_ticks==3).any(1) & (m[:,4]==0)
    m[:,4]=torch.where(first,(e.age-2).float(),m[:,4])
    m[:,5]+=active.float()
    m[:,6]=torch.where(recovering & (m[:,8]==0),home_dist,m[:,6])
    m[:,7]=torch.where(recovering,home_dist,m[:,7])
    m[:,8]+=recovering.float()
    m[:,9]=e.hit.float()

def summary(x):
    # One row per shot; first columns hold distance and planned contact step.
    out={}
    for name,lo,hi in [('Movement',0.,float('inf')),('Near',0,.6),('Medium',.6,1.),('Far',1.,1.5),('VeryFar',1.5,2.),('Extended',2.,2.5001)]:
        a=x[(x[:,0]>=lo)&(x[:,0]<hi)]
        if not len(a):continue
        m=a[:,2:]
        lead=(a[:,1]-m[:,0])*.02
        arrived=m[:,0]>0
        home=m[:,8]>0
        hit=m[:,9]>0
        took=m[:,4]>0
        for k,v in dict(arrival_lead_s=lead[arrived],arrival_rate=arrived.float(),
                early_arrival_rate=(arrived & (lead>=.30-1e-6)).float(),
                speed_at_hit=m[hit,2],peak_speed=m[:,1],
                step_frequency=m[:,3]/(.02*m[:,5].clamp_min(1)),
                first_step_delay=m[took,4]*.02,first_step_rate=took.float(),
                return_progress_m=(m[:,6]-m[:,7])[home],center_error_m=m[home,7],
                center_within_25cm=(m[home,7]<=.25).float()).items():
            if v.numel():out[name+'/'+k]=v.mean()
    return out
