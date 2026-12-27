import torch, numpy as np
from pathlib import Path
PROB=[.05,.10,.20,.30,.25,.10]
EDGES=[0.,.3,.6,1.,1.5,2.,2.5]
TRAIN=dict(distance_edges=[0,.6,1.5,2.5],distance_prob=[.2,.4,.4],
           eta=["original",[1,1.4],[.7,1],[.5,.7]],
           conditional_prob=[[.15,.15,.45,.25],[.15,.2,.55,.1],[.2,.55,.25,0.]],
           generation_seed=60144,mix_seed=70144,max_d_per_eta=2.1,per_new_tier=8000,
           follow_fallback="prefer same distance over same tier, then any feasible",
           speed_edges_ms=[0,.5,1,1.5,2,"inf"])
def choose(e,n):
    u=torch.rand((2,n),device=e.device,generator=e.mix_rng)
    group=(u[0,:,None]>=e.group_cdf).sum(1)
    tier=(u[1,:,None]>=e.tier_cdf[group]).sum(1).clamp_max(3)
    return group,tier

def install(e):
    e.fast=e.reference.new_tensor(np.load(Path(__file__).with_name('fast.npy')))
    e.mix_rng=torch.Generator(device=e.device).manual_seed(70144)
    e.group_cdf=e.reference.new_tensor([.2,.6])
    e.tier_cdf=e.reference.new_tensor(TRAIN["conditional_prob"]).cumsum(1)[:,:3]
    e.tier_cdf[2,2]=1.
    e.bands=e.reference.new_tensor(TRAIN["distance_edges"])
    e.train_pool=torch.cat((e.bank,e.fast.flatten(0,1)))
    pools=[]
    for x in (e.bank,*e.fast.unbind()):
        d=(x[:,None,6:8]-e.xyz[None,:,30,:2]-x[:,None,10:12]).norm(dim=2).amin(1)
        pools.append(torch.bucketize(d,e.bands[1:3],right=True))
    labels=torch.cat(pools)+3*torch.repeat_interleave(torch.arange(4,device=e.device),torch.tensor([len(e.bank)]+[e.fast.size(1)]*3,device=e.device))
    e.pool_order=labels.argsort()
    e.pool_bounds=torch.searchsorted(labels[e.pool_order],torch.arange(13,device=e.device))
    assert (e.pool_bounds.diff()[:11]>0).all()
    e.shot_no=torch.ones_like(e.side)
    e.good=torch.zeros_like(e.side)
    e.due=torch.full_like(e.side,-1)
    e.predicted=torch.zeros_like(e.hit)
    e.recovered=torch.zeros_like(e.hit)
    e.recovered_count=torch.zeros_like(e.side)
    e.rng5=torch.Generator(device=e.device).manual_seed(50144)
    e.edges=e.reference.new_tensor(EDGES)
    e.cdf=e.reference.new_tensor(PROB).cumsum(0)
    with np.load(Path(__file__).with_name("paired.npz")) as z:
        e.return_test=e.reference.new_tensor(z["mixed_test"])
    # uniform within each distance band at reset
    for key in ('bank','testbank','return_test'):
        x=getattr(e,key)
        d=(x[:,None,6:8]-e.xyz[None,:,30,:2]-x[:,None,10:12]).norm(dim=2).amin(1)
        ids=d.argsort()
        bounds=torch.searchsorted(d[ids],e.edges)
        assert (bounds[1:]>bounds[:-1]).all() and int(bounds[-1])==len(x)
        setattr(e,key+'_order',(ids,bounds))

def draw(e,ids):
    key='testbank' if e.evaluating else 'bank'
    order,bounds=getattr(e,key+'_order')
    u=torch.rand((2,len(ids)),device=e.device,generator=e.strike_rng)
    j=torch.searchsorted(e.cdf,u[0]).clamp_max(5)
    k=bounds[j]+(u[1]*(bounds[j+1]-bounds[j])).long()
    original=getattr(e,key)[order[k]]
    if e.evaluating:return original
    group,tier=choose(e,len(ids))
    c=tier*3+group
    a=e.pool_bounds[c]
    return e.train_pool[e.pool_order[a+(u[1]*(e.pool_bounds[c+1]-a)).long()]]

def follow(e,ids,start):
    # Physically valid incoming trajectories; reselect hand relative to actual stance.
    bank=e.return_test if e.evaluating else e.bank
    n=len(ids)
    b=bank[torch.randint(len(bank),(n,512),device=e.device,generator=e.strike_rng)]
    original=b
    if not e.evaluating:
        group,tier=choose(e,n)
        idx=torch.randint(e.fast.size(1),(n,512),device=e.device,generator=e.mix_rng)
        b=torch.where((tier==0)[:,None,None],b,e.fast[(tier-1).clamp_min(0)[:,None],idx])
        b=torch.cat((b,original[:,:128]),dim=1)
    goals=b[:,:,None,6:8]-e.xyz[None,None,:,30,:2]
    v=goals-start[:,None,None,:]
    dist=v.square().sum(3)
    hand=dist.argmin(2)
    ij=torch.arange(n,device=e.device)[:,None],torch.arange(b.size(1),device=e.device)[None,:],hand
    xy=goals[ij]
    vec=v[ij]
    d=vec.norm(dim=2)
    sec=(((torch.atan2(vec[:,:,1],vec[:,:,0])+torch.pi/8)/(torch.pi/4)).floor().long()%8)
    u=torch.rand((2,n),generator=e.rng5,device=e.device)
    j=torch.searchsorted(e.cdf,u[0]).clamp_max(5)
    match=(d>=e.edges[j,None])&(d<e.edges[j+1,None])
    direction=sec==(u[1]*8).long()[:,None]
    t=b[:,:,9]
    min_t=torch.where(d<.3,1.,torch.where(d<.6,1.1,torch.where(d<1.,1.2,torch.where(d<1.5,1.4,1.6))))
    timing=t>=min_t
    if not e.evaluating:
        timing=torch.where((tier==0)[:,None],timing,d<=2.1*t)
        timing[:,512:]=t[:,512:]>=min_t[:,512:]
        match=(d>=e.bands[group,None])&(d<e.bands[group+1,None])
    valid=((xy>=e.lower)&(xy<=e.upper)).all(2)&timing&(d<2.5)
    # First valid of requested cell, then same distance, then any valid.
    score=valid.float()*8+match.float()*2+direction.float()
    if not e.evaluating:score[:,512:]-=1.5
    pick=score.argmax(1)
    return b[torch.arange(n,device=e.device),pick],valid.any(1)

def advance(e,failed):
    sim=e.sim
    elapsed=e.age-e.capture_step
    fault=sim.double_hit_fault
    good=e.hit&e.over&e.inside&~fault
    ball=sim._shuttle.data.root_pos_w-sim.scene.env_origins
    opponent=(ball[:,0]>0)&(ball[:,2]<=.9)&(sim._shuttle.data.root_lin_vel_w[:,2]<0)
    # Wait for actual descent on opposite court; also handle early resolution.
    schedule=good&(e.due<0)&(opponent|sim.rally_resolved)
    delay=torch.randint(10,21,e.age.shape,generator=e.rng5,device=e.device)
    e.due.copy_(torch.where(schedule,e.age+delay,e.due))
    final=e.shot_no==5
    ready=good&torch.where(final,elapsed>=50,(e.due>=0)&(e.age>=e.due))
    timeout=(e.age>=e.episode_steps+200)&~ready&~failed
    bad=fault|(sim.rally_resolved&~good)|(e.over&~e.inside&~e.pending_shot)
    finish=failed|bad|timeout|ready
    success=ready&~failed&~bad
    return finish,success,timeout
