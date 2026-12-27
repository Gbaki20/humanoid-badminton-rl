import torch
CONFIG=dict(probability=.15,seed=80144,root_xy=[-2.7,.69],height_limit=1.15,
            drop=[-2.55,0.,2.2],evaluation='existing receive-only tests unchanged')
def install(e):
    sim=e.sim
    x=-.5*sim.cfg.court.half_length+.8
    assert abs(x+2.55)<1e-5 and abs(sim.cfg.max_serve_height-1.15)<1e-6
    dt=sim.physics_dt
    z,v=2.2,0.
    for k in range(2000):
        v+=dt*(sim.cfg.gravity_z-sim._drag_k/sim._mass*abs(v)*v)
        if z+dt*v<=.9:
            eta=k*dt+(.9-z)/v
            break
        z+=dt*v
    assert .50<eta<.60
    e.serve_ball=e.reference.new_tensor([x,0.,2.2,0.,0.,0.,x,0.,.9,eta])
    e.serve_root=e.reference.new_tensor(CONFIG['root_xy'])
    e.serve_rng=torch.Generator(device=e.device).manual_seed(CONFIG['seed'])
    e.is_serve=torch.zeros(e.num_envs,dtype=torch.bool,device=e.device)
def mix(e,ids,sample):
    mask=torch.zeros_like(ids,dtype=torch.bool) if e.evaluating else torch.rand(len(ids),generator=e.serve_rng,device=e.device)<CONFIG['probability']
    e.is_serve[ids]=mask
    row=torch.cat((e.serve_ball,e.serve_root+e.nominal_center_offset))
    return torch.where(mask[:,None],row,sample)
def log_rows(rows):
    serve,first=rows[:,0].bool(),rows[:,1].bool()
    for name,mask in [('Serve',serve),('Receive',~serve),('FirstReceive',first&~serve),('FollowReceive',~first)]:
        r=rows[mask]
        yield name+'/count',len(r)
        if len(r):
            for i,key in enumerate(['legal_hit','over_net','in_court','fall','success','height_fault','double_hit'],2):
                if key!='height_fault' or name=='Serve':
                    yield name+'/'+key,r[:,i].mean().item()
    if first.any():yield 'Sequence/serve_fraction',serve[first].float().mean().item()

    speed=rows[:,9]/rows[:,10].clamp_min(.001)
    for label,lo,hi in [('lt0p5',0,.5),('0p5_1',.5,1.),('1_1p5',1.,1.5),('1p5_2',1.5,2.),('ge2',2.,float('inf'))]:
        keep=(~serve)&(speed>=lo)&(speed<hi)
        r=rows[keep]
        prefix='RequiredSpeed/'+label+'/'
        yield prefix+'count',len(r)
        if len(r):
            for k,i in [('legal_hit',2),('over_net',3),('in_court',4),('fall',5),('success',6),('distance_m',9),('eta_s',10),('arrival_rate',11)]:
                yield prefix+k,r[:,i].mean().item()
