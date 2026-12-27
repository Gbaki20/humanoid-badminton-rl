def summarize(x):
    out={}
    for name,low,high in [('Near',0,.6),('Medium',.6,1.),('Far',1.,1.5),('VeryFar',1.5,2.),('Extended',2.,2.5001)]:
        a=x[(x[:,10]>=low)&(x[:,10]<high)]
        out[name+'/episodes']=a.new_tensor(len(a))
        if not len(a):continue
        for col,tag in enumerate(('legal_hit','over_net','in_court','fall','end_stable')):
            out[name+'/'+tag]=a[:,col].mean()
        for col,tag in [(11,'feet_error_at_hit_m'),(12,'feet_error_at_eta_m')]:
            v=a[:,col]
            v=v[v>=0]
            if len(v):out[name+'/'+tag]=v.mean()
    valid=x[:,14]>=0
    if valid.any():
        out["Placement/error_m"]=x[valid,14].mean()
    out["Placement/within_1m"]=(valid & (x[:,14]<=1.)).float().mean()
    for i,name in enumerate(("front_neg_y","front_pos_y","back_neg_y","back_pos_y")):
        pick=x[:,13]==i
        if pick.any():
            out["Placement/"+name+"_in_court"]=x[pick,2].mean()
        if (pick & valid).any():
            out["Placement/"+name+"_error_m"]=x[pick & valid,14].mean()
    return out
