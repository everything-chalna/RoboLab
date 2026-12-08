def control(obs, state):
    x,y,z=obs.ee_pos
    frame=obs.images[0]
    sx=0.0
    sy=0.0
    n=0
    for r in range(frame.height):
        for c in range(frame.width):
            i=3*(r*frame.width+c)
            if frame.pixels[i]>150 and frame.pixels[i+1]<100 and frame.pixels[i+2]<100:
                sx+=c+0.5
                sy+=r+0.5
                n+=1
    if n:
        state['cube']=[0.2+sx/n*0.6/frame.width,-0.3+sy/n*0.6/frame.height]
    cx,cy=state.get('cube',[x,y])
    phase=state.get('phase','approach')
    g=0.0
    if phase=='approach':
        target=[cx,cy,0.08]
        if abs(x-cx)<0.008 and abs(y-cy)<0.008 and abs(z-0.08)<0.008:
            state['phase']='descend'
    elif phase=='descend':
        target=[cx,cy,0.02]
        if abs(x-cx)<0.008 and abs(y-cy)<0.008 and abs(z-0.02)<0.008:
            state['phase']='close'
            state['close_tick']=obs.tick
    elif phase=='close':
        target=[cx,cy,0.02]
        g=1.0
        if obs.tick-state['close_tick']>12:
            state['phase']='lift'
    else:
        target=[x,y,0.22]
        g=1.0
    delta=[target[0]-x,target[1]-y,target[2]-z]
    d=math.sqrt(sum(t*t for t in delta))
    s=min(1.0,0.035/max(d,0.000001))
    return {'position':[x+delta[0]*s,y+delta[1]*s,z+delta[2]*s],'quaternion_wxyz':list(obs.ee_quat),'gripper':g}
