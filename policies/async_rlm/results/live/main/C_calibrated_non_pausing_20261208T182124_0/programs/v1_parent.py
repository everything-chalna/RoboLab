def control(obs, state):
    p = obs.ee_pos
    f = obs.images[0]
    sx = 0.0
    sy = 0.0
    n = 0
    for r in range(f.height):
        for c in range(f.width):
            i = 3*(r*f.width+c)
            if f.pixels[i]>150 and f.pixels[i+1]<100 and f.pixels[i+2]<100:
                sx += c+0.5
                sy += r+0.5
                n += 1
    if n:
        state['cube'] = [0.2+sx/n*0.6/f.width, -0.3+sy/n*0.6/f.height, 0.02]
    cube = state.get('cube', list(p))
    phase = state.get('phase', 0)
    g = 0.0
    target = [cube[0], cube[1], 0.02]
    if phase == 0:
        if abs(p[0]-cube[0])<0.008 and abs(p[1]-cube[1])<0.008 and abs(p[2]-0.02)<0.008:
            state['phase'] = 1
            state['close_tick'] = obs.tick
    elif phase == 1:
        g = 1.0
        if obs.tick-state['close_tick']>12 and obs.gripper_pos>0.4:
            state['phase'] = 2
            state['lift_xy'] = [p[0],p[1]]
    else:
        g = 1.0
        target = [state['lift_xy'][0],state['lift_xy'][1],0.20]
    d = [target[i]-p[i] for i in range(3)]
    norm = math.sqrt(sum(x*x for x in d))
    scale = min(1.0,0.03/max(norm,0.000001))
    return {'position':[p[i]+d[i]*scale for i in range(3)], 'quaternion_wxyz':list(obs.ee_quat), 'gripper':g}
