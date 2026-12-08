def control(obs, state):
    f = obs.images[0]
    sx = 0.0
    sy = 0.0
    n = 0
    for r in range(f.height):
        for c in range(f.width):
            i = (r*f.width+c)*3
            if f.pixels[i] > 150 and f.pixels[i+1] < 100 and f.pixels[i+2] < 100:
                sx += c+0.5
                sy += r+0.5
                n += 1
    if n:
        state['cube'] = [0.2+sx/n*0.6/f.width, -0.3+sy/n*0.6/f.height]
    cube = state.get('cube', [0.55,0.1])
    p = obs.ee_pos
    phase = state.get('phase', 0)
    g = 0.0
    if phase == 0:
        dest = [cube[0],cube[1],0.12]
        if abs(p[0]-cube[0]) < 0.006 and abs(p[1]-cube[1]) < 0.006 and abs(p[2]-0.12)<0.006:
            state['phase'] = 1
    elif phase == 1:
        dest = [cube[0],cube[1],0.02]
        if abs(p[2]-0.02)<0.005:
            state['phase']=2
            state['close_tick']=obs.tick
    elif phase == 2:
        dest = [cube[0],cube[1],0.02]
        g = 1.0
        if obs.tick-state['close_tick']>12:
            state['phase']=3
    else:
        dest = [p[0],p[1],0.24]
        g = 1.0
    d = [dest[i]-p[i] for i in range(3)]
    norm = math.sqrt(sum(x*x for x in d))
    scale = min(1.0,0.04/max(norm,0.000001))
    return {'position':[p[i]+d[i]*scale for i in range(3)], 'quaternion_wxyz':list(obs.ee_quat),'gripper':g}
