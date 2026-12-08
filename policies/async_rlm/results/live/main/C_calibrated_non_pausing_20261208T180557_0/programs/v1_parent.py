def control(obs, state):
    p = obs.ee_pos
    if 'cube' not in state:
        state['cube'] = [0.55, 0.09999999999999998, 0.02]
        state['phase'] = 0
    phase = state['phase']
    if phase == 0:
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
            state['cube'] = [0.2+sx/n*0.6/f.width,-0.3+sy/n*0.6/f.height,0.02]
    cube = state['cube']
    g = 0.0
    if phase == 0:
        target = [cube[0],cube[1],0.08]
        if abs(p[0]-cube[0])<0.005 and abs(p[1]-cube[1])<0.005 and abs(p[2]-0.08)<0.005:
            state['phase'] = 1
    elif phase == 1:
        target = cube
        if abs(p[2]-cube[2])<0.005:
            state['phase'] = 2
            state['close_tick'] = obs.tick
    elif phase == 2:
        target = cube
        g = 1.0
        if obs.tick-state['close_tick']>15:
            state['phase'] = 3
    else:
        target = [cube[0],cube[1],0.22]
        g = 1.0
    delta = [target[i]-p[i] for i in range(3)]
    length = math.sqrt(sum(d*d for d in delta))
    scale = min(1.0,0.04/max(length,0.000001))
    return {'position':[p[i]+delta[i]*scale for i in range(3)], 'quaternion_wxyz':list(obs.ee_quat), 'gripper':g}
