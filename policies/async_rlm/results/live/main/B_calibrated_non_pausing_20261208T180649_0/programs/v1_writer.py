def control(obs, state):
    if not state:
        state['phase'] = 0
        state['x'] = 0.55
        state['y'] = 0.09999999999999998
        state['count'] = 0
    p = obs.ee_pos
    phase = state['phase']
    if phase < 2:
        f = obs.images[0]
        sx = 0.0
        sy = 0.0
        n = 0
        for r in range(f.height):
            for c in range(f.width):
                i = 3*(r*f.width+c)
                if f.pixels[i] > 150 and f.pixels[i+1] < 100 and f.pixels[i+2] < 100:
                    sx += c+0.5
                    sy += r+0.5
                    n += 1
        if n:
            state['x'] = 0.2+0.6*sx/n/f.width
            state['y'] = -0.3+0.6*sy/n/f.height
    x = state['x']
    y = state['y']
    g = 0.0
    if phase == 0:
        target = [x, y, 0.20]
        if abs(p[0]-x)<0.005 and abs(p[1]-y)<0.005 and abs(p[2]-0.20)<0.005:
            state['phase'] = 1
    elif phase == 1:
        target = [x,y,0.02]
        if abs(p[0]-x)<0.008 and abs(p[1]-y)<0.008 and abs(p[2]-0.02)<0.005:
            state['phase'] = 2
            state['count'] = 0
    elif phase == 2:
        target = [x,y,0.02]
        g = 1.0
        state['count'] += 1
        if state['count'] >= 15:
            if obs.gripper_pos > 0.4 and obs.gripper_pos < 0.85:
                state['phase'] = 3
            else:
                state['phase'] = 0
    else:
        target = [x,y,0.20]
        g = 1.0
    d = [target[i]-p[i] for i in range(3)]
    norm = math.sqrt(sum(a*a for a in d))
    scale = min(1.0, 0.035/max(norm,0.000001))
    return {'position':[p[i]+scale*d[i] for i in range(3)], 'quaternion_wxyz':list(obs.ee_quat), 'gripper':g}
