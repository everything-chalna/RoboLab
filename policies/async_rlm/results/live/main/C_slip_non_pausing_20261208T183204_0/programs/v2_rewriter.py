def control(obs, state):
    p = obs.ee_pos
    f = obs.images[0]
    sx = 0.0
    sy = 0.0
    n = 0
    for j in range(f.width*f.height):
        k = j*3
        if f.pixels[k] > 150 and f.pixels[k+1] < 100 and f.pixels[k+2] < 100:
            sx += j % f.width + 0.5
            sy += j // f.width + 0.5
            n += 1
    if n:
        state['x'] = 0.2 + sx/n*0.6/f.width
        state['y'] = -0.3 + sy/n*0.6/f.height
    if 'phase' not in state:
        state['phase'] = 0
        state['count'] = 0
    x = state.get('x', p[0])
    y = state.get('y', p[1])
    phase = state['phase']
    g = 0.0
    z = 0.08
    if phase == 0:
        if abs(p[0]-x) < 0.005 and abs(p[1]-y) < 0.005 and abs(p[2]-z) < 0.005 and obs.gripper_pos < 0.1:
            state['phase'] = 1
    elif phase == 1:
        z = 0.02
        if abs(p[2]-z) < 0.004 and abs(p[0]-x) < 0.008 and abs(p[1]-y) < 0.008:
            state['phase'] = 2
            state['count'] = 0
    elif phase == 2:
        z = 0.02
        g = 1.0
        state['count'] += 1
        if state['count'] > 12:
            if obs.gripper_pos < 0.85:
                state['phase'] = 3
            else:
                state['phase'] = 0
    else:
        g = 1.0
        z = 0.24
        if obs.gripper_pos > 0.85:
            state['phase'] = 0
    d = [x-p[0], y-p[1], z-p[2]]
    norm = math.sqrt(sum(a*a for a in d))
    scale = min(1.0, 0.035/max(norm,0.000001))
    return {'position':[p[i]+d[i]*scale for i in range(3)], 'quaternion_wxyz':obs.ee_quat,'gripper':g}
