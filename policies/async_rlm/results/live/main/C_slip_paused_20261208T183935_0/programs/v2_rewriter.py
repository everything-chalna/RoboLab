def control(obs, state):
    p = obs.ee_pos
    if not state:
        state['phase'] = 'open'
        state['count'] = 0
        state['x'] = p[0]
        state['y'] = p[1]
    f = obs.images[0]
    sx = 0.0
    sy = 0.0
    n = 0
    for i in range(f.width * f.height):
        j = 3*i
        if f.pixels[j] > 150 and f.pixels[j+1] < 100 and f.pixels[j+2] < 100:
            sx += i % f.width + 0.5
            sy += i // f.width + 0.5
            n += 1
    if n and state['phase'] not in ('close', 'lift'):
        state['x'] = 0.2 + 0.6*sx/n/f.width
        state['y'] = -0.3 + 0.6*sy/n/f.height
    x = state['x']
    y = state['y']
    phase = state['phase']
    g = 0.0
    target = [p[0], p[1], p[2]]
    if phase == 'open':
        if obs.gripper_pos < 0.1:
            state['phase'] = 'approach'
    elif phase == 'approach':
        target = [x,y,0.08]
        if abs(p[0]-x) < 0.006 and abs(p[1]-y) < 0.006 and abs(p[2]-0.08) < 0.006:
            state['phase'] = 'descend'
    elif phase == 'descend':
        target = [x,y,0.02]
        if abs(p[0]-x) < 0.008 and abs(p[1]-y) < 0.008 and abs(p[2]-0.02) < 0.005:
            state['phase'] = 'close'
            state['count'] = 0
    elif phase == 'close':
        g = 1.0
        state['count'] += 1
        if state['count'] >= 12:
            if obs.gripper_pos < 0.85:
                state['phase'] = 'lift'
            else:
                state['phase'] = 'open'
    elif phase == 'lift':
        g = 1.0
        target = [x,y,0.25]
        if obs.gripper_pos > 0.9:
            state['phase'] = 'open'
    d = [target[i]-p[i] for i in range(3)]
    length = math.sqrt(sum(a*a for a in d))
    scale = min(1.0, 0.035/max(length,0.000001))
    return {'position':[p[i]+scale*d[i] for i in range(3)], 'quaternion_wxyz':list(obs.ee_quat), 'gripper':g}
