def control(obs, state):
    p = obs.ee_pos
    if 'phase' not in state:
        state['phase'] = 0
        state['cube'] = [0.55, 0.09999999999999998, 0.02]
    frame = obs.images[0]
    sx = 0.0
    sy = 0.0
    n = 0
    for r in range(frame.height):
        for c in range(frame.width):
            i = 3*(r*frame.width+c)
            if frame.pixels[i] > 150 and frame.pixels[i+1] < 100 and frame.pixels[i+2] < 100:
                sx += c+0.5
                sy += r+0.5
                n += 1
    if n > 0 and state['phase'] < 2:
        state['cube'] = [0.2+sx/n*0.6/96, -0.3+sy/n*0.6/96, 0.02]
    cube = state['cube']
    phase = state['phase']
    g = 0.0
    if phase == 0:
        target = [cube[0], cube[1], 0.15]
        if abs(p[0]-cube[0]) < 0.005 and abs(p[1]-cube[1]) < 0.005 and abs(p[2]-0.15) < 0.01:
            state['phase'] = 1
    elif phase == 1:
        target = cube
        if abs(p[0]-cube[0]) < 0.007 and abs(p[1]-cube[1]) < 0.007 and abs(p[2]-0.02) < 0.005:
            state['phase'] = 2
            state['close_tick'] = obs.tick
    elif phase == 2:
        target = cube
        g = 1.0
        if obs.tick-state['close_tick'] > 10:
            state['phase'] = 3
    else:
        target = [cube[0], cube[1], 0.23]
        g = 1.0
    delta = [target[i]-p[i] for i in range(3)]
    dist = math.sqrt(sum(d*d for d in delta))
    scale = min(1.0, 0.035/max(dist, 0.000001))
    return {'position': [p[i]+delta[i]*scale for i in range(3)], 'quaternion_wxyz': list(obs.ee_quat), 'gripper': g}
