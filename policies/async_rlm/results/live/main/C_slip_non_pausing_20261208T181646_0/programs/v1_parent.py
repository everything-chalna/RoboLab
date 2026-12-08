def control(obs, state):
    p = obs.ee_pos
    frame = obs.images[0]
    sx, sy, n = 0.0, 0.0, 0
    for r in range(frame.height):
        for c in range(frame.width):
            i = (r * frame.width + c) * 3
            if frame.pixels[i] > 150 and frame.pixels[i+1] < 100 and frame.pixels[i+2] < 100:
                sx += c + 0.5
                sy += r + 0.5
                n += 1
    if n:
        state['cube'] = [0.2 + sx/n*0.6/frame.width, -0.3 + sy/n*0.6/frame.height, 0.02]
    cube = state.get('cube', list(p))
    phase = state.get('phase', 0)
    g = 0.0
    if phase == 0:
        target = [cube[0], cube[1], 0.10]
        if abs(p[0]-cube[0]) < 0.006 and abs(p[1]-cube[1]) < 0.006 and abs(p[2]-0.10) < 0.006:
            state['phase'] = 1
    elif phase == 1:
        target = cube
        if abs(p[0]-cube[0]) < 0.008 and abs(p[1]-cube[1]) < 0.008 and abs(p[2]-0.02) < 0.006:
            state['phase'] = 2
            state['close_tick'] = obs.tick
    elif phase == 2:
        target = cube
        g = 1.0
        if obs.tick-state['close_tick'] > 12:
            state['phase'] = 3
    else:
        target = [p[0], p[1], 0.23]
        g = 1.0
    d = [target[i]-p[i] for i in range(3)]
    length = math.sqrt(sum(x*x for x in d))
    scale = min(1.0, 0.035/max(length, 0.000001))
    return {'position': [p[i]+d[i]*scale for i in range(3)], 'quaternion_wxyz': list(obs.ee_quat), 'gripper': g}
