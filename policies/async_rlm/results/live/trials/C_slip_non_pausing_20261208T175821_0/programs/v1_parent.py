def control(obs, state):
    frame = obs.images[0]
    sx = 0.0
    sy = 0.0
    n = 0
    for r in range(frame.height):
        for c in range(frame.width):
            i = (r * frame.width + c) * 3
            if frame.pixels[i] > 150 and frame.pixels[i+1] < 100 and frame.pixels[i+2] < 100:
                sx += c + 0.5
                sy += r + 0.5
                n += 1
    if n:
        state['cube'] = [0.2 + sx/n*0.6/frame.width, -0.3 + sy/n*0.6/frame.height]
    cube = state.get('cube', [0.55, 0.1])
    p = obs.ee_pos
    phase = state.get('phase', 'approach')
    g = 0.0
    target = [cube[0], cube[1], 0.02]
    if phase == 'approach':
        if abs(p[0]-cube[0]) < 0.008 and abs(p[1]-cube[1]) < 0.008 and abs(p[2]-0.02) < 0.008:
            state['phase'] = 'close'
            state['close_tick'] = obs.tick
    elif phase == 'close':
        g = 1.0
        if obs.tick-state['close_tick'] >= 12:
            state['phase'] = 'lift'
    else:
        g = 1.0
        target = [p[0], p[1], 0.22]
    d = [target[i]-p[i] for i in range(3)]
    norm = math.sqrt(sum(x*x for x in d))
    scale = min(1.0, 0.04/max(norm, 0.000001))
    return {'position': [p[i]+d[i]*scale for i in range(3)], 'quaternion_wxyz': list(obs.ee_quat), 'gripper': g}
