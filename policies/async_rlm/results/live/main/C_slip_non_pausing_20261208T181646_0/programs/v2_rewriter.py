def control(obs, state):
    p = obs.ee_pos
    f = obs.images[0]
    sx = 0.0
    sy = 0.0
    n = 0
    for i in range(f.width * f.height):
        k = i * 3
        if f.pixels[k] > 150 and f.pixels[k + 1] < 100 and f.pixels[k + 2] < 100:
            sx += i % f.width + 0.5
            sy += i // f.width + 0.5
            n += 1
    if n:
        state['xy'] = [0.2 + 0.6 * sx / n / f.width, -0.3 + 0.6 * sy / n / f.height]
    if 'phase' not in state:
        state['phase'] = 'open'
        state['t'] = obs.tick
    xy = state.get('xy', [p[0], p[1]])
    phase = state['phase']
    g = 0.0
    target = [p[0], p[1], p[2]]
    if phase == 'open':
        if obs.gripper_pos < 0.1:
            state['phase'] = 'align'
    elif phase == 'align':
        target = [xy[0], xy[1], 0.10]
        if abs(p[0] - xy[0]) < 0.006 and abs(p[1] - xy[1]) < 0.006 and abs(p[2] - 0.10) < 0.008:
            state['phase'] = 'down'
    elif phase == 'down':
        target = [xy[0], xy[1], 0.02]
        if abs(p[0] - xy[0]) < 0.008 and abs(p[1] - xy[1]) < 0.008 and abs(p[2] - 0.02) < 0.005:
            state['phase'] = 'close'
            state['t'] = obs.tick
    elif phase == 'close':
        g = 1.0
        if obs.tick - state['t'] > 12:
            if obs.gripper_pos < 0.85:
                state['phase'] = 'lift'
            else:
                state['phase'] = 'open'
    elif phase == 'lift':
        g = 1.0
        target = [p[0], p[1], 0.23]
        if obs.gripper_pos > 0.85:
            state['phase'] = 'open'
    d = [target[j] - p[j] for j in range(3)]
    length = math.sqrt(sum(x*x for x in d))
    scale = min(1.0, 0.035 / max(length, 0.000001))
    return {'position': [p[j] + scale*d[j] for j in range(3)], 'quaternion_wxyz': list(obs.ee_quat), 'gripper': g}
