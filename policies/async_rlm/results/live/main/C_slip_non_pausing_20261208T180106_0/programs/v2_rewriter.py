def control(obs, state):
    p = obs.ee_pos
    frame = obs.images[0]
    pixels = frame.pixels
    sx = 0.0
    sy = 0.0
    n = 0
    for i in range(frame.width * frame.height):
        j = i * 3
        if pixels[j] > 150 and pixels[j + 1] < 100 and pixels[j + 2] < 100:
            sx += i % frame.width + 0.5
            sy += i // frame.width + 0.5
            n += 1
    if n:
        state['cube'] = [0.2 + 0.6 * sx / n / frame.width, -0.3 + 0.6 * sy / n / frame.height]
    if 'phase' not in state:
        state['phase'] = 'open'
        state['count'] = 0
    phase = state['phase']
    target = list(p)
    g = 0.0
    if phase == 'open':
        if obs.gripper_pos < 0.1 and 'cube' in state:
            state['phase'] = 'approach'
    elif phase == 'approach':
        c = state['cube']
        target = [c[0], c[1], 0.02]
        if abs(p[0]-c[0]) < 0.008 and abs(p[1]-c[1]) < 0.008 and abs(p[2]-0.02) < 0.008:
            state['phase'] = 'close'
            state['count'] = 0
    elif phase == 'close':
        g = 1.0
        state['count'] += 1
        if state['count'] >= 12:
            if 0.4 < obs.gripper_pos < 0.8:
                state['phase'] = 'lift'
                state['anchor'] = [p[0], p[1]]
            else:
                state['phase'] = 'open'
    elif phase == 'lift':
        g = 1.0
        c = state['anchor']
        target = [c[0], c[1], 0.22]
        if obs.gripper_pos > 0.9:
            state['phase'] = 'open'
    delta = [target[i]-p[i] for i in range(3)]
    norm = math.sqrt(sum(d*d for d in delta))
    scale = min(1.0, 0.035 / max(norm, 0.000001))
    target = [p[i] + delta[i]*scale for i in range(3)]
    return {'position': target, 'quaternion_wxyz': list(obs.ee_quat), 'gripper': g}
