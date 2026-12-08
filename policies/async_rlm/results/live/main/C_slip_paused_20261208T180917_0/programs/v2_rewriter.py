def control(obs, state):
    p = obs.ee_pos
    frame = obs.images[0]
    data = frame.pixels
    sx = 0.0
    sy = 0.0
    n = 0
    for i in range(frame.width * frame.height):
        j = i * 3
        if data[j] > 150 and data[j+1] < 100 and data[j+2] < 100:
            sx += i % frame.width + 0.5
            sy += i // frame.width + 0.5
            n += 1
    if n:
        state['cube'] = [0.2 + sx / n * 0.6 / frame.width, -0.3 + sy / n * 0.6 / frame.height]
    if 'cube' not in state:
        return {'position': list(p), 'quaternion_wxyz': list(obs.ee_quat), 'gripper': 0.0}
    x, y = state['cube']
    if 'phase' not in state:
        state['phase'] = 'open'
    phase = state['phase']
    g = 0.0
    target = [p[0], p[1], p[2]]
    if phase == 'open':
        if obs.gripper_pos < 0.1:
            state['phase'] = 'align'
    elif phase == 'align':
        target = [x, y, max(0.08, p[2])]
        if abs(p[0]-x) < 0.004 and abs(p[1]-y) < 0.004:
            state['phase'] = 'descend'
    elif phase == 'descend':
        target = [x, y, 0.02]
        if abs(p[0]-x) < 0.006 and abs(p[1]-y) < 0.006 and abs(p[2]-0.02) < 0.004:
            state['phase'] = 'close'
            state['start'] = obs.tick
    elif phase == 'close':
        target = [x, y, 0.02]
        g = 1.0
        if obs.tick - state['start'] >= 12:
            if obs.gripper_pos < 0.85:
                state['phase'] = 'lift'
                state['grasp'] = [p[0], p[1]]
            else:
                state['phase'] = 'open'
    elif phase == 'lift':
        g = 1.0
        target = [state['grasp'][0], state['grasp'][1], 0.22]
        if obs.gripper_pos > 0.85:
            state['phase'] = 'open'
    delta = [target[i]-p[i] for i in range(3)]
    norm = math.sqrt(sum(d*d for d in delta))
    scale = min(1.0, 0.025 / max(norm, 0.000001))
    return {'position': [p[i]+delta[i]*scale for i in range(3)], 'quaternion_wxyz': list(obs.ee_quat), 'gripper': g}
