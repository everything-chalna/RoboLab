def control(obs, state):
    p = obs.ee_pos
    phase = state.get('phase', 0)
    cube = [0.55000000, 0.10000000, 0.02]
    if phase == 0:
        target = [cube[0], cube[1], 0.12]
        g = 0.0
        if sum((p[i]-target[i])**2 for i in range(3)) < 0.000025:
            state['phase'] = 1
    elif phase == 1:
        target = cube
        g = 0.0
        if sum((p[i]-target[i])**2 for i in range(3)) < 0.000025:
            state['phase'] = 2
            state['close_tick'] = obs.tick
    elif phase == 2:
        target = cube
        g = 1.0
        if obs.tick - state['close_tick'] > 12:
            state['phase'] = 3
    else:
        target = [cube[0], cube[1], 0.22]
        g = 1.0
    d = [target[i]-p[i] for i in range(3)]
    norm = math.sqrt(sum(a*a for a in d))
    scale = min(1.0, 0.04/max(norm, 0.000001))
    return {'position': [p[i]+d[i]*scale for i in range(3)], 'quaternion_wxyz': list(obs.ee_quat), 'gripper': g}
