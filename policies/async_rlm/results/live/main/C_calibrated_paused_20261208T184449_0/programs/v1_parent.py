def control(obs, state):
    p = obs.ee_pos
    phase = state.get('phase', 0)
    x, y = 0.55, 0.10
    if phase == 0:
        goal = [x, y, 0.10]
        g = 0.0
        if abs(p[0]-x)+abs(p[1]-y)+abs(p[2]-0.10) < 0.008:
            state['phase'] = 1
    elif phase == 1:
        goal = [x, y, 0.02]
        g = 0.0
        if abs(p[2]-0.02) < 0.005:
            state['phase'] = 2
            state['close_tick'] = obs.tick
    elif phase == 2:
        goal = [x, y, 0.02]
        g = 1.0
        if obs.tick-state['close_tick'] >= 15:
            state['phase'] = 3
    else:
        goal = [x, y, 0.25]
        g = 1.0
    delta = [goal[i]-p[i] for i in range(3)]
    length = math.sqrt(sum(d*d for d in delta))
    scale = min(1.0, 0.04/max(length, 0.000001))
    return {'position': [p[i]+delta[i]*scale for i in range(3)], 'quaternion_wxyz': list(obs.ee_quat), 'gripper': g}
