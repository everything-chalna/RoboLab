def control(obs, state):
    frame = obs.images[0]
    p = frame.pixels
    sx = 0.0
    sy = 0.0
    count = 0
    for r in range(frame.height):
        for c in range(frame.width):
            i = 3 * (r * frame.width + c)
            if p[i] > 150 and p[i+1] < 100 and p[i+2] < 100:
                sx += c + 0.5
                sy += r + 0.5
                count += 1
    if count:
        state['cube'] = [0.2 + sx/count*0.6/96, -0.3 + sy/count*0.6/96]
    cube = state.get('cube', [0.55, 0.1])
    pos = obs.ee_pos
    phase = state.get('phase', 0)
    g = 0.0
    if phase == 0:
        goal = [cube[0], cube[1], 0.15]
        if abs(pos[0]-cube[0]) < 0.005 and abs(pos[1]-cube[1]) < 0.005 and abs(pos[2]-0.15) < 0.005:
            state['phase'] = 1
    elif phase == 1:
        goal = [cube[0], cube[1], 0.02]
        if abs(pos[2]-0.02) < 0.005:
            state['phase'] = 2
            state['close_tick'] = obs.tick
    elif phase == 2:
        goal = [cube[0], cube[1], 0.02]
        g = 1.0
        if obs.tick-state['close_tick'] >= 15:
            state['phase'] = 3
            state['lift_xy'] = [pos[0], pos[1]]
    else:
        xy = state['lift_xy']
        goal = [xy[0], xy[1], 0.22]
        g = 1.0
    delta = [goal[i]-pos[i] for i in range(3)]
    norm = math.sqrt(sum(d*d for d in delta))
    scale = min(1.0, 0.04/max(norm, 0.000001))
    return {'position': [pos[i]+delta[i]*scale for i in range(3)], 'quaternion_wxyz': list(obs.ee_quat), 'gripper': g}
