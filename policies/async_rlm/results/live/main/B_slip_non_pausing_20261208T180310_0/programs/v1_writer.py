def control(obs, state):
    def red(frame):
        sx = 0.0
        sy = 0.0
        n = 0
        p = frame.pixels
        for r in range(frame.height):
            for c in range(frame.width):
                i = 3 * (r * frame.width + c)
                if p[i] > 150 and p[i+1] < 100 and p[i+2] < 100:
                    sx += c + 0.5
                    sy += r + 0.5
                    n += 1
        if n:
            return (sx/n, sy/n)
        return None
    top = red(obs.images[0])
    side = red(obs.images[1])
    cube = state.get('cube', [0.55, 0.10, 0.02])
    if top:
        cube[0] = 0.2 + top[0] * 0.6 / 96
        cube[1] = -0.3 + top[1] * 0.6 / 96
    if side:
        cube[2] = 0.6 - side[1] * 0.6 / 96
    state['cube'] = cube
    e = obs.ee_pos
    phase = state.get('phase', 'approach')
    g = 0.0
    target = [cube[0], cube[1], max(0.02, cube[2])]
    if phase == 'approach':
        if abs(e[0]-cube[0]) > 0.008 or abs(e[1]-cube[1]) > 0.008:
            target[2] = max(e[2], cube[2]+0.06)
        elif abs(e[2]-cube[2]) < 0.008:
            phase = 'close'
            state['closed_tick'] = obs.tick
    if phase == 'close':
        g = 1.0
        if obs.tick - state['closed_tick'] >= 8:
            if 0.4 < obs.gripper_pos < 0.85:
                phase = 'lift'
                state['lift_xy'] = [e[0],e[1]]
            else:
                phase = 'approach'
                g = 0.0
    if phase == 'lift':
        g = 1.0
        xy = state['lift_xy']
        target = [xy[0], xy[1], 0.22]
        if top and side and e[2] - cube[2] > 0.04:
            phase = 'approach'
            g = 0.0
            target = [e[0], e[1], e[2]]
    state['phase'] = phase
    delta = [target[i]-e[i] for i in range(3)]
    distance = math.sqrt(sum(d*d for d in delta))
    scale = min(1.0, 0.035/max(distance, 0.000001))
    position = [e[i]+scale*delta[i] for i in range(3)]
    return {'position': position, 'quaternion_wxyz': list(obs.ee_quat), 'gripper': g}
