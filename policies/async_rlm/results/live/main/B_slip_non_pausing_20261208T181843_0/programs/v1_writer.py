def control(obs, state):
    def red(frame):
        sx = 0.0
        sy = 0.0
        n = 0
        p = frame.pixels
        for row in range(frame.height):
            for col in range(frame.width):
                i = 3 * (row * frame.width + col)
                if p[i] > 150 and p[i + 1] < 100 and p[i + 2] < 100:
                    sx += col + 0.5
                    sy += row + 0.5
                    n += 1
        if n:
            return (sx / n, sy / n)
        return None
    top = red(obs.images[0])
    side = red(obs.images[1])
    if top:
        state['cube_x'] = 0.2 + top[0] * 0.6 / 96
        state['cube_y'] = -0.3 + top[1] * 0.6 / 96
    if side:
        state['cube_z'] = max(0.02, 0.6 - side[1] * 0.6 / 96)
    x = state.get('cube_x', 0.55)
    y = state.get('cube_y', 0.10)
    z = state.get('cube_z', 0.02)
    ex, ey, ez = obs.ee_pos
    phase = state.get('phase', 'align')
    g = 0.0
    if phase == 'align':
        target = [x, y, max(0.12, z + 0.08)]
        if abs(ex-x) < 0.006 and abs(ey-y) < 0.006 and abs(ez-target[2]) < 0.008:
            phase = 'descend'
    elif phase == 'descend':
        target = [x, y, z]
        if abs(ex-x) < 0.006 and abs(ey-y) < 0.006 and abs(ez-z) < 0.006:
            phase = 'close'
            state['close_tick'] = obs.tick
    elif phase == 'close':
        target = [x, y, z]
        g = 1.0
        if obs.tick - state['close_tick'] >= 10:
            if obs.gripper_pos < 0.85:
                phase = 'lift'
                state['hold_x'] = ex
                state['hold_y'] = ey
            else:
                phase = 'align'
                g = 0.0
    else:
        target = [state['hold_x'], state['hold_y'], 0.23]
        g = 1.0
        if side and (ez-z > 0.035 or abs(ex-x) > 0.025 or abs(ey-y) > 0.025):
            phase = 'align'
            g = 0.0
            target = [ex, ey, ez]
    state['phase'] = phase
    dx, dy, dz = target[0]-ex, target[1]-ey, target[2]-ez
    d = math.sqrt(dx*dx + dy*dy + dz*dz)
    scale = min(1.0, 0.025 / max(d, 0.000001))
    return {'position': [ex+dx*scale, ey+dy*scale, ez+dz*scale], 'quaternion_wxyz': list(obs.ee_quat), 'gripper': g}
