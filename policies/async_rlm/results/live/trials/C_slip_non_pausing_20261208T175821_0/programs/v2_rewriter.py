def control(obs, state):
    x, y, z = obs.ee_pos
    f = obs.images[0]
    p = f.pixels
    sx = 0.0
    sy = 0.0
    n = 0
    for row in range(f.height):
        for col in range(f.width):
            i = 3 * (row * f.width + col)
            if p[i] > 150 and p[i+1] < 100 and p[i+2] < 100:
                sx += col + 0.5
                sy += row + 0.5
                n += 1
    if n:
        state['cube'] = [0.2 + 0.6*sx/n/f.width, -0.3 + 0.6*sy/n/f.height]
    cx, cy = state.get('cube', [x,y])
    phase = state.get('phase', 'open')
    g = 0.0
    tx, ty, tz = x, y, z
    if phase == 'open':
        if obs.gripper_pos < 0.1:
            phase = 'approach'
    elif phase == 'approach':
        tx, ty, tz = cx, cy, 0.02
        if abs(x-cx) < 0.007 and abs(y-cy) < 0.007 and abs(z-0.02) < 0.006:
            phase = 'close'
            state['start'] = obs.tick
    elif phase == 'close':
        g = 1.0
        if obs.tick - state['start'] > 12:
            if 0.4 < obs.gripper_pos < 0.8:
                phase = 'lift'
                state['grasp'] = [x,y]
            else:
                phase = 'open'
    elif phase == 'lift':
        g = 1.0
        tx, ty = state['grasp']
        tz = 0.22
        if obs.gripper_pos > 0.85:
            phase = 'open'
            tx, ty, tz = x, y, z
            g = 0.0
    state['phase'] = phase
    dx, dy, dz = tx-x, ty-y, tz-z
    d = math.sqrt(dx*dx + dy*dy + dz*dz)
    s = min(1.0, 0.035/max(d, 0.000001))
    return {'position':[x+s*dx,y+s*dy,z+s*dz], 'quaternion_wxyz':list(obs.ee_quat), 'gripper':g}
