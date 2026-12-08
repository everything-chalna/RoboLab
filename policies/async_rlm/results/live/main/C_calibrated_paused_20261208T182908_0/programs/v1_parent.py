def control(obs, state):
    p = obs.ee_pos
    if 'phase' not in state:
        state['phase'] = 0
        state['cube'] = [0.55000000, 0.10000000, 0.02]
    c = state['cube']
    if state['phase'] < 2:
        f = obs.images[0]
        sx = 0.0
        sy = 0.0
        n = 0
        for r in range(f.height):
            for col in range(f.width):
                i = (r*f.width+col)*3
                if f.pixels[i] > 150 and f.pixels[i+1] < 100 and f.pixels[i+2] < 100:
                    sx += col+0.5
                    sy += r+0.5
                    n += 1
        if n > 0:
            c[0] = 0.2+sx/n*0.6/f.width
            c[1] = -0.3+sy/n*0.6/f.height
    phase = state['phase']
    g = 0.0
    target = [c[0], c[1], 0.10]
    if phase == 0:
        if abs(p[0]-c[0]) < 0.005 and abs(p[1]-c[1]) < 0.005 and abs(p[2]-0.10) < 0.005:
            state['phase'] = 1
    elif phase == 1:
        target = c[:]
        if abs(p[0]-c[0]) < 0.006 and abs(p[1]-c[1]) < 0.006 and abs(p[2]-c[2]) < 0.005:
            state['phase'] = 2
            state['close_tick'] = obs.tick
    elif phase == 2:
        target = c[:]
        g = 1.0
        if obs.tick-state['close_tick'] > 12 and obs.gripper_pos > 0.5:
            state['phase'] = 3
    else:
        target = [c[0], c[1], 0.22]
        g = 1.0
    d = [target[i]-p[i] for i in range(3)]
    norm = math.sqrt(sum(x*x for x in d))
    scale = min(1.0, 0.035/max(norm, 0.000001))
    return {'position': [p[i]+d[i]*scale for i in range(3)], 'quaternion_wxyz': list(obs.ee_quat), 'gripper': g}
