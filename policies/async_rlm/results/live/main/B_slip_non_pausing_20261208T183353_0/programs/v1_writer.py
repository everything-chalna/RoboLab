def control(obs, state):
    p = obs.ee_pos
    sums = [0.0, 0.0, 0.0]
    frame = obs.images[0]
    for r in range(frame.height):
        for c in range(frame.width):
            k = 3 * (r * frame.width + c)
            if frame.pixels[k] > 150 and frame.pixels[k+1] < 100 and frame.pixels[k+2] < 100:
                sums[0] += c + 0.5
                sums[1] += r + 0.5
                sums[2] += 1
    if sums[2] > 0:
        state['x'] = 0.2 + sums[0] / sums[2] * 0.6 / frame.width
        state['y'] = -0.3 + sums[1] / sums[2] * 0.6 / frame.height
    x = state.get('x', 0.55)
    y = state.get('y', 0.10)
    phase = state.get('phase', 'approach')
    g = 0.0
    if phase == 'approach':
        target = [x, y, 0.02]
        if abs(p[0]-x) < 0.006 and abs(p[1]-y) < 0.006 and abs(p[2]-0.02) < 0.006:
            state['phase'] = 'close'
            state['start'] = obs.tick
    elif phase == 'close':
        target = [x, y, 0.02]
        g = 1.0
        if obs.tick - state['start'] >= 12:
            state['phase'] = 'lift'
            state['lx'] = p[0]
            state['ly'] = p[1]
    else:
        g = 1.0
        target = [state['lx'], state['ly'], 0.24]
        frame = obs.images[1]
        total = 0.0
        count = 0
        for r in range(frame.height):
            for c in range(frame.width):
                k = 3 * (r * frame.width + c)
                if frame.pixels[k] > 150 and frame.pixels[k+1] < 100 and frame.pixels[k+2] < 100:
                    total += r + 0.5
                    count += 1
        if count > 0:
            z = 0.6 - total / count * 0.6 / frame.height
            if p[2] > 0.09 and z < p[2] - 0.045:
                state['phase'] = 'approach'
                g = 0.0
                target = [p[0], p[1], p[2]]
    delta = [target[i] - p[i] for i in range(3)]
    distance = math.sqrt(sum(d*d for d in delta))
    scale = min(1.0, 0.04 / max(distance, 0.000001))
    return {'position': [p[i]+delta[i]*scale for i in range(3)], 'quaternion_wxyz': list(obs.ee_quat), 'gripper': g}
