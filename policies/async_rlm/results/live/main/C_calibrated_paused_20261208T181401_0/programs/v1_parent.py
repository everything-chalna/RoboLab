def control(obs, state):
    p = obs.ee_pos
    phase = state.get("phase", 0)
    f = obs.images[0]
    sx = 0.0
    sy = 0.0
    n = 0
    if phase < 2:
        for r in range(f.height):
            for c in range(f.width):
                i = 3*(r*f.width+c)
                if f.pixels[i] > 150 and f.pixels[i+1] < 100 and f.pixels[i+2] < 100:
                    sx += c+0.5
                    sy += r+0.5
                    n += 1
        if n:
            state["cube"] = [0.2+sx/n*0.6/f.width, -0.3+sy/n*0.6/f.height, 0.02]
    cube = state.get("cube", [0.5, 0.0, 0.02])
    g = 0.0
    if phase == 0:
        target = [cube[0], cube[1], 0.3]
        if abs(p[0]-cube[0]) < 0.005 and abs(p[1]-cube[1]) < 0.005:
            phase = 1
    if phase == 1:
        target = cube
        if abs(p[2]-0.02) < 0.005 and abs(p[0]-cube[0]) < 0.008 and abs(p[1]-cube[1]) < 0.008:
            phase = 2
            state["close_tick"] = obs.tick
    if phase == 2:
        target = cube
        g = 1.0
        if obs.tick-state["close_tick"] >= 15:
            phase = 3
    if phase == 3:
        target = [cube[0], cube[1], 0.22]
        g = 1.0
    state["phase"] = phase
    d = [target[i]-p[i] for i in range(3)]
    length = math.sqrt(sum(x*x for x in d))
    scale = min(1.0, 0.035/max(length, 0.000001))
    return {"position": [p[i]+d[i]*scale for i in range(3)], "quaternion_wxyz": list(obs.ee_quat), "gripper": g}
