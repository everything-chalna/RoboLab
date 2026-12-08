def control(obs, state):
    p = obs.ee_pos
    phase = state.get("phase", 0)
    cube = state.get("cube", [0.55, 0.1, 0.02])
    if phase < 2:
        frame = obs.images[0]
        sx = 0
        sy = 0
        count = 0
        for row in range(frame.height):
            for col in range(frame.width):
                i = (row * frame.width + col) * 3
                if frame.pixels[i] > 150 and frame.pixels[i+1] < 100 and frame.pixels[i+2] < 100:
                    sx += col + 0.5
                    sy += row + 0.5
                    count += 1
        if count:
            cube = [0.2 + 0.6 * sx / count / frame.width, -0.3 + 0.6 * sy / count / frame.height, 0.02]
            state["cube"] = cube
    g = 0.0
    if phase == 0:
        target = [cube[0], cube[1], 0.20]
        if abs(p[0]-cube[0]) < 0.004 and abs(p[1]-cube[1]) < 0.004 and abs(p[2]-0.20) < 0.004:
            state["phase"] = 1
    elif phase == 1:
        target = cube
        if abs(p[0]-cube[0]) < 0.005 and abs(p[1]-cube[1]) < 0.005 and abs(p[2]-cube[2]) < 0.004:
            state["phase"] = 2
            state["close_tick"] = obs.tick
    elif phase == 2:
        target = cube
        g = 1.0
        if obs.tick - state["close_tick"] > 15:
            state["phase"] = 3
    else:
        target = [cube[0], cube[1], 0.25]
        g = 1.0
    delta = [target[i]-p[i] for i in range(3)]
    length = math.sqrt(sum(d*d for d in delta))
    scale = min(1.0, 0.04 / max(length, 0.000001))
    return {"position": [p[i]+delta[i]*scale for i in range(3)], "quaternion_wxyz": list(obs.ee_quat), "gripper": g}
