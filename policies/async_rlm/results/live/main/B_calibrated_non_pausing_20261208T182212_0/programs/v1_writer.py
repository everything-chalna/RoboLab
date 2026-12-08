def control(obs, state):
    p = obs.ee_pos
    phase = state.get("phase", "align")
    if phase == "align" or phase == "descend":
        frame = obs.images[0]
        pixels = frame.pixels
        sx = 0.0
        sy = 0.0
        count = 0
        for row in range(frame.height):
            for col in range(frame.width):
                i = 3 * (row * frame.width + col)
                if pixels[i] > 150 and pixels[i+1] < 100 and pixels[i+2] < 100:
                    sx += col + 0.5
                    sy += row + 0.5
                    count += 1
        if count:
            state["cube"] = [0.2 + 0.6 * sx / (count * frame.width), -0.3 + 0.6 * sy / (count * frame.height)]
    cube = state.get("cube", [0.55, 0.10])
    g = 0.0
    if phase == "align":
        target = [cube[0], cube[1], 0.20]
        if abs(p[0]-cube[0]) < 0.004 and abs(p[1]-cube[1]) < 0.004 and abs(p[2]-0.20) < 0.005:
            state["phase"] = "descend"
    elif phase == "descend":
        target = [cube[0], cube[1], 0.02]
        if abs(p[0]-cube[0]) < 0.004 and abs(p[1]-cube[1]) < 0.004 and abs(p[2]-0.02) < 0.004:
            state["phase"] = "close"
            state["close_tick"] = obs.tick
            state["grasp_position"] = list(p)
    elif phase == "close":
        target = state["grasp_position"]
        g = 1.0
        if obs.tick - state["close_tick"] >= 15:
            state["phase"] = "lift"
    else:
        grasp = state["grasp_position"]
        target = [grasp[0], grasp[1], 0.22]
        g = 1.0
    delta = [target[i]-p[i] for i in range(3)]
    distance = math.sqrt(sum(d*d for d in delta))
    scale = min(1.0, 0.025 / max(distance, 0.000001))
    return {"position": [p[i]+scale*delta[i] for i in range(3)], "quaternion_wxyz": list(obs.ee_quat), "gripper": g}
