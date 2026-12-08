def control(obs, state):
    left, right, wrist = obs.images
    lr, lc = [], []
    for r in range(0, left.height, 2):
        for c in range(0, left.width, 2):
            i = (r * left.width + c) * 3
            if left.pixels[i] > 180 and left.pixels[i] > left.pixels[i + 1] * 1.5 and left.pixels[i] > left.pixels[i + 2] * 1.5:
                lr.append(r)
                lc.append(c)
    rr = []
    for r in range(0, right.height, 2):
        for c in range(0, right.width, 2):
            i = (r * right.width + c) * 3
            if right.pixels[i] > 180 and right.pixels[i] > right.pixels[i + 1] * 1.5 and right.pixels[i] > right.pixels[i + 2] * 1.5:
                rr.append(r)
    if lc:
        cx = 0.2 + (sum(lc) / len(lc) + 0.5) * 0.6 / 96
        cy = -0.3 + (sum(lr) / len(lr) + 0.5) * 0.6 / 96
    else:
        cx, cy = state.get("cx", obs.ee_pos[0]), state.get("cy", obs.ee_pos[1])
    cz = 0.6 - (sum(rr) / len(rr) + 0.5) * 0.6 / 96 if rr else state.get("cz", 0.02)
    state["cx"], state["cy"], state["cz"] = cx, cy, cz

    phase = state.get("phase", "approach")
    tick = obs.tick
    if phase == "approach":
        target = [cx, cy, 0.14]
        grip = 0.0
        if abs(obs.ee_pos[0] - cx) <= 0.006 and abs(obs.ee_pos[1] - cy) <= 0.006 and abs(obs.ee_pos[2] - 0.14) <= 0.01:
            state["phase"] = "descend"
            phase = "descend"
    if phase == "descend":
        target = [cx, cy, 0.02]
        grip = 0.0
        if abs(obs.ee_pos[0] - cx) <= 0.006 and abs(obs.ee_pos[1] - cy) <= 0.006 and abs(obs.ee_pos[2] - 0.025) <= 0.006:
            state["capture"] = [cx, cy, 0.02]
            state["close_tick"] = tick
            state["phase"] = "close"
            phase = "close"
    if phase == "close":
        target = state["capture"]
        grip = 1.0
        if tick - state["close_tick"] >= 12:
            state["phase"] = "check"
            phase = "check"
    if phase == "check":
        target = state["capture"]
        grip = 1.0
        if obs.gripper_pos < 0.85:
            state["phase"] = "lift"
        else:
            state["phase"] = "retry_open"
            state["open_tick"] = tick
        phase = state["phase"]
    if phase == "lift":
        target = [state["capture"][0], state["capture"][1], 0.25]
        grip = 1.0
        slipped = obs.gripper_pos > 0.9 or (rr and cz < obs.ee_pos[2] - 0.05)
        if slipped:
            state["phase"] = "retry_open"
            state["open_tick"] = tick
            phase = "retry_open"
    if phase == "retry_open":
        target = [cx, cy, 0.14]
        grip = 0.0
        if tick - state["open_tick"] >= 8:
            state["phase"] = "approach"
            phase = "approach"
    if phase == "approach":
        target = [cx, cy, 0.14]
        grip = 0.0
    if phase == "descend":
        target = [cx, cy, 0.02]
        grip = 0.0
    if phase == "close":
        target = state["capture"]
        grip = 1.0
    if phase == "check":
        target = state["capture"]
        grip = 1.0

    dx = target[0] - obs.ee_pos[0]
    dy = target[1] - obs.ee_pos[1]
    dz = target[2] - obs.ee_pos[2]
    d = (dx * dx + dy * dy + dz * dz) ** 0.5
    if d > 0.04:
        s = 0.04 / d
        target = [obs.ee_pos[0] + dx * s, obs.ee_pos[1] + dy * s, obs.ee_pos[2] + dz * s]
    return {"position": target, "quaternion_wxyz": list(obs.ee_quat), "gripper": grip}
