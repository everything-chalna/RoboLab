def control(obs, state):
    left = obs.images[0]
    right = obs.images[1]
    best = None
    best_score = 0
    for r in range(0, 96, 2):
        for c in range(0, 96, 2):
            i = (r * 96 + c) * 3
            R, G, B = left.pixels[i], left.pixels[i + 1], left.pixels[i + 2]
            score = R - max(G, B)
            if R > 100 and score > 70 and score > best_score:
                best_score = score
                best = (r, c)

    if best is not None:
        cr, cc = best
        cx = 0.2 + (cc + 0.5) * 0.6 / 96
        cy = -0.3 + (cr + 0.5) * 0.6 / 96
    else:
        cx = state.get("cx", obs.ee_pos[0])
        cy = state.get("cy", obs.ee_pos[1])

    phase = state.get("phase", "approach")
    ticks = state.get("ticks", 0)
    gx = state.get("gx", cx)
    gy = state.get("gy", cy)

    if phase == "lift":
        visible_z = None
        best_z_score = 0
        for r in range(0, 96, 2):
            for c in range(0, 96, 2):
                i = (r * 96 + c) * 3
                R, G, B = right.pixels[i], right.pixels[i + 1], right.pixels[i + 2]
                score = R - max(G, B)
                if R > 100 and score > 70 and score > best_z_score:
                    best_z_score = score
                    visible_z = 0.6 - (r + 0.5) * 0.6 / 96
        slipped = obs.gripper_pos > 0.9 or (
            visible_z is not None and visible_z < obs.ee_pos[2] - 0.05
        )
        if slipped:
            phase, ticks = "approach", 0
        else:
            phase, ticks = "lift", ticks + 1

    if phase == "approach":
        gx, gy = cx, cy
        if abs(obs.ee_pos[0] - gx) < 0.008 and abs(obs.ee_pos[1] - gy) < 0.008:
            if obs.ee_pos[2] <= 0.025:
                phase, ticks = "close", 0
            else:
                phase = "descend"
    if phase == "descend":
        if abs(obs.ee_pos[0] - gx) < 0.008 and abs(obs.ee_pos[1] - gy) < 0.008:
            if obs.ee_pos[2] <= 0.025:
                phase, ticks = "close", 0
    if phase == "close":
        ticks += 1
        if ticks >= 12:
            phase, ticks = "lift", 0

    if phase == "approach":
        target = [gx, gy, 0.15]
        grip = 0.0
    elif phase == "descend":
        target = [gx, gy, 0.02]
        grip = 0.0
    elif phase == "close":
        target = [gx, gy, 0.02]
        grip = 1.0
    else:
        target = [gx, gy, 0.25]
        grip = 1.0

    dx = target[0] - obs.ee_pos[0]
    dy = target[1] - obs.ee_pos[1]
    dz = target[2] - obs.ee_pos[2]
    d = math.sqrt(dx * dx + dy * dy + dz * dz)
    if d > 0.04:
        s = 0.04 / d
        dx, dy, dz = dx * s, dy * s, dz * s

    state.update({"phase": phase, "ticks": ticks, "gx": gx, "gy": gy, "cx": cx, "cy": cy})
    return {
        "position": [obs.ee_pos[0] + dx, obs.ee_pos[1] + dy, obs.ee_pos[2] + dz],
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": grip
    }
