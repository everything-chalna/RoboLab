def control(obs, state):
    # Fixed tabletop estimate from the shoulder and wrist views; pick the dark items
    # one at a time, returning each to the grey bin.
    objects = [
        (0.57, -0.18),  # phone
        (0.65, -0.08),  # small dark rectangular item
        (0.62,  0.18),  # mouse
        (0.72,  0.02),  # keyboard area
        (0.54,  0.30),  # dark strap
    ]
    bin_xy = (0.49, 0.12)
    if "i" not in state:
        state.update(i=0, phase=0, dwell=0)
    i, phase = state["i"], state["phase"]
    if i >= len(objects):
        return {"position": list(obs.ee_pos), "quaternion_wxyz": list(obs.ee_quat), "gripper": 0.0}

    ox, oy = objects[i]
    bx, by = bin_xy
    # approach, descend, close, lift, carry, release
    if phase == 0:
        goal, grip = (ox, oy, 0.20), 0.0
    elif phase == 1:
        goal, grip = (ox, oy, 0.055), 0.0
    elif phase == 2:
        goal, grip = (ox, oy, 0.055), 1.0
    elif phase == 3:
        goal, grip = (ox, oy, 0.22), 1.0
    elif phase == 4:
        goal, grip = (bx, by, 0.22), 1.0
    elif phase == 5:
        goal, grip = (bx, by, 0.08), 1.0
    else:
        goal, grip = (bx, by, 0.08), 0.0

    p = list(obs.ee_pos)
    d = [goal[k] - p[k] for k in range(3)]
    dist = max(abs(d[0]), abs(d[1]), abs(d[2]))
    if dist > 0.012:
        scale = min(1.0, 0.035 / dist)
        out = [p[k] + d[k] * scale for k in range(3)]
        state["dwell"] = 0
    else:
        out = list(goal)
        state["dwell"] += 1
        if state["dwell"] >= (8 if phase in (2, 5, 6) else 2):
            state["dwell"] = 0
            if phase == 6:
                state["i"] += 1
                state["phase"] = 0
            else:
                state["phase"] += 1

    return {"position": out, "quaternion_wxyz": list(obs.ee_quat), "gripper": grip}
