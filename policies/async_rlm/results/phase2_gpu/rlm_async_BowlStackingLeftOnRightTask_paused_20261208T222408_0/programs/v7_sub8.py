def control(obs, state):
    # Keep the current grasp; use the table-top bowl position from the right camera
    # as a fixed transfer target. The right bowl appears near the table center.
    q = list(obs.ee_quat)
    x, y, z = obs.ee_pos
    phase = state.get("phase", "lift")
    ticks = state.get("ticks", 0)

    # The left bowl is at the gripper; do not reopen or restart pickup.
    if phase == "lift":
        target = [x, y, 0.28]
        if abs(z - 0.28) < 0.015:
            phase = "transfer"
    elif phase == "transfer":
        target = [0.58, 0.00, 0.28]
        if ((x - 0.58) ** 2 + y ** 2) ** 0.5 < 0.015:
            phase = "lower"
    elif phase == "lower":
        target = [0.58, 0.00, 0.19]
        if abs(z - 0.19) < 0.015:
            phase = "release"
            ticks = 0
    else:
        target = [0.58, 0.00, 0.19]
        ticks += 1

    # Bound each target step to the host's Euclidean clamp.
    dx, dy, dz = target[0] - x, target[1] - y, target[2] - z
    d = (dx * dx + dy * dy + dz * dz) ** 0.5
    if d > 0.049:
        s = 0.049 / d
        target = [x + dx * s, y + dy * s, z + dz * s]

    state["phase"] = phase
    state["ticks"] = ticks
    return {
        "position": target,
        "quaternion_wxyz": q,
        "gripper": 0.0 if phase == "release" and ticks >= 5 else 1.0
    }
