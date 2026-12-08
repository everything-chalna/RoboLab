def control(obs, state):
    # Top-down grasp: rotate the gripper's local z axis toward the table.
    q_down = [0.0, 1.0, 0.0, 0.0]

    if "items" not in state:
        state["items"] = [
            ([0.50, -0.20], [0.28, 0.20]),  # long strap
            ([0.48,  0.06], [0.28, 0.20]),  # small oblong piece
            ([0.58,  0.18], [0.28, 0.20]),  # dark rectangular piece
            ([0.40,  0.28], [0.28, 0.20]),  # keyboard-like dark object
        ]
        state["item"] = 0
        state["stage"] = 0
        state["dwell"] = 0

    items = state["items"]
    i = state["item"]
    if i >= len(items):
        return {
            "position": list(obs.ee_pos),
            "quaternion_wxyz": list(obs.ee_quat),
            "gripper": 0.0,
        }

    pick_xy, bin_xy = items[i]
    # Stages: above pick, descend, close, lift, above bin, lower, release, retreat.
    stages = [
        (pick_xy[0], pick_xy[1], 0.28, 0.0, 3),
        (pick_xy[0], pick_xy[1], 0.10, 0.0, 3),
        (pick_xy[0], pick_xy[1], 0.10, 1.0, 12),
        (pick_xy[0], pick_xy[1], 0.28, 1.0, 3),
        (bin_xy[0],  bin_xy[1],  0.28, 1.0, 3),
        (bin_xy[0],  bin_xy[1],  0.14, 1.0, 3),
        (bin_xy[0],  bin_xy[1],  0.14, 0.0, 12),
        (bin_xy[0],  bin_xy[1],  0.28, 0.0, 3),
    ]

    stage = state["stage"]
    x, y, z, grip, dwell_needed = stages[stage]
    cur = list(obs.ee_pos)
    d = [x - cur[0], y - cur[1], z - cur[2]]
    m = max(abs(d[0]), abs(d[1]), abs(d[2]))
    scale = min(1.0, 0.015 / max(m, 0.0001))
    pos = [cur[k] + d[k] * scale for k in range(3)]

    # Slerp toward the top-down pose in bounded increments.
    q = list(obs.ee_quat)
    dot = sum(q[k] * q_down[k] for k in range(4))
    goal = q_down if dot >= 0 else [-v for v in q_down]
    dot = abs(dot)
    if dot > 0.9995:
        q_cmd = goal
    else:
        import_dummy = 0
        theta = math.acos(min(1.0, dot))
        step = min(0.08, theta)
        a = math.sin(theta - step) / math.sin(theta)
        b = math.sin(step) / math.sin(theta)
        q_cmd = [a * q[k] + b * goal[k] for k in range(4)]

    dist = max(abs(x - cur[0]), abs(y - cur[1]), abs(z - cur[2]))
    if dist < 0.012:
        state["dwell"] += 1
        if state["dwell"] >= dwell_needed:
            state["stage"] += 1
            state["dwell"] = 0
            if state["stage"] >= len(stages):
                state["stage"] = 0
                state["item"] += 1
    else:
        state["dwell"] = 0

    return {
        "position": pos,
        "quaternion_wxyz": q_cmd,
        "gripper": grip,
    }
