def control(obs, state):
    p = list(obs.ee_pos)
    phase = state.get("phase", "locate")

    if phase == "locate":
        frame = obs.images[0]
        cols, rows = [], []
        for row in range(0, frame.height, 2):
            for col in range(0, frame.width, 2):
                i = 3 * (row * frame.width + col)
                r, g, b = frame.pixels[i:i + 3]
                if r > 140 and r > g + 70 and r > b + 70:
                    cols.append(col)
                    rows.append(row)
        if cols:
            # Refine only the small neighborhood around sparse detections.
            cs, rs = [], []
            for row in range(max(0, min(rows) - 3),
                             min(frame.height, max(rows) + 4)):
                for col in range(max(0, min(cols) - 3),
                                 min(frame.width, max(cols) + 4)):
                    i = 3 * (row * frame.width + col)
                    r, g, b = frame.pixels[i:i + 3]
                    if r > 140 and r > g + 70 and r > b + 70:
                        cs.append(col)
                        rs.append(row)
            state["cube"] = [
                0.2 + (sum(cs) / len(cs) + 0.5) * 0.6 / frame.width,
                -0.3 + (sum(rs) / len(rs) + 0.5) * 0.6 / frame.height
            ]
            phase = "approach"
        else:
            return {"position": p, "quaternion_wxyz": list(obs.ee_quat),
                    "gripper": 0.0}

    x, y = state["cube"]
    goal = [x, y, 0.14]
    grip = 0.0

    if phase == "approach":
        if sum((p[i] - goal[i]) ** 2 for i in range(3)) < 0.006 ** 2:
            phase = "descend"

    if phase == "descend":
        goal = [x, y, 0.02]
        if ((p[0] - x) ** 2 + (p[1] - y) ** 2 < 0.006 ** 2
                and abs(p[2] - 0.02) < 0.005):
            phase = "close"
            state["close_tick"] = obs.tick
            state["grip_ticks"] = 0

    if phase == "close":
        goal = [x, y, 0.02]
        grip = 1.0
        if 0.45 <= obs.gripper_pos <= 0.75:
            state["grip_ticks"] = state.get("grip_ticks", 0) + 1
        else:
            state["grip_ticks"] = 0
        if (obs.tick - state["close_tick"] >= 12
                and state["grip_ticks"] >= 6):
            phase = "lift"
        elif obs.tick - state["close_tick"] > 45:
            phase = "reopen"
            state["open_tick"] = obs.tick

    if phase == "reopen":
        goal = [x, y, 0.02]
        grip = 0.0
        if obs.tick - state["open_tick"] >= 15 and obs.gripper_pos < 0.1:
            phase = "locate"

    if phase == "lift" or phase == "hold":
        goal = [x, y, 0.25]
        grip = 1.0
        if sum((p[i] - goal[i]) ** 2 for i in range(3)) < 0.005 ** 2:
            phase = "hold"

    state["phase"] = phase
    delta = [goal[i] - p[i] for i in range(3)]
    distance = math.sqrt(sum(d * d for d in delta))
    scale = min(1.0, 0.04 / max(distance, 0.000001))
    return {
        "position": [p[i] + scale * delta[i] for i in range(3)],
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": grip
    }
