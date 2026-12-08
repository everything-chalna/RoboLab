def control(obs, state):
    p = list(obs.ee_pos)
    phase = state.get("phase", "locate")
    g = 0.0

    # Sparse sampling; image coordinates refer to pixel centres.
    if phase in ("locate", "approach", "descend"):
        frame = obs.images[0]
        cols, rows = [], []
        for r in range(0, frame.height, 3):
            for c in range(0, frame.width, 3):
                i = 3 * (r * frame.width + c)
                red = frame.pixels[i]
                green = frame.pixels[i + 1]
                blue = frame.pixels[i + 2]
                if red > 150 and red > green + 70 and red > blue + 70:
                    cols.append(c)
                    rows.append(r)
        if cols:
            state["cube"] = [
                0.2 + (sum(cols) / len(cols) + 0.5) * 0.6 / frame.width,
                -0.3 + (sum(rows) / len(rows) + 0.5) * 0.6 / frame.height,
            ]
            if phase == "locate":
                phase = "approach"

    target = list(p)
    cube = state.get("cube")
    if cube:
        x, y = cube
        horizontal_error = math.sqrt((p[0] - x)**2 + (p[1] - y)**2)

        if phase == "approach":
            target = [x, y, 0.16]
            if horizontal_error < 0.008 and abs(p[2] - 0.16) < 0.008:
                phase = "descend"

        elif phase == "descend":
            target = [x, y, 0.02]
            if horizontal_error < 0.008 and abs(p[2] - 0.02) < 0.006:
                phase = "close"
                state["close_tick"] = obs.tick
                state["secure"] = 0
                state["grasp_target"] = [x, y, 0.02]

        elif phase == "close":
            target = state["grasp_target"]
            g = 1.0
            if 0.50 <= obs.gripper_pos <= 0.70:
                state["secure"] = state.get("secure", 0) + 1
            else:
                state["secure"] = 0
            elapsed = obs.tick - state["close_tick"]
            if elapsed >= 25 and state["secure"] >= 8:
                phase = "lift"
            elif elapsed >= 60:
                phase = "reopen"
                state["open_tick"] = obs.tick

        elif phase == "reopen":
            target = state["grasp_target"]
            if obs.tick - state["open_tick"] >= 20 and obs.gripper_pos < 0.1:
                phase = "approach"

        elif phase in ("lift", "hold"):
            grasp = state["grasp_target"]
            target = [grasp[0], grasp[1], 0.25]
            g = 1.0
            if abs(p[2] - 0.25) < 0.005:
                phase = "hold"

    state["phase"] = phase
    delta = [target[i] - p[i] for i in range(3)]
    distance = math.sqrt(sum(d * d for d in delta))
    scale = min(1.0, 0.04 / max(distance, 1e-12))

    return {
        "position": [p[i] + scale * delta[i] for i in range(3)],
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": g,
    }
