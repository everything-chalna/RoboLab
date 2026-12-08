def control(obs, state):
    phase = state.get("phase", "locate")
    pos = list(obs.ee_pos)

    if phase == "locate":
        frame = obs.images[0]
        cols, rows = [], []
        for r in range(0, frame.height, 2):
            for c in range(0, frame.width, 2):
                i = 3 * (r * frame.width + c)
                red, green, blue = frame.pixels[i:i + 3]
                if red > 150 and red > green + 80 and red > blue + 80:
                    cols.append(c + 0.5)
                    rows.append(r + 0.5)
        if cols:
            state["cube"] = [
                0.2 + 0.6 * sum(cols) / len(cols) / frame.width,
                -0.3 + 0.6 * sum(rows) / len(rows) / frame.height,
            ]
            phase = "above"

    target = list(pos)
    grip = 0.0

    if phase != "locate":
        x, y = state["cube"]
        if phase == "above":
            target = [x, y, 0.20]
            if sum((target[i] - pos[i]) ** 2 for i in range(3)) < 0.000025:
                phase = "descend"
        elif phase == "descend":
            target = [x, y, 0.02]
            if sum((target[i] - pos[i]) ** 2 for i in range(3)) < 0.000009:
                phase = "close"
                state["close_tick"] = obs.tick
        elif phase == "close":
            target = [x, y, 0.02]
            grip = 1.0
            if obs.tick - state["close_tick"] >= 20:
                phase = "lift"
        elif phase == "lift":
            target = [x, y, 0.25]
            grip = 1.0
            if sum((target[i] - pos[i]) ** 2 for i in range(3)) < 0.000009:
                phase = "hold"
        elif phase == "hold":
            target = [x, y, 0.25]
            grip = 1.0

    state["phase"] = phase
    delta = [target[i] - pos[i] for i in range(3)]
    distance = math.sqrt(sum(d * d for d in delta))
    scale = min(1.0, 0.04 / distance) if distance > 0.0 else 1.0
    return {
        "position": [pos[i] + scale * delta[i] for i in range(3)],
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": grip,
    }
