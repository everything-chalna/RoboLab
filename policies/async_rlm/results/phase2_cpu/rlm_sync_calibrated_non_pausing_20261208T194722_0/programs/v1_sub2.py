def control(obs, state):
    pos = list(obs.ee_pos)
    if "cube_xy" not in state:
        frame = obs.images[0]
        pixels = frame.pixels
        cols = 0.0
        rows = 0.0
        count = 0
        for row in range(0, frame.height, 2):
            for col in range(0, frame.width, 2):
                i = 3 * (row * frame.width + col)
                r, g, b = pixels[i], pixels[i + 1], pixels[i + 2]
                if r > 120 and r > 1.5 * g and r > 1.5 * b:
                    cols += col + 0.5
                    rows += row + 0.5
                    count += 1
        if count:
            state["cube_xy"] = [
                0.2 + (cols / count) * 0.6 / frame.width,
                -0.3 + (rows / count) * 0.6 / frame.height,
            ]
            state["phase"] = "above"
        else:
            return {
                "position": pos,
                "quaternion_wxyz": list(obs.ee_quat),
                "gripper": 0.0,
            }

    x, y = state["cube_xy"]
    phase = state["phase"]
    z = 0.18 if phase == "above" else 0.02
    if phase == "lift":
        z = 0.23

    distance = math.sqrt(
        (x - pos[0]) ** 2 + (y - pos[1]) ** 2 + (z - pos[2]) ** 2
    )
    if phase == "above" and distance <= 0.008:
        phase = "descend"
    elif phase == "descend" and distance <= 0.008:
        phase = "close"
        state["close_tick"] = obs.tick
    elif phase == "close" and obs.tick - state["close_tick"] >= 15:
        phase = "lift"
    state["phase"] = phase

    z = 0.18 if phase == "above" else 0.02
    if phase == "lift":
        z = 0.23
    target = [x, y, z]
    delta = [target[i] - pos[i] for i in range(3)]
    length = math.sqrt(sum(d * d for d in delta))
    scale = min(1.0, 0.04 / length) if length > 0.0 else 1.0

    return {
        "position": [pos[i] + scale * delta[i] for i in range(3)],
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": 1.0 if phase in ("close", "lift") else 0.0,
    }
