def control(obs, state):
    phase = state.get("phase", "approach")
    pos = list(obs.ee_pos)

    if phase == "approach":
        frame = obs.images[0]
        count = 0
        cols = 0.0
        rows = 0.0
        for row in range(0, frame.height, 2):
            for col in range(0, frame.width, 2):
                i = 3 * (row * frame.width + col)
                r = frame.pixels[i]
                g = frame.pixels[i + 1]
                b = frame.pixels[i + 2]
                if r > 120 and r > 1.5 * g and r > 1.5 * b:
                    count += 1
                    cols += col + 0.5
                    rows += row + 0.5
        if count == 0:
            state["phase"] = phase
            return {
                "position": pos,
                "quaternion_wxyz": list(obs.ee_quat),
                "gripper": 0.0,
            }
        state["xy"] = [
            0.2 + (cols / count) * 0.6 / frame.width,
            -0.3 + (rows / count) * 0.6 / frame.height,
        ]

    x, y = state["xy"]
    if phase == "approach":
        distance = math.sqrt(
            (x - pos[0]) ** 2 + (y - pos[1]) ** 2
            + (0.18 - pos[2]) ** 2
        )
        if distance <= 0.008:
            phase = "descend"

    if phase == "descend":
        distance = math.sqrt(
            (x - pos[0]) ** 2 + (y - pos[1]) ** 2
            + (0.02 - pos[2]) ** 2
        )
        if distance <= 0.005:
            phase = "close"
            state["close_start"] = obs.tick

    if phase == "close" and obs.tick - state["close_start"] >= 20:
        phase = "lift"

    state["phase"] = phase
    z = 0.18 if phase == "approach" else (
        0.24 if phase == "lift" else 0.02
    )
    target = [x, y, z]
    delta = [target[i] - pos[i] for i in range(3)]
    distance = math.sqrt(sum(d * d for d in delta))
    if distance > 0.04:
        target = [pos[i] + delta[i] * 0.04 / distance for i in range(3)]

    return {
        "position": target,
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": 1.0 if phase in ("close", "lift") else 0.0,
    }
