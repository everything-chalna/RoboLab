def control(obs, state):
    p = list(obs.ee_pos)
    detections = []
    for frame in obs.images[:2]:
        sx, sy, count = 0.0, 0.0, 0
        for r in range(0, frame.height, 2):
            for c in range(0, frame.width, 2):
                i = 3 * (r * frame.width + c)
                red, green, blue = frame.pixels[i:i + 3]
                if red > 150 and red > green + 70 and red > blue + 70:
                    sx += c + 0.5
                    sy += r + 0.5
                    count += 1
        detections.append(
            [sx / count / frame.width, sy / count / frame.height]
            if count else None
        )

    top, side = detections
    fresh = top is not None and side is not None
    if fresh:
        state["cube"] = [
            0.2 + 0.6 * top[0],
            -0.3 + 0.6 * top[1],
            0.6 - 0.6 * side[1],
        ]

    cube = state.get("cube")
    phase = state.get("phase", "reopen")
    target = list(p)
    g = 0.0

    if phase in ("lift", "hold") and obs.gripper_pos > 0.95:
        phase = "reopen"
        state["secure"] = 0
        state["elevated"] = 0

    if phase == "reopen":
        if obs.gripper_pos < 0.1 and fresh:
            phase = "clear"

    elif phase == "clear":
        target[2] = max(0.12, p[2])
        if p[2] >= 0.115 and fresh:
            phase = "approach"

    elif phase == "approach" and fresh:
        target = [cube[0], cube[1], max(0.12, cube[2] + 0.08)]
        if sum((target[i] - p[i])**2 for i in range(3)) < 0.006**2:
            phase = "descend"

    elif phase == "descend" and fresh:
        horizontal = math.sqrt(
            (p[0] - cube[0])**2 + (p[1] - cube[1])**2
        )
        target = [cube[0], cube[1], p[2]]
        if horizontal < 0.008:
            target[2] = max(cube[2], p[2] - 0.004)
        if horizontal < 0.008 and abs(p[2] - cube[2]) < 0.006:
            state["anchor"] = list(p)
            state["close_tick"] = obs.tick
            state["secure"] = 0
            phase = "close"

    elif phase == "close":
        target = list(state["anchor"])
        g = 1.0
        elapsed = obs.tick - state["close_tick"]
        if 0.45 < obs.gripper_pos < 0.8:
            state["secure"] = state.get("secure", 0) + 1
        else:
            state["secure"] = 0
        if obs.gripper_pos > 0.95 or elapsed > 60:
            phase = "reopen"
            g = 0.0
        elif elapsed >= 12 and state["secure"] >= 8:
            state["lift_start"] = p[2]
            state["elevated"] = 0
            phase = "lift"

    elif phase == "lift":
        g = 1.0
        if fresh:
            attached = (
                abs(cube[0] - p[0]) < 0.02
                and abs(cube[1] - p[1]) < 0.02
                and abs(cube[2] - p[2]) < 0.035
            )
            if not attached and p[2] > state["lift_start"] + 0.025:
                phase = "reopen"
                g = 0.0
            else:
                target = [
                    state["anchor"][0],
                    state["anchor"][1],
                    min(0.24, p[2] + 0.003),
                ]
                if attached and cube[2] >= 0.16:
                    state["elevated"] = state.get("elevated", 0) + 1
                else:
                    state["elevated"] = 0
                if state["elevated"] >= 4:
                    state["hold"] = list(p)
                    target = list(p)
                    phase = "hold"
                elif p[2] >= 0.239:
                    phase = "reopen"
                    g = 0.0

    elif phase == "hold":
        g = 1.0
        target = list(state["hold"])
        if fresh and (
            cube[2] < 0.15
            or abs(cube[0] - p[0]) > 0.025
            or abs(cube[1] - p[1]) > 0.025
        ):
            phase = "reopen"
            target = list(p)
            g = 0.0

    state["phase"] = phase
    target = [
        max(0.2, min(0.8, target[0])),
        max(-0.4, min(0.4, target[1])),
        max(0.0, min(0.6, target[2])),
    ]
    delta = [target[i] - p[i] for i in range(3)]
    distance = math.sqrt(sum(d * d for d in delta))
    scale = min(1.0, 0.04 / max(distance, 1e-12))
    return {
        "position": [p[i] + scale * delta[i] for i in range(3)],
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": g,
    }
