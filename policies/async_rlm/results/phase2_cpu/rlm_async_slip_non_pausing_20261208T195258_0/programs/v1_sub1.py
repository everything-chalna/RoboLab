def control(obs, state):
    centers = []
    for frame in obs.images[:2]:
        sx, sy, count = 0.0, 0.0, 0
        p = frame.pixels
        for row in range(0, frame.height, 2):
            for col in range(0, frame.width, 2):
                i = 3 * (row * frame.width + col)
                if p[i] > 150 and p[i] > 2 * p[i + 1] and p[i] > 2 * p[i + 2]:
                    sx += col + 0.5
                    sy += row + 0.5
                    count += 1
        centers.append(
            (sx / count / frame.width, sy / count / frame.height)
            if count else None
        )

    ee = list(obs.ee_pos)
    phase = state.get("phase", "approach")
    target = list(ee)
    grip = 1.0 if phase in ("close", "lift") else 0.0

    if centers[0] is not None and centers[1] is not None:
        cube = [
            0.2 + 0.6 * centers[0][0],
            -0.3 + 0.6 * centers[0][1],
            0.6 - 0.6 * centers[1][1],
        ]
        horizontal = math.sqrt(
            (cube[0] - ee[0]) ** 2 + (cube[1] - ee[1]) ** 2
        )
        vertical = abs(cube[2] - ee[2])

        if phase == "approach":
            target = list(cube)
            grip = 0.0
            if horizontal < 0.009 and vertical < 0.009 and obs.gripper_pos < 0.15:
                phase = "close"
                state["started"] = obs.tick
                grip = 1.0

        elif phase == "close":
            target = list(cube)
            grip = 1.0
            age = obs.tick - state["started"]
            if age >= 5 and 0.4 < obs.gripper_pos < 0.8:
                phase = "lift"
                state["started"] = obs.tick
                state["base_z"] = cube[2]
                state["verified"] = False
                state["offset"] = [ee[i] - cube[i] for i in range(3)]
            elif age > 20 or horizontal > 0.02 or vertical > 0.025:
                phase = "approach"
                grip = 0.0

        elif phase == "lift":
            age = obs.tick - state["started"]
            offset = state["offset"]
            if cube[2] > state["base_z"] + 0.025 and 0.4 < obs.gripper_pos < 0.8:
                state["verified"] = True

            slipped = (
                horizontal > 0.025
                or vertical > 0.035
                or obs.gripper_pos > 0.85
                or obs.gripper_pos < 0.3
                or (age > 25 and not state["verified"])
            )
            if slipped:
                phase = "approach"
                grip = 0.0
                target = list(cube)
            else:
                target = [
                    cube[0] + offset[0],
                    cube[1] + offset[1],
                    0.23 + offset[2],
                ]
                grip = 1.0

    state["phase"] = phase
    target = [
        max(0.2, min(0.8, target[0])),
        max(-0.4, min(0.4, target[1])),
        max(0.0, min(0.6, target[2])),
    ]
    delta = [target[i] - ee[i] for i in range(3)]
    distance = math.sqrt(sum(d * d for d in delta))
    scale = min(1.0, 0.035 / max(distance, 0.000001))
    return {
        "position": [ee[i] + scale * delta[i] for i in range(3)],
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": grip,
    }
