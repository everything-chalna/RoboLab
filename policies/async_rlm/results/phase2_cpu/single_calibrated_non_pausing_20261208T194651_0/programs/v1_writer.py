def control(obs, state):
    p = list(obs.ee_pos)
    phase = state.get("phase", "approach")

    # Locate the cube using a sparse grid in the overhead XY image.
    frame = obs.images[0]
    pixels = frame.pixels
    sx, sy, count = 0.0, 0.0, 0
    for row in range(1, frame.height, 3):
        for col in range(1, frame.width, 3):
            i = 3 * (row * frame.width + col)
            r, g, b = pixels[i], pixels[i + 1], pixels[i + 2]
            if r > 150 and r > g + 70 and r > b + 70:
                sx += 0.2 + (col + 0.5) * 0.6 / frame.width
                sy += -0.3 + (row + 0.5) * 0.6 / frame.height
                count += 1

    if count:
        state["cube"] = [sx / count, sy / count]
    cube = state.get("cube")

    target = list(p)
    grip = 0.0
    if cube is not None:
        if phase == "approach":
            target = [cube[0], cube[1], max(0.12, p[2])]
            if abs(p[0] - cube[0]) < 0.006 and abs(p[1] - cube[1]) < 0.006:
                phase = "descend"

        elif phase == "descend":
            target = [cube[0], cube[1], 0.022]
            if (abs(p[0] - cube[0]) < 0.008
                    and abs(p[1] - cube[1]) < 0.008
                    and abs(p[2] - 0.022) < 0.006):
                state["grasp_pos"] = list(p)
                state["since"] = obs.tick
                phase = "close"

        elif phase == "close":
            target = state["grasp_pos"]
            grip = 1.0
            if obs.tick - state["since"] >= 12:
                if 0.35 < obs.gripper_pos < 0.85:
                    state["lift_pos"] = [p[0], p[1], 0.25]
                    phase = "lift"
                else:
                    state["since"] = obs.tick
                    phase = "release"

        elif phase == "lift":
            target = state["lift_pos"]
            grip = 1.0
            if obs.gripper_pos > 0.9 or obs.gripper_pos < 0.25:
                state["since"] = obs.tick
                phase = "release"

        elif phase == "release":
            target = [p[0], p[1], max(0.12, p[2])]
            if obs.tick - state["since"] >= 12 and obs.gripper_pos < 0.15:
                phase = "approach"

    state["phase"] = phase

    # Bound each commanded displacement below the host's safety limit.
    delta = [target[i] - p[i] for i in range(3)]
    distance = math.sqrt(sum(d * d for d in delta))
    scale = min(1.0, 0.04 / max(distance, 0.000001))
    return {
        "position": [p[i] + delta[i] * scale for i in range(3)],
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": grip,
    }
