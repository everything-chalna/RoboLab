def control(obs, state):
    def locate(frame):
        pixels = frame.pixels
        sx = 0.0
        sy = 0.0
        count = 0
        for row in range(0, frame.height, 2):
            for col in range(0, frame.width, 2):
                i = 3 * (row * frame.width + col)
                if pixels[i] > 150 and pixels[i + 1] < 100 and pixels[i + 2] < 100:
                    sx += col + 0.5
                    sy += row + 0.5
                    count += 1
        if count:
            return [sx / count, sy / count]
        return None

    left = locate(obs.images[0])
    right = locate(obs.images[1])
    p = list(obs.ee_pos)

    if "phase" not in state:
        state["phase"] = "approach"
        state["cube"] = [0.55, 0.10, 0.02]
        state["since"] = obs.tick

    cube = state["cube"]
    if left is not None:
        cube[0] = 0.2 + left[0] * 0.6 / obs.images[0].width
        cube[1] = -0.3 + left[1] * 0.6 / obs.images[0].height
    if right is not None:
        cube[2] = 0.6 - right[1] * 0.6 / obs.images[1].height

    def enter(phase):
        state["phase"] = phase
        state["since"] = obs.tick

    phase = state["phase"]
    age = obs.tick - state["since"]
    target = list(p)
    grip = 0.0

    if phase == "approach":
        target = [cube[0], cube[1], max(0.12, cube[2] + 0.08)]
        if (abs(p[0] - target[0]) < 0.006 and
                abs(p[1] - target[1]) < 0.006 and
                abs(p[2] - target[2]) < 0.008 and
                obs.gripper_pos < 0.15):
            enter("descend")

    elif phase == "descend":
        target = [cube[0], cube[1], max(0.02, cube[2])]
        if (abs(p[0] - target[0]) < 0.006 and
                abs(p[1] - target[1]) < 0.006 and
                abs(p[2] - target[2]) < 0.006):
            state["grasp_position"] = list(target)
            enter("close")

    elif phase == "close":
        target = state["grasp_position"]
        grip = 1.0
        if age >= 15:
            if 0.35 < obs.gripper_pos < 0.85:
                state["lift_start_z"] = p[2]
                enter("lift")
            else:
                enter("release")

    elif phase == "lift":
        target = [
            state["grasp_position"][0],
            state["grasp_position"][1],
            0.25
        ]
        grip = 1.0
        if obs.gripper_pos > 0.9:
            enter("release")
        elif p[2] >= 0.24:
            if right is not None and cube[2] < 0.15:
                enter("release")
            else:
                enter("hold")

    elif phase == "hold":
        target = [
            state["grasp_position"][0],
            state["grasp_position"][1],
            0.25
        ]
        grip = 1.0
        if (obs.gripper_pos > 0.9 or
                (right is not None and cube[2] < 0.15)):
            enter("release")

    elif phase == "release":
        target = list(p)
        grip = 0.0
        if age >= 15 and obs.gripper_pos < 0.15:
            enter("retreat")

    elif phase == "retreat":
        target = [p[0], p[1], 0.14]
        if abs(p[2] - 0.14) < 0.008:
            enter("approach")

    target[0] = max(0.2, min(0.8, target[0]))
    target[1] = max(-0.4, min(0.4, target[1]))
    target[2] = max(0.0, min(0.6, target[2]))
    delta = [target[i] - p[i] for i in range(3)]
    distance = math.sqrt(sum(d * d for d in delta))
    scale = min(1.0, 0.025 / max(distance, 0.000001))

    return {
        "position": [p[i] + scale * delta[i] for i in range(3)],
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": grip
    }
