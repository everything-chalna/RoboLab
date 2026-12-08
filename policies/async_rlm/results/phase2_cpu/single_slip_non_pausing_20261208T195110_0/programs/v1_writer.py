def control(obs, state):
    def locate(frame, vertical):
        sx = sy = count = 0
        pixels = frame.pixels
        for row in range(1, frame.height, 3):
            for col in range(1, frame.width, 3):
                i = 3 * (row * frame.width + col)
                if pixels[i] > 160 and pixels[i + 1] < 100 and pixels[i + 2] < 100:
                    sx += col + 0.5
                    sy += row + 0.5
                    count += 1
        if count == 0:
            return None
        x = 0.2 + 0.6 * sx / (count * frame.width)
        v = sy / (count * frame.height)
        return [x, 0.6 * (1.0 - v) if vertical else -0.3 + 0.6 * v]

    left = locate(obs.images[0], False)
    right = locate(obs.images[1], True)
    ee = list(obs.ee_pos)
    if left is not None and right is not None:
        cube = [(left[0] + right[0]) * 0.5, left[1], right[1]]
        state["cube"] = cube
        state["seen"] = obs.tick
    else:
        cube = state.get("cube", [0.55, 0.10, 0.02])

    phase = state.get("phase", "approach")
    age = obs.tick - state.get("since", obs.tick)
    fresh = obs.tick - state.get("seen", -1000) <= 3
    target = list(ee)
    grip = 0.0

    def transition(next_phase):
        state["phase"] = next_phase
        state["since"] = obs.tick

    if phase == "recover":
        target = [ee[0], ee[1], max(0.18, ee[2])]
        if age >= 8:
            transition("approach")

    elif phase == "approach":
        height = max(0.18, cube[2] + 0.12)
        if ee[2] < height - 0.015:
            target = [ee[0], ee[1], height]
        else:
            target = [cube[0], cube[1], height]
            if fresh and abs(ee[0] - cube[0]) < 0.008 and abs(ee[1] - cube[1]) < 0.008:
                transition("descend")

    elif phase == "descend":
        target = [cube[0], cube[1], max(0.02, cube[2])]
        if fresh and abs(ee[0] - cube[0]) < 0.009 and abs(ee[1] - cube[1]) < 0.009 and abs(ee[2] - cube[2]) < 0.009:
            state["grasp_position"] = list(target)
            transition("close")

    elif phase == "close":
        grip = 1.0
        target = state["grasp_position"]
        if age >= 10:
            if 0.35 < obs.gripper_pos < 0.85:
                state["lift_xy"] = [ee[0], ee[1]]
                transition("lift")
            elif age >= 20:
                transition("recover")

    elif phase == "lift" or phase == "hold":
        grip = 1.0
        xy = state.get("lift_xy", ee)
        target = [xy[0], xy[1], 0.27]
        slipped = fresh and (
            ee[2] - cube[2] > 0.045
            or abs(ee[0] - cube[0]) > 0.04
            or abs(ee[1] - cube[1]) > 0.04
        )
        if slipped or obs.gripper_pos > 0.92:
            grip = 0.0
            target = list(ee)
            transition("recover")
        elif phase == "lift" and ee[2] >= 0.26:
            transition("hold")

    target = [
        max(0.2, min(0.8, target[0])),
        max(-0.4, min(0.4, target[1])),
        max(0.0, min(0.6, target[2]))
    ]
    delta = [target[i] - ee[i] for i in range(3)]
    distance = math.sqrt(sum(d * d for d in delta))
    scale = min(1.0, 0.035 / max(distance, 0.000001))
    return {
        "position": [ee[i] + scale * delta[i] for i in range(3)],
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": grip
    }
