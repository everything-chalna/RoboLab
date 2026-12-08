def control(obs, state):
    def locate(frame):
        pixels = frame.pixels
        rows = 0.0
        cols = 0.0
        count = 0
        for row in range(1, frame.height, 3):
            for col in range(1, frame.width, 3):
                i = 3 * (row * frame.width + col)
                if pixels[i] > 150 and pixels[i + 1] < 100 and pixels[i + 2] < 100:
                    rows += row + 0.5
                    cols += col + 0.5
                    count += 1
        if count:
            return [cols / count, rows / count]
        return None

    ee = list(obs.ee_pos)
    left = locate(obs.images[0])
    right = locate(obs.images[1])
    cube = list(state.get("cube", [0.55, 0.10, 0.02]))
    if left is not None:
        cube[0] = 0.2 + left[0] * 0.6 / obs.images[0].width
        cube[1] = -0.3 + left[1] * 0.6 / obs.images[0].height
    if right is not None:
        cube[2] = 0.6 - right[1] * 0.6 / obs.images[1].height
    state["cube"] = cube

    phase = state.get("phase", "approach")
    age = state.get("age", 0) + 1
    visible = left is not None and right is not None
    horizontal = max(abs(ee[0] - cube[0]), abs(ee[1] - cube[1]))
    vertical = abs(ee[2] - cube[2])

    if phase in ("lift", "hold") and visible:
        separated = horizontal > 0.035 or vertical > 0.045
        state["lost"] = state.get("lost", 0) + 1 if separated else 0
        if state["lost"] >= 2:
            phase = "release"
            age = 0
            state["lost"] = 0

    target = list(ee)
    grip = 0.0

    if phase == "release":
        target[2] = min(0.5, ee[2] + 0.025)
        if age >= 10 and obs.gripper_pos < 0.15:
            phase = "approach"
            age = 0

    elif phase == "approach":
        target = [cube[0], cube[1], min(0.5, cube[2] + 0.10)]
        if visible and horizontal < 0.009 and abs(ee[2] - target[2]) < 0.012:
            phase = "descend"
            age = 0

    elif phase == "descend":
        target = [cube[0], cube[1], max(0.02, cube[2])]
        if visible and horizontal < 0.009 and vertical < 0.010:
            phase = "close"
            age = 0
            state["grasp_position"] = list(target)

    elif phase == "close":
        grip = 1.0
        target = list(state["grasp_position"])
        if age >= 15:
            if visible and horizontal < 0.018 and vertical < 0.025 and 0.25 < obs.gripper_pos < 0.9:
                phase = "lift"
                age = 0
                state["lift_xy"] = [ee[0], ee[1]]
            else:
                phase = "release"
                age = 0

    elif phase in ("lift", "hold"):
        grip = 1.0
        xy = state["lift_xy"]
        target = [xy[0], xy[1], 0.25]
        if abs(ee[2] - 0.25) < 0.008:
            phase = "hold"

    state["phase"] = phase
    state["age"] = age

    target[0] = max(0.2, min(0.8, target[0]))
    target[1] = max(-0.4, min(0.4, target[1]))
    target[2] = max(0.0, min(0.6, target[2]))
    delta = [target[i] - ee[i] for i in range(3)]
    distance = math.sqrt(sum(d * d for d in delta))
    scale = min(1.0, 0.025 / max(distance, 0.000001))
    position = [ee[i] + scale * delta[i] for i in range(3)]

    return {
        "position": position,
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": grip,
    }
