def control(obs, state):
    def locate(frame):
        pixels = frame.pixels
        count = 0
        sx = 0.0
        sy = 0.0
        for row in range(0, frame.height, 2):
            for col in range(0, frame.width, 2):
                i = 3 * (row * frame.width + col)
                r = pixels[i]
                g = pixels[i + 1]
                b = pixels[i + 2]
                if r > 140 and r > g + 60 and r > b + 60:
                    sx += col + 0.5
                    sy += row + 0.5
                    count += 1
        if count:
            return [sx / count, sy / count]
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
        if left is None:
            cube[0] = 0.2 + right[0] * 0.6 / obs.images[1].width
    state["cube"] = cube

    phase = state.get("phase", "approach")
    started = state.get("started", obs.tick)

    def change(new_phase):
        state["phase"] = new_phase
        state["started"] = obs.tick

    if phase in ("lift", "hold"):
        separated = (
            right is not None and ee[2] - cube[2] > 0.045
        ) or (
            left is not None
            and (ee[0] - cube[0]) ** 2 + (ee[1] - cube[1]) ** 2 > 0.035 ** 2
        )
        bad = separated or obs.gripper_pos > 0.92
        state["bad_ticks"] = state.get("bad_ticks", 0) + 1 if bad else 0
        if state["bad_ticks"] >= 3:
            change("approach")
            phase = "approach"
            state["bad_ticks"] = 0

    gripper = 0.0

    if phase == "approach":
        goal = [cube[0], cube[1], min(0.50, max(0.12, cube[2] + 0.10))]
        error = sum((goal[i] - ee[i]) ** 2 for i in range(3))
        if error < 0.008 ** 2 and obs.gripper_pos < 0.15:
            change("descend")

    elif phase == "descend":
        goal = [cube[0], cube[1], max(0.015, cube[2])]
        horizontal = (goal[0] - ee[0]) ** 2 + (goal[1] - ee[1]) ** 2
        if horizontal < 0.007 ** 2 and abs(goal[2] - ee[2]) < 0.007:
            state["grasp_position"] = list(goal)
            change("close")

    elif phase == "close":
        goal = list(state["grasp_position"])
        gripper = 1.0
        if obs.tick - started >= 12:
            if 0.35 < obs.gripper_pos < 0.85:
                state["lift_position"] = [
                    goal[0], goal[1], min(0.55, max(0.25, goal[2] + 0.20))
                ]
                state["bad_ticks"] = 0
                change("lift")
            else:
                change("approach")
                gripper = 0.0

    else:
        goal = list(state["lift_position"])
        gripper = 1.0
        if phase == "lift" and abs(ee[2] - goal[2]) < 0.008:
            change("hold")

    goal[0] = max(0.2, min(0.8, goal[0]))
    goal[1] = max(-0.4, min(0.4, goal[1]))
    goal[2] = max(0.0, min(0.6, goal[2]))

    delta = [goal[i] - ee[i] for i in range(3)]
    distance = math.sqrt(sum(v * v for v in delta))
    scale = min(1.0, 0.025 / max(distance, 0.000001))
    target = [ee[i] + delta[i] * scale for i in range(3)]

    return {
        "position": target,
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": gripper,
    }
