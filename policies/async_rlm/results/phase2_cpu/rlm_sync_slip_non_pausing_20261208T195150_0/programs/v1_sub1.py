def control(obs, state):
    def centroid(frame):
        sx, sy, count = 0.0, 0.0, 0
        p = frame.pixels
        for row in range(0, frame.height, 2):
            for col in range(0, frame.width, 2):
                i = 3 * (row * frame.width + col)
                if p[i] > 150 and p[i] > p[i + 1] + 70 and p[i] > p[i + 2] + 70:
                    sx += col + 0.5
                    sy += row + 0.5
                    count += 1
        if count:
            return (sx / count, sy / count)
        return None

    pos = list(obs.ee_pos)
    top = centroid(obs.images[0])
    side = centroid(obs.images[1])
    if top is not None:
        state["cube_xy"] = [
            0.2 + 0.6 * top[0] / obs.images[0].width,
            -0.3 + 0.6 * top[1] / obs.images[0].height,
        ]
    cube_z = None
    if side is not None:
        cube_z = 0.6 - 0.6 * side[1] / obs.images[1].height

    phase = state.get("phase", "approach")
    age = obs.tick - state.get("since", obs.tick)
    xy = state.get("cube_xy")
    target = list(pos)
    grip = 0.0
    next_phase = phase

    if xy is not None:
        dx, dy = xy[0] - pos[0], xy[1] - pos[1]
        aligned = dx * dx + dy * dy < 0.008 ** 2

        if phase == "approach":
            target = [pos[0], pos[1], 0.12]
            if pos[2] >= 0.10:
                target = [xy[0], xy[1], 0.12]
            if aligned and abs(pos[2] - 0.12) < 0.008:
                next_phase = "descend"

        elif phase == "descend":
            target = [xy[0], xy[1], 0.02 if aligned else max(pos[2], 0.07)]
            ready = aligned and abs(pos[2] - 0.02) < 0.006
            state["settled"] = state.get("settled", 0) + 1 if ready else 0
            if state["settled"] >= 4:
                next_phase = "close"
                state["grasp_pos"] = list(target)

        elif phase == "close":
            grip = 1.0
            target = [xy[0], xy[1], 0.02]
            grasped = 0.45 <= obs.gripper_pos <= 0.8 and aligned
            state["contact"] = state.get("contact", 0) + 1 if grasped else 0
            if state["contact"] >= 5:
                state["grasp_pos"] = list(pos)
                next_phase = "lift"
            elif age > 35:
                next_phase = "release"

        elif phase == "lift" or phase == "hold":
            grip = 1.0
            anchor = state.get("grasp_pos", pos)
            target = [anchor[0], anchor[1], 0.23]
            elevated = cube_z is not None and cube_z >= 0.15
            state["verified"] = state.get("verified", 0) + 1 if elevated else 0
            if state["verified"] >= 5:
                next_phase = "hold"
            failed = (
                obs.gripper_pos > 0.9
                or (cube_z is not None and pos[2] - cube_z > 0.06)
            )
            state["failed"] = state.get("failed", 0) + 1 if failed else 0
            if state["failed"] >= 4 or (
                phase == "lift" and age > 65 and not elevated
            ):
                next_phase = "release"

        elif phase == "release":
            grip = 0.0
            if age >= 8 and obs.gripper_pos < 0.15:
                next_phase = "approach"

    if next_phase != phase or "phase" not in state:
        state["phase"] = next_phase
        state["since"] = obs.tick
        state["settled"] = 0
        state["contact"] = 0
        state["verified"] = 0
        state["failed"] = 0

    target[0] = max(0.2, min(0.8, target[0]))
    target[1] = max(-0.4, min(0.4, target[1]))
    target[2] = max(0.0, min(0.6, target[2]))
    delta = [target[i] - pos[i] for i in range(3)]
    distance = math.sqrt(sum(v * v for v in delta))
    scale = min(1.0, 0.035 / max(distance, 0.000001))
    return {
        "position": [pos[i] + scale * delta[i] for i in range(3)],
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": grip,
    }
