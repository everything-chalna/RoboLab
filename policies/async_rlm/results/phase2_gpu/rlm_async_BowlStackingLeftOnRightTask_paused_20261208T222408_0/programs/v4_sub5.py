def control(obs, state):
    p = list(obs.ee_pos)
    q = list(obs.ee_quat)
    # From the fresh wrist view, the fingers are beside the left bowl rim.
    # Correct the failed grasp by moving the flange about 2 cm toward the
    # bowl's near/right rim in the image (robot-root +x, -y), then descend.
    phases = ["above", "descend", "grasp", "lift", "transfer", "lower", "release", "done"]
    phase = state.get("phase", "above")
    target = state.get("target", [0.38, 0.13, 0.29])
    grip = 0.0
    dwell = int(state.get("dwell", 0))

    if phase == "above":
        target = [0.38, 0.13, 0.29]
        if sum((p[i]-target[i])**2 for i in range(3)) < 0.0004:
            phase = "descend"
    elif phase == "descend":
        target = [0.38, 0.13, 0.215]
        if sum((p[i]-target[i])**2 for i in range(3)) < 0.0004:
            phase = "grasp"
            dwell = 0
    elif phase == "grasp":
        target = [0.38, 0.13, 0.215]
        grip = 1.0
        dwell += 1
        if dwell >= 12:
            phase = "lift"
    elif phase == "lift":
        target = [0.38, 0.13, 0.31]
        grip = 1.0
        if sum((p[i]-target[i])**2 for i in range(3)) < 0.0004:
            phase = "transfer"
    elif phase == "transfer":
        # Left bowl center is about 0.18 m left of the right bowl center.
        target = [0.38, -0.05, 0.31]
        grip = 1.0
        if sum((p[i]-target[i])**2 for i in range(3)) < 0.0004:
            phase = "lower"
    elif phase == "lower":
        target = [0.38, -0.05, 0.205]
        grip = 1.0
        if sum((p[i]-target[i])**2 for i in range(3)) < 0.0004:
            phase = "release"
            dwell = 0
    elif phase == "release":
        target = [0.38, -0.05, 0.205]
        grip = 0.0
        dwell += 1
        if dwell >= 10:
            phase = "done"
    else:
        target = p
        grip = 0.0

    # Euclidean step clamp, keeping each target close and safe.
    d = [target[i] - p[i] for i in range(3)]
    n = math.sqrt(sum(v*v for v in d))
    if n > 0.045:
        target = [p[i] + 0.045*d[i]/n for i in range(3)]

    state["phase"] = phase
    state["target"] = target
    state["dwell"] = dwell
    return {"position": target, "quaternion_wxyz": q, "gripper": grip}
