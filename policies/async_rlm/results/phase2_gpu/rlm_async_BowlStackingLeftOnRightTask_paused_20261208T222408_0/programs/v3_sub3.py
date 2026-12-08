def control(obs, state):
    # The wrist view shows the fingers extending below the flange; the flange
    # at x=0.36 is already over the left bowl, so keep that grasp location.
    phases = [
        ([0.36, 0.17, 0.235], 0, 0),  # arrive over left bowl
        ([0.36, 0.17, 0.235], 1, 12), # close and dwell
        ([0.36, 0.17, 0.32],  1, 0),  # lift
        ([0.52, 0.17, 0.32],  1, 0),  # move above right bowl
        ([0.52, 0.17, 0.235], 1, 0),  # lower to stack
        ([0.52, 0.17, 0.235], 0, 10), # release and dwell
        ([0.52, 0.17, 0.32],  0, 0),  # retreat
    ]
    i = min(int(state.get("phase", 0)), len(phases) - 1)
    target, grip, dwell = phases[i]
    p = list(obs.ee_pos)
    arrived = all(abs(p[j] - target[j]) < 0.012 for j in range(3))
    if arrived:
        state["dwell"] = int(state.get("dwell", 0)) + 1
        if state["dwell"] >= max(1, dwell):
            state["phase"] = i + 1
            state["dwell"] = 0
    else:
        state["dwell"] = 0

    # Clamp each step to 4.5 cm and stay within the host's 5 cm target limit.
    step = [target[j] - p[j] for j in range(3)]
    d = max(abs(v) for v in step)
    if d > 0.045:
        step = [v * 0.045 / d for v in step]
    out = [p[j] + step[j] for j in range(3)]
    return {
        "position": out,
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": grip,
    }
