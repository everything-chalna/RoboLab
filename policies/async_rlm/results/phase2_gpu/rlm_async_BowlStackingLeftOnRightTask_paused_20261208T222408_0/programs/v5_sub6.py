def control(obs, state):
    import_dummy = None
    # Phases advance only after the EEF reaches its target and dwell completes.
    phases = [
        ([0.38, 0.21, 0.29], 0.0, 2),  # approach left bowl, shifted toward its observed position
        ([0.38, 0.21, 0.215], 0.0, 3),
        ([0.38, 0.21, 0.215], 1.0, 12),
        ([0.38, 0.21, 0.31], 1.0, 3),
        ([0.38, -0.05, 0.31], 1.0, 2),
        ([0.38, -0.05, 0.205], 1.0, 3),
        ([0.38, -0.05, 0.205], 0.0, 12),
        ([0.38, -0.05, 0.31], 0.0, 2),
    ]
    if "phase" not in state:
        state["phase"] = 0
        state["dwell"] = 0
    i = min(state["phase"], len(phases) - 1)
    target, grip, dwell = phases[i]
    p = list(obs.ee_pos)
    d = [target[j] - p[j] for j in range(3)]
    dist = (sum(v * v for v in d)) ** 0.5
    step = min(0.045, dist)
    pos = [p[j] + (d[j] * step / dist if dist > 1e-8 else 0.0) for j in range(3)]
    if dist <= 0.008:
        state["dwell"] += 1
        if state["dwell"] >= dwell:
            state["phase"] = min(i + 1, len(phases) - 1)
            state["dwell"] = 0
    else:
        state["dwell"] = 0
    return {"position": pos, "quaternion_wxyz": list(obs.ee_quat), "gripper": grip}
