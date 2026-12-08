def control(obs, state):
    p = list(obs.ee_pos)
    q = list(obs.ee_quat)
    # Local gripper axis under the stated near-[0.707,0,0.707,0] orientation.
    # Offset flange toward -x so the fingertip region centers on the bowl.
    phase = int(state.get("phase", 0))
    targets = [
        (0.36,  0.18, 0.28, 0.0),  # approach left bowl
        (0.36,  0.18, 0.12, 0.0),  # descend
        (0.36,  0.18, 0.12, 1.0),  # grasp
        (0.36,  0.18, 0.32, 1.0),  # lift
        (0.36, -0.12, 0.32, 1.0),  # transfer
        (0.36, -0.12, 0.14, 1.0),  # place
        (0.36, -0.12, 0.14, 0.0),  # release
        (0.36, -0.12, 0.30, 0.0),  # retreat
    ]
    tol = [0.025, 0.018, 0.018, 0.025, 0.025, 0.018, 0.018, 0.03]
    # Advance only after arrival; generous tick limit still leaves ample time before 300.
    if phase < len(targets):
        tx, ty, tz, g = targets[phase]
        dx, dy, dz = tx-p[0], ty-p[1], tz-p[2]
        if dx*dx + dy*dy + dz*dz < tol[phase]*tol[phase]:
            phase += 1
            state["phase"] = phase
            if phase < len(targets):
                tx, ty, tz, g = targets[phase]
    else:
        tx, ty, tz, g = targets[-1]
    dx, dy, dz = tx-p[0], ty-p[1], tz-p[2]
    d = math.sqrt(dx*dx + dy*dy + dz*dz)
    if d > 0.04:
        s = 0.04/d
        tx, ty, tz = p[0]+s*dx, p[1]+s*dy, p[2]+s*dz
    state["phase"] = phase
    return {"position": [tx, ty, tz], "quaternion_wxyz": q, "gripper": g}
