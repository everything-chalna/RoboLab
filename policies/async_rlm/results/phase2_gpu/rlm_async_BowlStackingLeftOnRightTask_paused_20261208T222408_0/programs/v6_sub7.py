def control(obs, state):
    # The wrist view shows the bowl well left and above the fingertips, so the
    # pickup flange needs a substantial shift toward the bowl before closing.
    phase = state.get("phase", 0)
    count = state.get("count", 0)
    p = list(obs.ee_pos)
    q = list(obs.ee_quat)

    # Move toward the observed bowl from the v5 pickup, then grasp, lift, transfer.
    targets = [
        (0.38, 0.27, 0.215, 0.0),  # approach bowl; open
        (0.38, 0.27, 0.215, 0.0),  # settle
        (0.38, 0.27, 0.215, 1.0),  # close
        (0.38, 0.27, 0.215, 1.0),  # close dwell
        (0.38, 0.27, 0.31, 1.0),   # lift
        (0.38, -0.05, 0.31, 1.0),  # transfer
        (0.38, -0.05, 0.205, 1.0), # place
        (0.38, -0.05, 0.205, 0.0), # release
    ]
    durations = [5, 2, 1, 8, 6, 8, 6, 6]
    x, y, z, grip = targets[phase]
    dx, dy, dz = x - p[0], y - p[1], z - p[2]
    d = math.sqrt(dx*dx + dy*dy + dz*dz)
    if d > 0.045:
        s = 0.045 / d
        x, y, z = p[0] + dx*s, p[1] + dy*s, p[2] + dz*s
    count += 1
    if count >= durations[phase]:
        phase = min(phase + 1, len(targets) - 1)
        count = 0
    state["phase"], state["count"] = phase, count
    return {"position": [x, y, z], "quaternion_wxyz": q, "gripper": grip}
