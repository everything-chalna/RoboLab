def control(obs, state):
    # Phases are tick-counted because the cameras provide no calibrated world-to-pixel map.
    # This motion assumes the bowls are at the pictured table positions; adjust offsets if
    # the first wrist view shows the fingers missing the left bowl.
    p = list(obs.ee_pos)
    q = list(obs.ee_quat)
    phase = int(state.get("phase", 0))
    n = int(state.get("n", 0)) + 1

    # Image coordinates place the left bowl at roughly (+x, +y) and the right bowl
    # slightly farther forward and to the robot's right. Use conservative vertical moves.
    # EEF base_link target is above the fingertip contact plane.
    poses = [
        (0.48, 0.18, 0.28, 0.0),  # above left bowl, open
        (0.48, 0.18, 0.12, 0.0),  # descend to rim
        (0.48, 0.18, 0.12, 1.0),  # grasp
        (0.48, 0.18, 0.30, 1.0),  # lift
        (0.48, -0.12, 0.30, 1.0), # move over right bowl
        (0.48, -0.12, 0.13, 1.0), # lower onto bowl
        (0.48, -0.12, 0.13, 0.0), # release
        (0.48, -0.12, 0.30, 0.0), # retreat
    ]
    durations = [25, 12, 10, 15, 25, 12, 10, 15]
    if phase < len(poses):
        tx, ty, tz, g = poses[phase]
        if n >= durations[phase]:
            phase += 1
            n = 0
    else:
        tx, ty, tz, g = poses[-1]

    # Clamp each requested move to 4 cm from the measured EEF.
    dx, dy, dz = tx - p[0], ty - p[1], tz - p[2]
    d = math.sqrt(dx*dx + dy*dy + dz*dz)
    if d > 0.04:
        s = 0.04 / d
        tx, ty, tz = p[0] + dx*s, p[1] + dy*s, p[2] + dz*s

    state["phase"] = phase
    state["n"] = n
    return {"position": [tx, ty, tz], "quaternion_wxyz": q, "gripper": g}
