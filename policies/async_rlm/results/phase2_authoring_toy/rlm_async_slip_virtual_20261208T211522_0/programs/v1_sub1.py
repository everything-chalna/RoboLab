def control(obs, state):
    left, right, wrist = obs.images
    phase = state.get("phase", "scan")
    tick = obs.tick
    ee = [float(v) for v in obs.ee_pos]
    target = list(ee)

    # Sparse grid scan; red pixels identify the cube. Keep the last estimate
    # through descent/grasp, when the EEF may cover it.
    def locate(frame, camera):
        best = None
        for r in range(2, frame.height, 3):
            for c in range(2, frame.width, 3):
                i = (r * frame.width + c) * 3
                p = frame.pixels
                if p[i] > 150 and p[i] > p[i + 1] * 1.6 and p[i] > p[i + 2] * 1.6:
                    if best is None:
                        best = [r, c, 1]
                    else:
                        best[0] += r
                        best[1] += c
                        best[2] += 1
        if best is None:
            return None
        r, c, n = best
        if camera == 0:
            return [0.2 + ((c / n) + 0.5) * 0.6 / frame.width,
                    -0.3 + ((r / n) + 0.5) * 0.6 / frame.height, None]
        return [None, None, 0.6 - ((r / n) + 0.5) * 0.6 / frame.height]

    xy = locate(left, 0)
    zz = locate(right, 1)
    cube = state.get("cube")
    if xy is not None and zz is not None:
        cube = [xy[0], xy[1], zz[2]]
        state["cube"] = cube
        state["last_seen"] = tick
    elif cube is None:
        # Keep scanning until both camera views see the cube.
        state["phase"] = "scan"
        return {"position": ee, "quaternion_wxyz": list(obs.ee_quat), "gripper": 0.0}

    if phase == "scan":
        if cube is None:
            return {"position": ee, "quaternion_wxyz": list(obs.ee_quat), "gripper": 0.0}
        phase = "above"
        state["phase"] = phase
        state["phase_tick"] = tick

    # Use retained position while the cube is occluded by the hand.
    if phase == "above":
        goal = [cube[0], cube[1], min(0.6, cube[2] + 0.12)]
        if abs(ee[0] - goal[0]) + abs(ee[1] - goal[1]) + abs(ee[2] - goal[2]) < 0.012:
            phase = "descend"
            state["phase"] = phase
            state["phase_tick"] = tick
    elif phase == "descend":
        goal = [cube[0], cube[1], 0.02]
        if abs(ee[0] - goal[0]) + abs(ee[1] - goal[1]) + abs(ee[2] - goal[2]) < 0.012:
            phase = "close"
            state["phase"] = phase
            state["phase_tick"] = tick
    elif phase == "close":
        goal = [cube[0], cube[1], 0.02]
        if obs.gripper_pos >= 0.55 or tick - state.get("phase_tick", tick) > 30:
            phase = "lift"
            state["phase"] = phase
            state["phase_tick"] = tick
    elif phase == "lift":
        goal = [cube[0], cube[1], 0.20]
        # A substantial change in the observed cube height/position signals a slip.
        if zz is not None and (abs(zz[2] - cube[2]) > 0.06 or
                               (xy is not None and (abs(xy[0] - cube[0]) > 0.06 or abs(xy[1] - cube[1]) > 0.06))):
            state["cube"] = [xy[0], xy[1], zz[2]]
            state["phase"] = "recover_open"
            state["phase_tick"] = tick
            goal = ee
            phase = "recover_open"
        elif ee[2] >= 0.195:
            phase = "hold"
            state["phase"] = phase
            state["phase_tick"] = tick
    elif phase == "hold":
        goal = [ee[0], ee[1], max(0.20, ee[2])]
        if zz is not None and zz[2] < 0.14:
            state["cube"] = [xy[0], xy[1], zz[2]] if xy is not None else [cube[0], cube[1], zz[2]]
            state["phase"] = "recover_open"
            state["phase_tick"] = tick
            phase = "recover_open"
            goal = ee
    elif phase == "recover_open":
        goal = ee
        if obs.gripper_pos <= 0.05:
            state["phase"] = "scan"
            state["cube"] = None
            state["phase_tick"] = tick
            phase = "scan"
    else:
        goal = ee

    if phase == "scan":
        gripper = 0.0
    elif phase == "close":
        gripper = 1.0
    elif phase == "recover_open":
        gripper = 0.0
    elif phase in ("lift", "hold"):
        gripper = 1.0
    else:
        gripper = 0.0

    # Limit each command to 4 cm from the measured EEF position.
    delta = [goal[i] - ee[i] for i in range(3)]
    distance = math.sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
    if distance > 0.04:
        scale = 0.04 / distance
        target = [ee[i] + delta[i] * scale for i in range(3)]
    else:
        target = goal

    return {"position": target, "quaternion_wxyz": list(obs.ee_quat), "gripper": gripper}
