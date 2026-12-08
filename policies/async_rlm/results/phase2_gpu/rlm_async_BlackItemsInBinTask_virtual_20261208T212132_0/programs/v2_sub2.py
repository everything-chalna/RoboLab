def control(obs, state):
    # Fresh views show a gray open bin on the back-right of the table, a black
    # rectangular device near the front-right, a black mouse near the front,
    # and a dark strap-like item across the middle. Keep the initial orientation.
    q = list(obs.ee_quat)
    # These are approximate root-frame centers inferred from the two overhead views.
    # The flange is held around z=.20 so the downward-oriented fingertips reach the tabletop.
    items = [
        (0.57, -0.18),  # black rectangular device
        (0.62,  0.18),  # black mouse
        (0.54,  0.30),  # dark strap-like item
    ]
    bin_xy = (0.49, 0.12)

    if "phase" not in state:
        state["phase"] = 0
        state["idx"] = 0
        state["ticks"] = 0
        state["target"] = list(obs.ee_pos)

    phase = state["phase"]
    idx = state["idx"]
    state["ticks"] += 1

    if phase == 0:
        xy = items[idx]
        z = 0.20
        grip = 0.0
        timeout = 180
    elif phase == 1:
        xy = items[idx]
        z = 0.20
        grip = 0.0
        timeout = 40
    elif phase == 2:
        xy = items[idx]
        z = 0.20
        grip = 1.0
        timeout = 45
    elif phase == 3:
        xy = items[idx]
        z = 0.34
        grip = 1.0
        timeout = 150
    elif phase == 4:
        xy = bin_xy
        z = 0.34
        grip = 1.0
        timeout = 220
    else:
        xy = bin_xy
        z = 0.20
        grip = 0.0
        timeout = 50

    dest = [xy[0], xy[1], z]
    cur = list(obs.ee_pos)
    dx = dest[0] - cur[0]
    dy = dest[1] - cur[1]
    dz = dest[2] - cur[2]
    d = math.sqrt(dx*dx + dy*dy + dz*dz)
    if d > 0.04:
        scale = 0.04 / d
        dest = [cur[0] + dx*scale, cur[1] + dy*scale, cur[2] + dz*scale]

    if state["ticks"] >= timeout:
        state["ticks"] = 0
        if phase < 5:
            state["phase"] += 1
        else:
            state["phase"] = 0
            state["idx"] += 1
            if state["idx"] >= len(items):
                state["idx"] = 0

    return {"position": dest, "quaternion_wxyz": q, "gripper": grip}
