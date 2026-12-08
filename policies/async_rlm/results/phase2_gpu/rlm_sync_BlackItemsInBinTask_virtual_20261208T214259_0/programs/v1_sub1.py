def control(obs, state):
    q = list(obs.ee_quat)
    # Image-based estimates: tabletop black items are the long black strap,
    # the small black oblong object, and the black keyboard/mouse-like pieces.
    # Fixed root-frame pick points are approximate; bin is the gray tub at left.
    if "phase" not in state:
        state["phase"] = 0
        state["step"] = 0
        state["home"] = [0.36, 0.0, 0.472]
        # Sequentially approach, close, lift, transfer to bin, release, retreat.
        state["items"] = [
            ([0.50, -0.20, 0.12], [0.28, 0.20, 0.22]),  # strap
            ([0.48,  0.06, 0.12], [0.28, 0.20, 0.22]),  # black oblong item
            ([0.58,  0.18, 0.12], [0.28, 0.20, 0.22]),  # keyboard-like item
            ([0.40,  0.28, 0.12], [0.28, 0.20, 0.22]),  # small black item
        ]
    phase = state["phase"]
    step = state["step"]
    if phase >= len(state["items"]):
        return {"position": list(obs.ee_pos), "quaternion_wxyz": q, "gripper": 0.0}
    pick, drop = state["items"][phase]
    # Waypoints are individually limited to small increments and remain close
    # to the measured pose so the host's bounded-target checks accept them.
    seq = [
        (pick[0], pick[1], 0.30, 0.0, 8),
        (pick[0], pick[1], pick[2], 0.0, 12),
        (pick[0], pick[1], pick[2], 1.0, 18),
        (pick[0], pick[1], 0.30, 1.0, 12),
        (drop[0], drop[1], 0.30, 1.0, 20),
        (drop[0], drop[1], 0.12, 1.0, 10),
        (drop[0], drop[1], 0.12, 0.0, 14),
        (drop[0], drop[1], 0.30, 0.0, 10),
    ]
    target = seq[step]
    dest = [target[0], target[1], target[2]]
    cur = list(obs.ee_pos)
    d = [dest[i] - cur[i] for i in range(3)]
    m = max(abs(d[0]), abs(d[1]), abs(d[2]))
    scale = min(1.0, 0.035 / max(m, 0.0001))
    pos = [cur[i] + d[i] * scale for i in range(3)]
    if obs.tick % target[4] == 0:
        state["step"] += 1
        if state["step"] >= len(seq):
            state["step"] = 0
            state["phase"] += 1
    return {"position": pos, "quaternion_wxyz": q, "gripper": target[3]}
