def control(obs, state):
    def locate(frame):
        p, w, h = frame.pixels, frame.width, frame.height
        hits = []
        for r in range(0, h, 3):
            for c in range(0, w, 3):
                i = 3 * (r * w + c)
                if p[i] > 150 and p[i + 1] < 100 and p[i + 2] < 100:
                    hits.append((r, c))
        if not hits:
            return None
        r0 = max(0, min(v[0] for v in hits) - 3)
        r1 = min(h, max(v[0] for v in hits) + 4)
        c0 = max(0, min(v[1] for v in hits) - 3)
        c1 = min(w, max(v[1] for v in hits) + 4)
        sr, sc, n = 0.0, 0.0, 0
        for r in range(r0, r1):
            for c in range(c0, c1):
                i = 3 * (r * w + c)
                if p[i] > 150 and p[i + 1] < 100 and p[i + 2] < 100:
                    sr += r + 0.5
                    sc += c + 0.5
                    n += 1
        return (sr / n, sc / n)

    ee = list(obs.ee_pos)
    left = locate(obs.images[0])
    right = locate(obs.images[1])
    cube = None
    if left is not None and right is not None:
        cube = [
            0.2 + 0.6 * left[1] / obs.images[0].width,
            -0.3 + 0.6 * left[0] / obs.images[0].height,
            0.6 - 0.6 * right[0] / obs.images[1].height,
        ]

    def enter(stage):
        state["stage"] = stage
        state["since"] = obs.tick
        state["bad"] = 0

    if "stage" not in state:
        enter("above")

    stage = state["stage"]
    target = list(ee)
    grip = 0.0
    if cube is None:
        state["missing"] = state.get("missing", 0) + 1
        if stage in ("close", "lift", "hold"):
            grip = 1.0
        if state["missing"] >= 5:
            enter("recover")
            grip = 0.0
    else:
        state["missing"] = 0
        cx, cy, cz = cube
        horizontal = math.sqrt((cx - ee[0]) ** 2 + (cy - ee[1]) ** 2)

        if stage == "recover":
            target = [ee[0], ee[1], min(0.55, max(0.16, cz + 0.10))]
            if obs.gripper_pos < 0.15 and abs(ee[2] - target[2]) < 0.01:
                enter("above")

        elif stage == "above":
            height = min(0.55, max(0.12, cz + 0.10))
            target = [cx, cy, height]
            if horizontal < 0.008 and abs(ee[2] - height) < 0.008:
                enter("descend")

        elif stage == "descend":
            target = [cx, cy, cz]
            if horizontal > 0.012:
                target[2] = ee[2]
            if horizontal < 0.008 and abs(ee[2] - cz) < 0.008:
                state["anchor"] = list(ee)
                enter("close")

        elif stage == "close":
            target = list(state["anchor"])
            grip = 1.0
            if obs.tick - state["since"] >= 8:
                if (0.35 < obs.gripper_pos < 0.85
                        and horizontal < 0.018
                        and abs(ee[2] - cz) < 0.025):
                    state["offset"] = ee[2] - cz
                    state["anchor"] = list(ee)
                    enter("lift")
                else:
                    enter("recover")
                    grip = 0.0

        elif stage in ("lift", "hold"):
            grip = 1.0
            target = [state["anchor"][0], state["anchor"][1], 0.24]
            attached = (
                horizontal < 0.025
                and abs((ee[2] - cz) - state["offset"]) < 0.035
                and 0.30 < obs.gripper_pos < 0.90
            )
            state["bad"] = 0 if attached else state.get("bad", 0) + 1
            if state["bad"] >= 3:
                enter("recover")
                target = list(ee)
                grip = 0.0
            elif stage == "lift" and abs(ee[2] - 0.24) < 0.006:
                if cz >= 0.15 and attached:
                    enter("hold")
                else:
                    enter("recover")
                    grip = 0.0

    target = [
        max(0.2, min(0.8, target[0])),
        max(-0.4, min(0.4, target[1])),
        max(0.0, min(0.6, target[2])),
    ]
    delta = [target[i] - ee[i] for i in range(3)]
    distance = math.sqrt(sum(d * d for d in delta))
    scale = min(1.0, 0.04 / max(distance, 0.000001))
    return {
        "position": [ee[i] + scale * delta[i] for i in range(3)],
        "quaternion_wxyz": list(obs.ee_quat),
        "gripper": grip,
    }
