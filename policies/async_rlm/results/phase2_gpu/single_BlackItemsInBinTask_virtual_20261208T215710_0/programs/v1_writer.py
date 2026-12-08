def control(obs, state):
    import_free = math
    p = list(obs.ee_pos)
    q = list(obs.ee_quat)

    def move(target, grip, quat=None):
        d = [target[i] - p[i] for i in range(3)]
        n = math.sqrt(sum(v * v for v in d))
        scale = min(1.0, 0.035 / max(n, 0.000001))
        outq = q
        if quat is not None:
            dot = sum(q[i] * quat[i] for i in range(4))
            tq = [v * (1 if dot >= 0 else -1) for v in quat]
            outq = [0.85 * q[i] + 0.15 * tq[i] for i in range(4)]
            norm = math.sqrt(sum(v * v for v in outq))
            outq = [v / norm for v in outq]
        return {
            "position": [
                max(0.15, min(0.95, p[0] + scale * d[0])),
                max(-0.6, min(0.6, p[1] + scale * d[1])),
                max(0.02, min(0.85, p[2] + scale * d[2]))
            ],
            "quaternion_wxyz": outq,
            "gripper": grip
        }

    def near(t, tolerance=0.012):
        return sum((p[i] - t[i]) ** 2 for i in range(3)) < tolerance ** 2

    def transition(phase):
        state["phase"] = phase
        state["age"] = 0

    def vision():
        frame = obs.images[2]
        w, h, pixels = frame.width, frame.height, frame.pixels
        dark, grey = {}, {}
        for y in range(6, min(h - 4, 105), 3):
            for x in range(6, w - 6, 3):
                k = 3 * (y * w + x)
                r, g, b = pixels[k], pixels[k + 1], pixels[k + 2]
                if max(r, g, b) < 83 and max(r, g, b) - min(r, g, b) < 38:
                    dark[(x, y)] = 1
                if 65 < (r + g + b) / 3 < 174 and abs(r - g) < 15 and abs(g - b) < 17:
                    grey[(x, y)] = 1

        def components(mask, bridge):
            seen, result = {}, []
            for seed in mask:
                if seed in seen:
                    continue
                stack = [seed]
                seen[seed] = 1
                pts = []
                while stack:
                    xy = stack.pop()
                    pts.append(xy)
                    for dx, dy in ((3, 0), (-3, 0), (0, 3), (0, -3),
                                   (3, 3), (-3, 3), (3, -3), (-3, -3)):
                        nxt = (xy[0] + dx * bridge, xy[1] + dy * bridge)
                        if nxt in mask and nxt not in seen:
                            seen[nxt] = 1
                            stack.append(nxt)
                    if bridge == 2:
                        for dx, dy in ((3, 0), (-3, 0), (0, 3), (0, -3)):
                            nxt = (xy[0] + dx, xy[1] + dy)
                            if nxt in mask and nxt not in seen:
                                seen[nxt] = 1
                                stack.append(nxt)
                if len(pts) >= 5:
                    n = len(pts)
                    cx = sum(a[0] for a in pts) / n
                    cy = sum(a[1] for a in pts) / n
                    result.append({
                        "x": cx, "y": cy, "n": n,
                        "box": [min(a[0] for a in pts), min(a[1] for a in pts),
                                max(a[0] for a in pts), max(a[1] for a in pts)],
                        "xx": sum((a[0] - cx) ** 2 for a in pts) / n,
                        "yy": sum((a[1] - cy) ** 2 for a in pts) / n,
                        "xy": sum((a[0] - cx) * (a[1] - cy) for a in pts) / n
                    })
            return result

        greys = components(grey, 1)
        binblob = None
        for c in greys:
            if c["n"] > 45 and (binblob is None or c["n"] > binblob["n"]):
                binblob = c
        objects = []
        for c in components(dark, 2):
            if c["n"] < 7 or c["n"] > 450:
                continue
            if c["y"] > 94 or c["x"] < 12 or c["x"] > w - 12:
                continue
            if binblob:
                bb = binblob["box"]
                if bb[0] - 6 <= c["x"] <= bb[2] + 6 and bb[1] - 6 <= c["y"] <= bb[3] + 6:
                    continue
            objects.append(c)
        return objects, binblob

    def track(objects, previous):
        best, score = None, 1000000
        for c in objects:
            s = (c["x"] - previous[0]) ** 2 + (c["y"] - previous[1]) ** 2
            if s < score:
                best, score = c, s
        return best if score < 3600 else None

    def displacement(u, v):
        j = state["jac"]
        det = j[0] * j[3] - j[1] * j[2]
        if abs(det) < 100:
            return [0, 0]
        return [(j[3] * u - j[1] * v) / det,
                (-j[2] * u + j[0] * v) / det]

    if not state:
        state.update({
            "phase": "home", "age": 0,
            "home": [p[0], p[1], max(0.46, p[2])],
            "original_q": q, "work_q": q,
            "count": 0, "scan": 0, "failed": [],
            "bin": None, "jac": [-400, 0, 0, 400]
        })

    state["age"] += 1
    age, phase = state["age"], state["phase"]
    grip = 0
    target = list(p)
    workq = state["work_q"]

    if phase == "home":
        target = list(state["home"])
        state["work_q"] = state["original_q"]
        workq = state["work_q"]
        if near(target) and age > 14:
            transition("find")

    elif phase == "find":
        objects, binblob = vision()
        chosen, best = None, -1000000
        for c in objects:
            score = c["n"] - 0.15 * abs(c["x"] - 112)
            for f in state["failed"]:
                if (c["x"] - f[0]) ** 2 + (c["y"] - f[1]) ** 2 < 225:
                    score -= 500
            if score > best:
                best, chosen = score, c
        if chosen is not None and best > -200:
            state["tracking"] = [chosen["x"], chosen["y"]]
            state["first_pixel"] = list(state["tracking"])
            state["cal_origin"] = list(p)
            state["cal_pixel"] = list(state["tracking"])
            state["bin_pixel"] = [binblob["x"], binblob["y"]] if binblob else None
            state["cal_target"] = [p[0] + 0.028, p[1], p[2]]
            state["rotated"] = False
            transition("cal_x")
        else:
            state["scan"] += 1
            offsets = [[0.08, 0], [0, 0.10], [0, -0.10], [0.15, 0], [-0.04, 0]]
            off = offsets[(state["scan"] - 1) % len(offsets)]
            state["home"][0] = max(0.22, min(0.68, 0.3597 + off[0]))
            state["home"][1] = off[1]
            if state["scan"] % 5 == 0:
                state["failed"] = []
            transition("home")

    elif phase in ("cal_x", "cal_y"):
        target = state["cal_target"]
        if near(target, 0.006) and age > 9:
            objects, unused = vision()
            c = track(objects, state["tracking"])
            if c is None:
                transition("home")
            else:
                uv = [c["x"], c["y"]]
                state["tracking"] = uv
                origin = state["cal_origin"]
                if phase == "cal_x":
                    dx = p[0] - origin[0]
                    state["jx"] = [(uv[i] - state["cal_pixel"][i]) / max(0.012, dx) for i in range(2)]
                    state["cal_x_pixel"] = uv
                    state["cal_x_pos"] = list(p)
                    state["cal_target"] = [p[0], p[1] + 0.028, p[2]]
                    transition("cal_y")
                else:
                    dy = p[1] - state["cal_x_pos"][1]
                    jy = [(uv[i] - state["cal_x_pixel"][i]) / max(0.012, dy) for i in range(2)]
                    jx = state["jx"]
                    state["jac"] = [jx[0], jy[0], jx[1], jy[1]]
                    det = jx[0] * jy[1] - jy[0] * jx[1]
                    if abs(det) < 500:
                        transition("home")
                    else:
                        if state["bin"] is None and state["bin_pixel"] is not None:
                            bp = state["bin_pixel"]
                            d = displacement(112 - bp[0], 88 - bp[1])
                            state["bin"] = [
                                max(0.20, min(0.85, origin[0] + d[0])),
                                max(-0.48, min(0.48, origin[1] + d[1])),
                                0.40
                            ]
                        state["servo_z"] = p[2]
                        state["lost"] = 0
                        transition("servo")

    elif phase == "servo":
        objects, unused = vision()
        c = track(objects, state["tracking"])
        if c is not None:
            state["tracking"] = [c["x"], c["y"]]
            state["lost"] = 0
            ex, ey = 112 - c["x"], 88 - c["y"]
            d = displacement(ex, ey)
            scale = max(0.20, (p[2] - 0.10) / max(0.20, state["cal_origin"][2] - 0.10))
            dx = max(-0.018, min(0.018, d[0] * scale * 0.55))
            dy = max(-0.018, min(0.018, d[1] * scale * 0.55))
            if ex * ex + ey * ey < 110 or age > 65:
                state["servo_z"] = max(0.185, state["servo_z"] - 0.006)
            target = [p[0] + dx, p[1] + dy, state["servo_z"]]
            state["last_xy"] = [target[0], target[1]]
        else:
            state["lost"] += 1
            xy = state.get("last_xy", p)
            target = [xy[0], xy[1], max(0.185, p[2] - 0.005)]
        if p[2] < 0.198 or age > 125 or (state["lost"] > 12 and p[2] < 0.29):
            state["pick"] = [target[0], target[1], 0.175]
            transition("down")

    elif phase == "down":
        target = state["pick"]
        if near(target, 0.009) or age > 24:
            transition("close")

    elif phase == "close":
        target = state["pick"]
        grip = 1
        if age >= 16:
            transition("lift")

    elif phase == "lift":
        target = [state["pick"][0], state["pick"][1], 0.48]
        grip = 1
        if near(target) or age > 40:
            if state["bin"] is None:
                state["bin"] = [0.52, 0.16, 0.40]
            transition("carry")

    elif phase == "carry":
        target = list(state["bin"])
        target[2] = 0.48
        grip = 1
        if near(target) and age > 12:
            transition("release_height")

    elif phase == "release_height":
        target = list(state["bin"])
        target[2] = 0.34
        grip = 1
        if near(target) or age > 25:
            transition("release")

    elif phase == "release":
        target = list(state["bin"])
        target[2] = 0.34
        if age > 15:
            state["count"] += 1
            state["failed"].append(state["first_pixel"])
            if len(state["failed"]) > 5:
                state["failed"] = state["failed"][-5:]
            transition("retreat")

    elif phase == "retreat":
        target = [p[0], p[1], 0.49]
        if p[2] > 0.475:
            transition("home")

    return move(target, grip, workq)
