def control(obs, state):
    p = obs.ee_pos
    phase = state.get("phase", 0)
    x, y = 0.55, 0.09999999999999998
    g = 0.0
    if phase == 0:
        dest = [x,y,0.10]
        if sum((p[i]-dest[i])**2 for i in range(3)) < 0.000025:
            state["phase"] = 1
    elif phase == 1:
        dest = [x,y,0.02]
        if sum((p[i]-dest[i])**2 for i in range(3)) < 0.000009:
            state["phase"] = 2
            state["close_tick"] = obs.tick
    elif phase == 2:
        dest = [x,y,0.02]
        g = 1.0
        if obs.tick-state["close_tick"] > 15:
            state["phase"] = 3
    else:
        dest = [x,y,0.23]
        g = 1.0
    d = [dest[i]-p[i] for i in range(3)]
    norm = math.sqrt(sum(t*t for t in d))
    scale = min(1.0,0.04/max(norm,0.000001))
    return {"position":[p[i]+scale*d[i] for i in range(3)],"quaternion_wxyz":list(obs.ee_quat),"gripper":g}
