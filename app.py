import time
import numpy as np
import streamlit as st

st.set_page_config(page_title="Crash Alert Control Room", layout="wide")
LOCATION = (20.2961, 85.8245)   # simulated location, not a real GPS reading
COUNTDOWN = 15


@st.cache_resource
def load():
    m = dict(np.load("fall_model_np.npz"))
    demo = np.load("demo_windows.npz")
    return m, float(m["threshold"]), demo["x"], demo["y"]


def score(m, row):
    # average of all trees in the random forest
    row = row.astype(np.float32)
    total = 0.0
    for i in range(int(m["n_trees"])):
        left, right = m[f"left{i}"], m[f"right{i}"]
        feat, thr = m[f"feat{i}"], m[f"thr{i}"]
        node = 0
        while left[node] != -1:
            node = left[node] if row[feat[node]] <= thr[node] else right[node]
        total += m[f"prob{i}"][node]
    return float(total / int(m["n_trees"]))


def features(x):
    # must match the training script
    mag = np.sqrt((x[:, :, :3] ** 2).sum(axis=2))
    jerk = np.abs(np.diff(mag, axis=1))
    cols = [mag.max(1), mag.min(1), mag.mean(1), mag.std(1), jerk.max(1), jerk.mean(1)]
    for k in range(6):
        cols += [x[:, :, k].mean(1), x[:, :, k].std(1), np.ptp(x[:, :, k], axis=1)]
    return np.column_stack(cols)


def draw(mag, end):
    # simple line graph drawn as SVG, so no chart library is needed
    top = max(float(mag.max()), 0.001)
    points = " ".join(f"{10 + 680 * i / (len(mag) - 1):.1f},{210 - 200 * mag[i] / top:.1f}"
                      for i in range(end))
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="700" height="220" '
            'viewBox="0 0 700 220"><rect width="700" height="220" fill="#111827"/>'
            f'<polyline points="{points}" fill="none" stroke="#38bdf8" stroke-width="2"/></svg>')


model, threshold, X, y = load()
state = st.session_state
state.setdefault("status", "idle")

st.title("Two-wheeler Crash Alert: Control Room")
st.caption("Prototype. Replays recorded simulated-fall data, not real crashes. "
           "No message is sent to anyone.")

i = st.selectbox("Recorded window to replay", range(len(X)),
                 format_func=lambda i: f"Sample {i + 1} (recorded as: "
                 f"{'FALL' if y[i] == 1 else 'not a fall'})")

if st.button("Replay sensor data", type="primary"):
    chart = st.empty()
    mag = np.sqrt((X[i, :, :3] ** 2).sum(axis=1))
    for end in range(16, len(mag) + 1, 16):
        chart.image(draw(mag, end), caption="Acceleration over time (scaled units)")
        time.sleep(0.1)
    state.prob = score(model, features(X[i:i + 1])[0])
    state.sample = i
    if state.prob >= threshold:
        state.status = "countdown"
        state.deadline = time.time() + COUNTDOWN
    else:
        state.status = "normal"


def cancel():
    state.status = "cancelled"


@st.fragment(run_every=1)
def alert_panel():
    if state.status == "idle":
        return
    st.metric(f"Fall score for sample {state.sample + 1}", f"{state.prob:.2f}",
              help=f"An alert starts at {threshold:.2f} or higher")
    if state.status == "normal":
        st.success("Normal. No alert.")
    elif state.status == "cancelled":
        st.info("Rider cancelled. No alert sent.")
    else:
        left = int(np.ceil(state.deadline - time.time()))
        if left > 0:
            st.warning(f"Possible crash. Are you OK? Alert in {left} s")
            st.button("I am OK (cancel)", on_click=cancel)
        else:
            st.error("SIMULATED ALERT: rider may need help. Call 112 if this is real.")
            st.write(f"Location (simulated): {LOCATION[0]}, {LOCATION[1]}")
            st.link_button("Open location in map",
                           f"https://www.openstreetmap.org/?mlat={LOCATION[0]}"
                           f"&mlon={LOCATION[1]}#map=14/{LOCATION[0]}/{LOCATION[1]}")


alert_panel()
