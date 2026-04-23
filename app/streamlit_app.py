import os
import sys
import threading
import queue
import time
import numpy as np
import torch
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import DEVICE, Z_DIM, NUM_CLASSES, CLASS_NAMES, CKPT_DIR
from src.models import Generator, Critic
from src.utils import load_ckpt, latest_ckpt, tensor_grid_to_pil, denorm
from src.train import train as train_fn
from src.evolve import LatentGA
from src.score import score_image, baseline_distribution, preprocess_uploaded

st.set_page_config(page_title="WGAN CIFAR-10", layout="wide")
st.title("Conditional WGAN — CIFAR-10")
st.caption(f"Device: **{DEVICE}**")


@st.cache_resource
def load_models(ckpt_path: str):
    G = Generator().to(DEVICE)
    C = Critic().to(DEVICE)
    load_ckpt(ckpt_path, G, C, map_location=DEVICE)
    G.eval(); C.eval()
    return G, C


def list_checkpoints():
    if not os.path.isdir(CKPT_DIR):
        return []
    return sorted([f for f in os.listdir(CKPT_DIR) if f.endswith(".pt")])


# ------ session state ------
ss = st.session_state
ss.setdefault("train_thread", None)
ss.setdefault("train_q", queue.Queue())
ss.setdefault("train_stop", False)
ss.setdefault("train_logs", [])
ss.setdefault("ga", None)
ss.setdefault("ga_images", None)
ss.setdefault("baseline_cache", {})

tab_train, tab_gen, tab_evolve, tab_score = st.tabs(
    ["Train", "Generate", "Evolve", "Score"]
)

# ============ TRAIN ============
with tab_train:
    st.subheader("Train")
    c1, c2, c3 = st.columns(3)
    mode = c1.radio("Mode", ["gp", "clip"], horizontal=True)
    epochs = c2.slider("Epochs", 1, 100, 30)
    batch = c3.slider("Batch size", 32, 128, 64, step=32)
    resume = st.checkbox("Resume from latest checkpoint (same mode)")

    col_a, col_b = st.columns(2)
    start = col_a.button("Start training", type="primary",
                         disabled=ss.train_thread is not None and ss.train_thread.is_alive())
    stop = col_b.button("Stop",
                        disabled=ss.train_thread is None or not ss.train_thread.is_alive())

    if start:
        ss.train_stop = False
        ss.train_logs = []
        q = ss.train_q

        def cb(step, lc, lg, w, G):
            q.put({"step": step, "loss_c": lc, "loss_g": lg, "w": w})

        def runner():
            try:
                train_fn(mode=mode, epochs=epochs, batch_size=batch,
                         resume=resume, log_callback=cb,
                         stop_flag=lambda: ss.train_stop)
                q.put({"done": True})
            except Exception as e:
                q.put({"error": str(e)})

        t = threading.Thread(target=runner, daemon=True)
        t.start()
        ss.train_thread = t

    if stop:
        ss.train_stop = True

    # drain queue
    drained = 0
    while not ss.train_q.empty() and drained < 500:
        ss.train_logs.append(ss.train_q.get())
        drained += 1

    if ss.train_logs:
        # filter log rows (drop done/error sentinels)
        rows = [r for r in ss.train_logs if "step" in r]
        if rows:
            steps = [r["step"] for r in rows]
            w = [r["w"] for r in rows]
            lc = [r["loss_c"] for r in rows]
            lg = [r["loss_g"] for r in rows]
            st.line_chart({"W-distance estimate": w}, height=200)
            with st.expander("Raw losses"):
                st.line_chart({"loss_c": lc, "loss_g": lg}, height=200)
            st.caption(f"Steps logged: {len(rows)}")

    if ss.train_thread is not None and ss.train_thread.is_alive():
        time.sleep(1.5)
        st.rerun()

# ============ GENERATE ============
with tab_gen:
    st.subheader("Generate samples")
    ckpts = list_checkpoints()
    if not ckpts:
        st.warning("No checkpoints yet — train first.")
    else:
        ckpt = st.selectbox("Checkpoint", ckpts, key="gen_ckpt")
        cls = st.selectbox("Class", CLASS_NAMES, key="gen_cls")
        n = st.slider("How many", 1, 64, 16, key="gen_n")
        seed = st.number_input("Seed (-1 = random)", value=-1, step=1, key="gen_seed")
        if st.button("Generate", key="gen_btn"):
            path = os.path.join(CKPT_DIR, ckpt)
            G, _ = load_models(path)
            if seed >= 0:
                torch.manual_seed(int(seed))
            z = torch.randn(n, Z_DIM, device=DEVICE)
            labels = torch.full((n,), CLASS_NAMES.index(cls),
                                dtype=torch.long, device=DEVICE)
            with torch.no_grad():
                imgs = G(z, labels)
            st.image(tensor_grid_to_pil(imgs, nrow=min(8, n)),
                     caption=f"{cls} × {n}", use_column_width=True)

# ============ EVOLVE ============
with tab_evolve:
    st.subheader("Evolve latents (interactive GA)")
    ckpts = list_checkpoints()
    if not ckpts:
        st.warning("No checkpoints yet — train first.")
    else:
        ckpt = st.selectbox("Checkpoint", ckpts, key="ev_ckpt")
        cls = st.selectbox("Class", CLASS_NAMES, key="ev_cls")
        pop = st.slider("Population", 8, 24, 16, step=4, key="ev_pop")
        cseed, cstep, cinfo = st.columns(3)

        if cseed.button("Seed population", key="ev_seed"):
            G, _ = load_models(os.path.join(CKPT_DIR, ckpt))
            ss.ga = LatentGA(G, class_idx=CLASS_NAMES.index(cls),
                             population=pop)
            ss.ga_images = ss.ga.decode()

        if ss.ga is not None:
            cinfo.metric("Generation", ss.ga.generation)
            imgs = ss.ga_images
            scores = []
            grid_cols = 4
            rows = (imgs.size(0) + grid_cols - 1) // grid_cols
            idx = 0
            for _ in range(rows):
                cols = st.columns(grid_cols)
                for c in cols:
                    if idx >= imgs.size(0):
                        break
                    arr = (denorm(imgs[idx]).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                    c.image(Image.fromarray(arr), width=96)
                    s = c.slider(f"★ {idx}", 1, 5, 3, key=f"ga_{idx}")
                    scores.append(s)
                    idx += 1

            if cstep.button("Next generation", key="ev_next"):
                ss.ga.step(scores)
                ss.ga_images = ss.ga.decode()
                st.rerun()

# ============ SCORE ============
with tab_score:
    st.subheader("Critic as anomaly detector")
    ckpts = list_checkpoints()
    if not ckpts:
        st.warning("No checkpoints yet — train first.")
    else:
        ckpt = st.selectbox("Checkpoint", ckpts, key="sc_ckpt")
        cls = st.selectbox("Class (critic conditions on this)",
                           CLASS_NAMES, key="sc_cls")
        up = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
        if up is not None:
            _, C = load_models(os.path.join(CKPT_DIR, ckpt))
            img = Image.open(up)
            st.image(img, width=160, caption="Input")
            t = preprocess_uploaded(img)
            cid = CLASS_NAMES.index(cls)
            s = score_image(C, t, cid)
            st.metric("Critic score", f"{s:.3f}",
                      help="Higher = more similar to real CIFAR samples of this class")

            key = (ckpt, cid)
            if key not in ss.baseline_cache:
                with st.spinner("Computing baseline distribution..."):
                    ss.baseline_cache[key] = baseline_distribution(
                        C, cid, n=500)
            base = ss.baseline_cache[key]
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.hist(base, bins=40, alpha=0.75, label=f"real {cls}")
            ax.axvline(s, color="red", linewidth=2, label="your image")
            ax.set_xlabel("critic score"); ax.set_ylabel("count"); ax.legend()
            st.pyplot(fig)
            pct = 100.0 * sum(1 for x in base if x < s) / len(base)
            st.caption(f"Your image scores higher than **{pct:.1f}%** of real {cls} samples.")