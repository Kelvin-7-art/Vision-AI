"""VisionAI Streamlit entry point. Session history contains only scalar metadata."""

import json
import os
import threading
from collections import Counter
from time import perf_counter
import pandas as pd
import plotly.express as px
import streamlit as st
from vision.core import (
    MODULES,
    OBJECT,
    INDUSTRY,
    FARM,
    FACE,
    POSE,
    MRI,
    OPTIONS,
    NOTES,
    DEMO,
    AE,
    ROOT,
    MODELS,
    decode,
    png,
    record,
)
from vision.models import load
from vision.reports import exports
from vision.evaluate import evaluate

st.set_page_config(
    page_title="VisionAI · Vision workspace", page_icon="◈", layout="wide"
)
DESCRIPTIONS = [
    "Locate and count objects across images and video.",
    "Inspect surfaces and localize anomalies.",
    "Classify leaf disease and map weeds or lesions.",
    "Estimate expressions in visible faces.",
    "Map body landmarks and inspect torso orientation.",
    "Overlay a validated segmentation mask on an MRI slice.",
]
st.session_state.setdefault("history", [])
st.session_state.setdefault("limit", 150)
PAGES = ["Dashboard", *MODULES, "Model performance", "Settings", "About the project"]


@st.cache_resource(show_spinner=False, max_entries=2)
def cached(module, model, revision):
    return load(module, model), threading.Lock()


def runner(module, model, tracking=False):
    if tracking:
        net = load(module, model, True)
        st.session_state.setdefault("loaded_models", set()).add(model)
        return net
    revision = tuple(
        sorted((p.name, p.stat().st_mtime_ns) for p in MODELS.glob("*") if p.is_file())
    )
    net, lock = cached(module, model, revision)
    st.session_state.setdefault("loaded_models", set()).add(model)

    def predict(im, threshold):
        with lock:
            return net(im, threshold)

    return predict


def navigate(page):
    st.session_state.page = page


def remember(event):
    summary = event["summary"]
    st.session_state.history.append(
        dict(
            utc=event["utc"],
            module=event["module"],
            model=event["model"],
            kind=event["kind"],
            frames=event["frames"],
            seconds=event["processing_seconds"],
            objects=len(event["predictions"]) if event["module"] == OBJECT else 0,
            defects=len(event["predictions"]) if event["module"] == INDUSTRY else 0,
            health=summary.get("health"),
            labels=(
                dict(Counter(r["label"] for r in event["predictions"]))
                if event["module"] == FARM
                else {}
            ),
            area=summary.get("affected_leaf_area_percent"),
        )
    )


def dashboard():
    st.title("Vision workspace")
    st.write(
        "Welcome to VisionAI. Choose a module to analyse an image, video or camera feed."
    )
    hist = st.session_state.history
    sec = sum(r["seconds"] for r in hist)
    frames = sum(r["frames"] for r in hist)
    cols = st.columns(5)
    for col, label, value in zip(
        cols,
        [
            "Images analysed",
            "Object observations",
            "Defect detections",
            "Crop images",
            "Mean inference",
        ],
        [
            sum(r["kind"] == "image" for r in hist),
            sum(r["objects"] for r in hist),
            sum(r["defects"] for r in hist),
            sum(r["module"] == FARM for r in hist),
            f"{1000*sec/frames:.0f} ms" if frames else "—",
        ],
    ):
        col.metric(label, value)
    for start in (0, 3):
        for i, col in enumerate(st.columns(3), start):
            with col.container(border=True):
                st.subheader(MODULES[i])
                st.write(DESCRIPTIONS[i])
                st.button(
                    "Open module", key=f"go{i}", on_click=navigate, args=(MODULES[i],)
                )
    st.subheader("Recent activity")
    if hist:
        df = pd.DataFrame(hist)
        st.dataframe(
            df[["utc", "module", "model", "frames", "seconds"]].tail(12).iloc[::-1],
            hide_index=True,
        )
        plot_latency(df)
    else:
        st.info("Your first completed analysis will appear here.")


def plot_latency(df):
    grouped = df.groupby("model", as_index=False)[["seconds", "frames"]].sum()
    grouped["ms per frame"] = 1000 * grouped.seconds / grouped.frames
    grouped["FPS"] = grouped.frames / grouped.seconds.clip(lower=1e-9)
    st.plotly_chart(
        px.bar(
            grouped,
            x="model",
            y="ms per frame",
            hover_data=["FPS"],
            title="Measured inference time",
        ),
        width="stretch",
    )


def results(bundle):
    event, original, out, video = bundle
    a, b = st.columns(2)
    a.image(
        original, caption="Input · first frame" if video else "Input", width="stretch"
    )
    b.image(
        out.image,
        caption="Model output · first frame" if video else "Processed output",
        width="stretch",
    )
    if out.mask is not None:
        st.image(out.mask, caption="Binary mask", width=280)
    st.caption(
        f"{event['frames']} frame(s) · {event['processing_seconds']:.3f} s inference · {event['frames_per_second']:.2f} FPS"
    )
    st.json(out.summary, expanded=True)
    if out.rows:
        frame = pd.DataFrame(out.rows)
        st.dataframe(frame.head(1000), hide_index=True)
        if "label" in frame and event["module"] != POSE:
            counts = (
                frame.label.value_counts()
                .rename_axis("class")
                .reset_index(name="observations")
            )
            st.plotly_chart(
                px.bar(counts, x="class", y="observations"), width="stretch"
            )
        if "confidence" in frame:
            st.plotly_chart(
                px.histogram(
                    frame,
                    x="confidence",
                    range_x=(0, 1),
                    title="Confidence distribution",
                ),
                width="stretch",
            )
    st.download_button(
        "Download annotation", png(out.image), "annotation.png", "image/png"
    )
    if video:
        st.download_button(
            "Download processed clip", video, "processed.mp4", "video/mp4"
        )
    if out.mask is not None:
        st.download_button("Download mask", png(out.mask), "mask.png", "image/png")
    files = exports(event, out.image)
    for col, (ext, data) in zip(st.columns(3), files.items()):
        col.download_button(
            f"{ext.upper()} report", data, f"{event['analysis_id']}.{ext}"
        )


def live(module, model, threshold):
    import av
    from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

    infer = runner(module, model)

    class Processor(VideoProcessorBase):
        def __init__(self):
            self.lock = threading.Lock()
            self.latest = None
            self.error = None

        def recv(self, frame):
            im = frame.to_image().convert("RGB")
            try:
                start = perf_counter()
                out = infer(im, threshold)
                with self.lock:
                    self.latest = (im, out, perf_counter() - start)
                    self.error = None
                return av.VideoFrame.from_image(out.image)
            except Exception as exc:
                with self.lock:
                    self.error = str(exc)
                return frame

    st.caption(
        "Allow camera access. A saved frame contributes one observation to this session."
    )
    ctx = webrtc_streamer(
        key=f"live-{module}-{model}-{threshold}",
        video_processor_factory=Processor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
        rtc_configuration={
            "iceServers": json.loads(os.getenv("VISIONAI_ICE_SERVERS", "[]"))
        },
    )
    if st.button("Analyse latest camera frame"):
        if ctx.video_processor:
            with ctx.video_processor.lock:
                sample = ctx.video_processor.latest
                err = ctx.video_processor.error
            if err:
                raise RuntimeError(err)
            if sample:
                im, out, sec = sample
                out.summary["confidence_threshold"] = threshold
                event = record(module, model, "camera", out, sec)
                remember(event)
                st.session_state.result = (event, im, out, None)
                return
        st.info("Start the camera and wait for a processed frame.")


def workspace(module):
    st.title(module)
    st.write(DESCRIPTIONS[MODULES.index(module)])
    st.caption(NOTES[module])
    model = st.selectbox("Model", OPTIONS[module], key="model-" + module)
    if model == DEMO:
        st.info(
            "Demo · local contrast highlights edges and texture. Severity bands are illustrative."
        )
    if module == MRI:
        st.warning(
            "Use de-identified 8-bit research slices matching the validation record."
        )
        card = MODELS / "mri-validation.json"
        if card.exists():
            st.code(card.read_text())
    local = {
        "defects.pt": "defects.pt",
        "weeds.pt": "weeds.pt",
        "leaf-seg.pt": "leaf-seg.pt",
        AE: "surface-ae.pt",
        OPTIONS[MRI][0]: "mri-unet.onnx",
    }.get(model)
    missing = [
        name for name in ([local] if local else []) if not (MODELS / name).is_file()
    ]
    if module == MRI and not (MODELS / "mri-validation.json").is_file():
        missing.append("mri-validation.json")
    with st.expander("Model details"):
        st.write(DESCRIPTIONS[MODULES.index(module)])
        st.text(model)
        if missing:
            st.caption("Status · weights required")
        elif model in st.session_state.get("loaded_models", set()):
            st.caption("Status · loaded successfully in this session")
        else:
            st.caption("Status · loads when analysis starts")
        details = {
            DEMO: "Gaussian residuals · surface contrast",
            AE: "Convolutional autoencoder · reconstruction residuals",
            OPTIONS[FARM][0]: "MobileNetV2 · PlantVillage crop/disease classes",
            OPTIONS[FACE][
                0
            ]: "Vision Transformer · anger, disgust, fear, happiness, sadness, surprise and neutral",
            OPTIONS[POSE][0]: "MediaPipe Pose · 33 body landmarks",
            OPTIONS[MRI][0]: "2D U-Net · background and foreground",
            "weeds.pt": "YOLO detector · checkpoint-specific weed classes",
            "defects.pt": "YOLO detector · checkpoint-specific defect classes",
            "leaf-seg.pt": "YOLO segmentation · whole leaf and lesion",
        }
        st.caption(details.get(model, f"{model} · COCO object classes"))
    modality_ok = True
    if module == MRI and not missing:
        modality_ok = st.checkbox(
            "I verified this slice matches the documented modality, population and 8-bit preprocessing."
        )
    if missing:
        st.info(
            "Model setup required. Supply "
            + ", ".join("models/" + s for s in missing)
            + ". See README for the model contract."
        )
    threshold = (
        st.slider(
            (
                "Residual threshold"
                if model in (DEMO, AE)
                else "Minimum confidence / visibility"
            ),
            0.01,
            0.99,
            0.12 if model in (DEMO, AE) else 0.4,
        )
        if module != MRI
        else 0
    )
    modes = ["Image"]
    if module in (OBJECT, POSE):
        modes += ["Video", "Live camera"]
    if module != MRI:
        modes += ["Camera snapshot"]
    if model == DEMO:
        modes += ["Example surface"]
    mode = st.radio("Input source", modes, horizontal=True)
    if mode == "Live camera":
        live(module, model, threshold)
    else:
        media = None
        if mode == "Camera snapshot":
            media = st.camera_input("Capture a frame", key=module + "snapshot")
        elif mode != "Example surface":
            media = st.file_uploader(
                "Choose a file",
                type=(
                    ["mp4", "avi"]
                    if mode == "Video"
                    else ["jpg", "jpeg", "webp", "png"]
                ),
                key=f"{module}{mode}",
            )
        track = (
            mode == "Video"
            and module == OBJECT
            and model.endswith(".pt")
            and st.checkbox("Track objects across this clip")
        )
        ready = media is not None or mode == "Example surface"
        if st.button(
            "Run analysis",
            type="primary",
            disabled=not ready or bool(missing) or not modality_ok,
        ):
            st.session_state.pop("result", None)
            with st.spinner("Loading model and processing input…"):
                infer = runner(module, model, track)
                filename = media.name if media is not None else "sample-surface.png"
                data = (
                    media.getvalue()
                    if media is not None
                    else (ROOT / "examples" / filename).read_bytes()
                )
                video = None
                frames = 1
                if mode == "Video":
                    from vision.video import process

                    bar = st.progress(0)
                    limit = st.session_state.limit
                    im, out, sec, frames, video = process(
                        data,
                        infer,
                        threshold,
                        limit,
                        lambda n: bar.progress(n / limit, text=f"Frame {n}"),
                    )
                    bar.empty()
                else:
                    im = decode(data, require_grayscale=module == MRI)
                    start = perf_counter()
                    out = infer(im, threshold)
                    sec = perf_counter() - start
                if module != MRI:
                    out.summary[
                        (
                            "residual_threshold"
                            if model in (AE, DEMO)
                            else "confidence_threshold"
                        )
                    ] = threshold
                event = record(
                    module,
                    model,
                    filename,
                    out,
                    sec,
                    frames,
                    "video" if video else "image",
                )
                remember(event)
                st.session_state.result = (event, im, out, video)
    bundle = st.session_state.get("result")
    if bundle and bundle[0]["module"] == module and bundle[0]["model"] == model:
        st.subheader("Latest completed analysis")
        st.caption(bundle[0]["filename"])
        results(bundle)
    if module == FARM:
        crops = [r for r in st.session_state.history if r["module"] == FARM]
        if crops:
            cols = st.columns(4)
            for col, label, n in zip(
                cols,
                ["Images", "Healthy", "Suspected disease", "Weeds"],
                [
                    len(crops),
                    sum(r["health"] == "healthy" for r in crops),
                    sum(r["health"] == "suspected disease" for r in crops),
                    sum(
                        sum(r["labels"].values())
                        for r in crops
                        if r["model"] == "weeds.pt"
                    ),
                ],
            ):
                col.metric(label, n)
            areas = [r["area"] for r in crops if r["area"] is not None]
            if areas:
                st.metric("Mean affected leaf area", f"{sum(areas)/len(areas):.1f}%")
            counts = Counter()
            for row in crops:
                if row["health"]:
                    counts.update(row["labels"])
            if counts:
                st.bar_chart(pd.Series(dict(counts), name="Images"))


def performance():
    st.title("Model performance")
    hist = st.session_state.history
    if hist:
        plot_latency(pd.DataFrame(hist))
    st.subheader("Held-out evaluation")
    mode = st.selectbox(
        "Evaluation task", ["Classification", "Binary segmentation", "Object detection"]
    )
    if mode == "Object detection":
        st.write(
            "Upload a YOLO validation results.csv to inspect measured mAP across epochs."
        )
        data = st.file_uploader("Validation results", type=["csv"])
        if data:
            df = pd.read_csv(data)
            df.columns = df.columns.str.strip()
            cols = [s for s in df if s in ("metrics/mAP50(B)", "metrics/mAP50-95(B)")]
            if not cols:
                raise ValueError("Missing YOLO box mAP columns.")
            st.line_chart(df.set_index("epoch")[cols])
    else:
        data = st.file_uploader("CSV with truth and prediction columns", type=["csv"])
        if data:
            metrics, matrix = evaluate(pd.read_csv(data), mode == "Binary segmentation")
            st.dataframe(pd.Series(metrics, name="Value"))
            st.plotly_chart(
                px.imshow(
                    matrix,
                    text_auto=True,
                    labels={"x": "Predicted", "y": "True"},
                    title="Confusion matrix",
                )
            )
    if not data:
        st.caption("Upload held-out results to calculate task-specific metrics.")


with st.sidebar:
    st.title("◈ VisionAI")
    page = st.radio("Workspace", PAGES, key="page")
if st.session_state.get("previous") != page:
    st.session_state.pop("result", None)
st.session_state.previous = page
try:
    if page == "Dashboard":
        dashboard()
    elif page == "Model performance":
        performance()
    elif page == "Settings":
        st.title("Workspace settings")
        st.session_state.limit = st.number_input(
            "Maximum frames per uploaded clip",
            1,
            1200,
            value=st.session_state.limit,
            key="frame_limit_input",
        )
        if st.button("Clear session analysis history"):
            st.session_state.history = []
            st.session_state.pop("result", None)
            st.success("History cleared.")
    elif page == "About the project":
        st.title("About VisionAI")
        st.write(
            "A Python research workspace for computer vision inference, evaluation and reporting."
        )
        st.write(
            "Models execute on the Streamlit host. Inputs stay in memory except temporary files for uploaded clips. Run locally for private camera or medical data."
        )
        st.dataframe(
            [{"Module": m, "Models": " · ".join(OPTIONS[m])} for m in MODULES],
            hide_index=True,
        )
    else:
        workspace(page)
except MemoryError:
    st.error("Insufficient memory. Use a smaller input or lighter model.")
except Exception as exc:
    st.error(f"Analysis unavailable: {exc}")
    st.caption(
        "Check the input format, dependencies, available memory and model setup in README."
    )
