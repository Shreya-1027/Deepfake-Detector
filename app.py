"""Streamlit interface for DeepGuard image, video, audio, and voice analysis."""

import hashlib
import io
from datetime import datetime

import streamlit as st

st.set_page_config(page_title="DeepGuard AI | Image Verification", page_icon="🛡️", layout="wide", initial_sidebar_state="collapsed")


def clamp_percent(value: float) -> float:
    return max(0.0, min(100.0, float(value)))


def reset_analysis_for_new_file(file_id: str) -> None:
    """Prevent a prior image's result appearing beside a new preview."""
    if st.session_state.get("file_id") != file_id:
        st.session_state.file_id = file_id
        st.session_state.pop("result", None)
        st.session_state.pop("analysed_file_id", None)


st.markdown("""
<style>
.stApp { background: radial-gradient(circle at 80% -10%, #193d70 0, #091526 38%, #050a12 100%); color: #eef5ff; }
.block-container { max-width: 1180px; padding-top: 2.25rem; padding-bottom: 3rem; }
.hero { text-align: center; padding: 1.5rem 0 1.75rem; }
.eyebrow { color: #69d8ff; font-size: .78rem; font-weight: 750; letter-spacing: .16em; text-transform: uppercase; }
.hero h1 { margin: .45rem 0; color: #f4f8ff; font-size: clamp(2.4rem, 6vw, 4.35rem); letter-spacing: -.055em; line-height: 1; }
.hero h1 span { color: #38c8ef; }.hero p { color: #a8bbd2; font-size: 1.08rem; margin: 0 auto; max-width: 650px; }
.panel { background: rgba(10, 24, 43, .84); border: 1px solid rgba(110, 159, 210, .22); border-radius: 18px; padding: 1.35rem; }
.result-card { border-radius: 20px; padding: 1.8rem; text-align: center; border: 1px solid rgba(126, 170, 214, .24); background: rgba(10, 24, 43, .92); }
.result-card.fake { box-shadow: inset 0 3px 0 #ff6079; }.result-card.real { box-shadow: inset 0 3px 0 #42dca0; }
.result-label { font-weight: 800; font-size: 1.18rem; letter-spacing: .05em; }.fake .result-label { color: #ff7f92; }.real .result-label { color: #5ae5ad; }
.score { color: #f4f8ff; font-size: 3.35rem; font-weight: 800; line-height: 1.12; margin: .5rem 0; }.muted,.file-meta { color: #91a8c1; font-size: .88rem; }
.file-meta { margin-top: .6rem; }[data-testid="stFileUploader"] { background: rgba(10, 24, 43, .72); border: 1px dashed rgba(110, 159, 210, .42); border-radius: 16px; padding: .7rem; }
.stButton > button { min-height: 48px; border-radius: 10px; font-weight: 700; }@media (max-width: 700px) { .block-container { padding-top: 1rem; }.score { font-size: 2.7rem; } }
</style>""", unsafe_allow_html=True)

st.markdown("""<section class="hero"><div class="eyebrow">Synthetic media screening</div><h1>Deep<span>Guard</span> AI</h1><p>Analyze images, videos, audio, and voice recordings for patterns associated with manipulated media.</p></section>""", unsafe_allow_html=True)

try:
    from detector import detect_audio, detect_image, detect_video
except Exception as error:
    st.error("The detector could not be initialized.")
    st.info("Check `HF_TOKEN`, `HF_IMAGE_MODEL`, and your installed dependencies before trying again.")
    with st.expander("Technical details"):
        st.code(str(error))
    st.stop()

def show_error(error: Exception) -> None:
    error_text = str(error)
    if "403" in error_text or "Forbidden" in error_text:
        st.error("Hugging Face rejected the request. Check the token's Inference Providers permission.")
    else:
        st.error("Analysis failed.")
    with st.expander("Technical details"):
        st.code(error_text)


def save_voice_recording() -> None:
    recording = st.session_state.get("voice_recording")
    if recording is not None:
        recording_bytes = recording.getvalue()
        if recording_bytes:
            st.session_state.saved_voice_bytes = recording_bytes
            st.session_state.saved_voice_name = getattr(recording, "name", "voice_recording.wav")


def show_result(result: dict) -> None:
    prediction = str(result.get("prediction", "")).upper()
    fake_probability = clamp_percent(result.get("fake_probability", 0))
    real_probability = clamp_percent(result.get("real_probability", 0))
    confidence = clamp_percent(result.get("confidence", max(fake_probability, real_probability)))
    is_fake = prediction in {"DEEPFAKE", "FAKE", "AI", "AI_GENERATED", "MANIPULATED", "SYNTHETIC"}
    label, icon, card_class = ("LIKELY MANIPULATED", "!", "fake") if is_fake else ("LIKELY AUTHENTIC", "+", "real")
    st.divider()
    st.subheader(f"{str(result.get('media_type', 'media')).title()} detection result")
    result_col, detail_col = st.columns([1, 1.25], gap="large")
    with result_col:
        st.markdown(f'<div class="result-card {card_class}"><div class="result-label">{icon} {label}</div><div class="score">{confidence:.1f}%</div><div class="muted">MODEL CONFIDENCE</div></div>', unsafe_allow_html=True)
        if result.get("frames_analyzed"):
            st.caption(f"{result['frames_analyzed']} video frames analyzed")
    with detail_col:
        st.metric("Manipulation probability", f"{fake_probability:.1f}%")
        st.progress(fake_probability / 100, text="Deepfake / synthetic indicators")
        st.metric("Authenticity probability", f"{real_probability:.1f}%")
        st.progress(real_probability / 100, text="Authentic-image indicators")
    (st.warning if is_fake else st.success)("Patterns are more consistent with manipulated or AI-generated media." if is_fake else "Patterns are more consistent with an authentic recording.")
    st.caption(f"Analysis completed {datetime.now().strftime('%d %b %Y, %H:%M')}. Scores are probabilistic, not proof.")
    if result.get("frame_results"):
        with st.expander("Frame results"):
            st.dataframe(result["frame_results"], use_container_width=True, hide_index=True)
    if result.get("model_results"):
        with st.expander("Model breakdown"):
            for model_name, model_result in result["model_results"].items():
                st.write(model_name)
                st.caption(
                    f"Manipulated: {model_result['fake_probability']:.1f}% · "
                    f"Authentic: {model_result['real_probability']:.1f}%"
                )
    if result.get("raw_results"):
        with st.expander("View raw model response"):
            st.json(result["raw_results"])


def run_analysis(uploaded_file, detector, media_type: str) -> None:
    media_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
    if not media_bytes:
        media_bytes = None
    file_id = f"{media_type}:{hashlib.sha256(media_bytes).hexdigest()}" if media_bytes else None
    if file_id:
        reset_analysis_for_new_file(file_id)
        if media_type == "image":
            st.image(media_bytes, width="stretch")
        elif media_type == "video":
            st.video(media_bytes)
        else:
            st.audio(media_bytes)
        st.caption(f"{uploaded_file.name} · {uploaded_file.size / (1024 * 1024):.2f} MB")
    else:
        st.info("Choose a file or recording above. The analysis button will become active when media is ready.")

    if st.button(
        f"Analyze {media_type}",
        type="primary",
        width="stretch",
        key=f"analyze_{media_type}",
    ):
        if media_bytes is None:
            st.warning("No media was received. Upload a file first, then click Analyze again.")
            return
        with st.spinner(f"Analyzing {media_type} with DeepGuard AI..."):
            try:
                result = detector(media_bytes, uploaded_file.name) if media_type != "image" else detector(media_bytes)
                st.session_state.result = result
                st.session_state.analysed_file_id = file_id
            except Exception as error:
                show_error(error)
    if file_id and st.session_state.get("analysed_file_id") == file_id and "result" in st.session_state:
        show_result(st.session_state.result)


image_tab, video_tab, audio_tab, voice_tab = st.tabs(["Image", "Video", "Audio", "Voice / STT"])
with image_tab:
    run_analysis(st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"], key="image_upload"), detect_image, "image")
with video_tab:
    run_analysis(st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv", "webm"], key="video_upload"), detect_video, "video")
with audio_tab:
    run_analysis(st.file_uploader("Upload audio", type=["wav", "mp3", "m4a", "ogg", "flac"], key="audio_upload"), detect_audio, "audio")
with voice_tab:
    st.write("Upload a human voice recording or use the microphone. Voice detection uses the audio model; transcription is optional.")
    voice_upload = st.file_uploader("Upload a voice recording (recommended fallback)", type=["wav", "mp3", "m4a", "ogg", "flac"], key="voice_upload")
    st.caption("If recording shows an error, allow microphone access for this browser page or upload a WAV/MP3 file instead.")
    voice_input = st.audio_input(
        "Record voice",
        sample_rate=16000,
        key="voice_recording",
        on_change=save_voice_recording,
    ) if hasattr(st, "audio_input") else None
    if voice_input is not None and voice_input.getvalue():
        save_voice_recording()

    voice_file = voice_upload
    if voice_file is None and st.session_state.get("saved_voice_bytes"):
        voice_file = io.BytesIO(st.session_state.saved_voice_bytes)
        voice_file.name = st.session_state.get("saved_voice_name", "voice_recording.wav")
        voice_file.size = len(st.session_state.saved_voice_bytes)
    if voice_file is not None and voice_file.getvalue():
        st.success(f"Voice file received: {voice_file.name}")
    run_analysis(voice_file, detect_audio, "voice")
    if voice_file is not None:
        if st.button("Transcribe voice", key="transcribe_voice"):
            try:
                import speech_recognition as sr
                recognizer = sr.Recognizer()
                with sr.AudioFile(io.BytesIO(voice_file.getvalue())) as source:
                    transcript = recognizer.record(source)
                st.session_state.voice_transcript = recognizer.recognize_google(transcript)
            except Exception as error:
                st.warning(f"Transcription unavailable: {error}")
        if st.session_state.get("voice_transcript"):
            st.text_area("Transcript", st.session_state.voice_transcript, height=120)

st.markdown("<p class='muted' style='text-align:center; margin-top:3rem;'>🛡️ DeepGuard AI · Deepfake detection demo powered by Hugging Face</p>", unsafe_allow_html=True)
