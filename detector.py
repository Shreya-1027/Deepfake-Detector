"""
DeepGuard AI - Image / Video / Audio Deepfake Detector

This module:
1. Loads Hugging Face credentials from .env
2. Validates and normalizes uploaded images
3. Sends images to a Hugging Face image-classification model (hosted Inference API)
4. Runs video detection by sampling frames and reusing the image model
5. Runs audio detection LOCALLY via transformers (see note below)
6. Converts model labels/scores into:
       - prediction
       - fake_probability
       - real_probability
       - confidence
7. Returns a result that can be consumed directly by app.py

NOTE ON AUDIO:
Most Hugging Face "deepfake audio" classification models (including the
default HF_AUDIO_MODEL below) are NOT deployed on any HF Inference Provider,
so calling them through the hosted Inference API (client.audio_classification)
fails with a "model not deployed" error regardless of which model you pick.
To work around this, detect_audio() loads the model weights once with
transformers and runs inference locally instead of calling the hosted API.
This requires the extra dependencies: torch, transformers, librosa.
"""

import io
import os
import tempfile
from pathlib import Path
from typing import Any

import cv2
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from PIL import Image


# ================================================================
# ENVIRONMENT CONFIGURATION
# ================================================================

# Load .env from the project directory.
load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
HF_IMAGE_MODEL = os.getenv("HF_IMAGE_MODEL")
HF_AI_IMAGE_MODEL = os.getenv("HF_AI_IMAGE_MODEL", "Organika/sdxl-detector")
HF_AUDIO_MODEL = os.getenv("HF_AUDIO_MODEL")
VIDEO_FRAME_SAMPLES = max(1, int(os.getenv("VIDEO_FRAME_SAMPLES", "12")))
AI_IMAGE_MODEL_WEIGHT = min(1.0, max(0.0, float(os.getenv("AI_IMAGE_MODEL_WEIGHT", "0.65"))))

# Validate token
if not HF_TOKEN:
    raise RuntimeError(
        "HF_TOKEN is missing.\n\n"
        "Create a .env file in your project root and add:\n"
        "HF_TOKEN=hf_your_token_here"
    )

# Validate model
if not HF_IMAGE_MODEL:
    raise RuntimeError(
        "HF_IMAGE_MODEL is missing.\n\n"
        "Add the model ID to your .env file, for example:\n"
        "HF_IMAGE_MODEL=prithivMLmods/Deepfake-Detect-Siglip2"
    )


# ================================================================
# HUGGING FACE CLIENT (used for IMAGE / VIDEO-FRAME detection only)
# ================================================================

# IMPORTANT:
# huggingface_hub's InferenceClient only auto-detects a Content-Type
# header for inputs that are a file path, a URL, a file-like object
# with a `.name` attribute, or a PIL.Image. When you pass raw `bytes`
# (which is what we do below, since prepare_image() re-encodes every
# upload to JPEG bytes), the library leaves Content-Type unset
# entirely. HF's inference router then rejects the request with:
#   "No content type provided and no default one configured."
# Setting the header explicitly here fixes it, and it's safe globally
# since this client is only ever used to send JPEG image bytes.
try:
    client = InferenceClient(
        provider="hf-inference",
        api_key=HF_TOKEN,
        timeout=120,
        headers={"Content-Type": "image/jpeg"},
    )

except Exception as exc:
    raise RuntimeError(
        f"Could not initialize Hugging Face client: {exc}"
    ) from exc


# ================================================================
# LABEL MAPPING
# ================================================================

"""
Different image/audio-classification models use different labels.

We normalize common labels into two buckets:

    fake
    real
"""

LABEL_TO_BUCKET = {
    # ------------------------------------------------------------
    # FAKE / AI-GENERATED / MANIPULATED / SPOOFED
    # ------------------------------------------------------------

    "fake": "fake",
    "deepfake": "fake",
    "deep-fake": "fake",

    "ai": "fake",
    "ai generated": "fake",
    "ai-generated": "fake",
    "ai_generated": "fake",
    "aigenerated": "fake",

    "synthetic": "fake",
    "artificial": "fake",
    "generated": "fake",
    "manipulated": "fake",

    "fake image": "fake",
    "ai image": "fake",
    "generated image": "fake",
    "synthetic image": "fake",

    # Common audio-model label variants
    "spoof": "fake",
    "spoofed": "fake",
    "cloned": "fake",
    "voice cloned": "fake",
    "synthetic speech": "fake",
    "ai voice": "fake",
    "aivoice": "fake",
    "label 1": "fake",

    # ------------------------------------------------------------
    # REAL / AUTHENTIC / HUMAN / BONA FIDE
    # ------------------------------------------------------------

    "real": "real",
    "human": "real",
    "authentic": "real",
    "original": "real",
    "genuine": "real",

    "real image": "real",
    "human image": "real",
    "authentic image": "real",
    "original image": "real",

    # Common audio-model label variants
    "bonafide": "real",
    "bona fide": "real",
    "bona-fide": "real",
    "human speech": "real",
    "human voice": "real",
    "humanvoice": "real",
    "label 0": "real",
}


# ================================================================
# LABEL NORMALIZATION
# ================================================================

def normalize_label(label: Any) -> str:
    """
    Convert a model label into a normalized format.

    Example:

        "AI-Generated" -> "ai generated"
        "AI_GENERATED" -> "ai generated"
        " REAL "       -> "real"
    """

    return (
        str(label)
        .strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
    )


def get_bucket(label: Any) -> str | None:
    """
    Convert a model label into either:

        fake
        real

    Returns None if the label isn't recognized.
    """

    normalized = normalize_label(label)

    normalized_mapping = {
        normalize_label(key): value
        for key, value in LABEL_TO_BUCKET.items()
    }

    return normalized_mapping.get(normalized)


# ================================================================
# IMAGE PROCESSING
# ================================================================

def prepare_image(image_bytes: bytes) -> bytes:
    """
    Validate and normalize uploaded image bytes.

    The image is:
        - opened using Pillow
        - fully decoded
        - converted to RGB
        - encoded as JPEG

    Returns:
        JPEG bytes
    """

    if not image_bytes:
        raise ValueError(
            "No image data was provided."
        )

    try:
        image = Image.open(
            io.BytesIO(image_bytes)
        )

        # Force complete decoding.
        image.load()

        # Convert images such as RGBA / grayscale / palette
        # to standard RGB.
        if image.mode != "RGB":
            image = image.convert("RGB")

        output = io.BytesIO()

        image.save(
            output,
            format="JPEG",
            quality=95,
        )

        return output.getvalue()

    except Exception as exc:
        raise ValueError(
            f"Unable to process the uploaded image: {exc}"
        ) from exc


# ================================================================
# HUGGING FACE ERROR HANDLER
# ================================================================

def handle_huggingface_error(exc: Exception, model_name: str = HF_IMAGE_MODEL) -> None:
    """
    Convert common Hugging Face errors into useful messages.
    """

    error_text = str(exc)

    # ------------------------------------------------------------
    # 403
    # ------------------------------------------------------------

    if "403" in error_text or "Forbidden" in error_text:

        raise RuntimeError(
            "\n\n"
            "HUGGING FACE 403 FORBIDDEN\n"
            "--------------------------------\n"
            "Your Hugging Face token does not have permission "
            "to call Inference Providers.\n\n"
            "Fix:\n"
            "1. Open https://huggingface.co/settings/tokens\n"
            "2. Create a Fine-grained token.\n"
            "3. Enable:\n"
            "   'Make calls to Inference Providers'\n"
            "4. Copy the new token.\n"
            "5. Update HF_TOKEN in your .env file.\n"
            "6. Restart Streamlit.\n"
        ) from exc

    # ------------------------------------------------------------
    # 401
    # ------------------------------------------------------------

    if "401" in error_text or "Unauthorized" in error_text:

        raise RuntimeError(
            "\n\n"
            "HUGGING FACE 401 UNAUTHORIZED\n"
            "--------------------------------\n"
            "The Hugging Face token is invalid or not being "
            "loaded correctly.\n\n"
            "Check your .env file:\n"
            "HF_TOKEN=hf_your_token_here\n"
        ) from exc

    # ------------------------------------------------------------
    # 404
    # ------------------------------------------------------------

    if "404" in error_text or "Not Found" in error_text:

        raise RuntimeError(
            "\n\n"
            "HUGGING FACE MODEL NOT FOUND\n"
            "--------------------------------\n"
            f"Configured model:\n{model_name}\n\n"
            "Check that the model ID is correct and available "
            "for inference."
        ) from exc

    # ------------------------------------------------------------
    # CONTENT TYPE / BAD REQUEST
    # ------------------------------------------------------------

    if "content type" in error_text.lower() or "400" in error_text or "Bad request" in error_text:

        raise RuntimeError(
            "\n\n"
            "HUGGING FACE BAD REQUEST\n"
            "--------------------------------\n"
            f"Configured model:\n{model_name}\n\n"
            "The request was rejected before inference ran. This "
            "usually means the model isn't reachable via HF's "
            "real-time inference router (e.g. it's a community "
            "model not deployed on any Inference Provider), or the "
            "image content type wasn't recognized.\n\n"
            f"Original error:\n{error_text}"
        ) from exc

    # ------------------------------------------------------------
    # OTHER ERRORS
    # ------------------------------------------------------------

    raise RuntimeError(
        f"Hugging Face inference failed:\n{error_text}"
    ) from exc


# ================================================================
# MODEL RESPONSE EXTRACTION
# ================================================================

def extract_item_value(
    item: Any,
    attribute: str,
) -> Any:
    """
    Supports both:

        Classification(label=..., score=...)

    and dictionary responses:

        {"label": ..., "score": ...}
    """

    value = getattr(
        item,
        attribute,
        None,
    )

    if value is not None:
        return value

    if isinstance(item, dict):
        return item.get(attribute)

    return None


# ================================================================
# MAIN DETECTOR
# ================================================================

def build_detection_result(predictions: Any, model_name: str) -> dict:
    """Turn a classification response into DeepGuard scores."""

    if not predictions:
        raise RuntimeError("The model returned no predictions.")

    fake_score = 0.0
    real_score = 0.0
    unknown_labels = []
    raw_results = []

    for item in predictions:
        label = extract_item_value(item, "label")
        score = extract_item_value(item, "score")
        if label is None:
            continue
        try:
            score = float(score)
        except (TypeError, ValueError):
            continue

        raw_results.append({"label": str(label), "score": score})
        bucket = get_bucket(label)
        if bucket is None:
            unknown_labels.append(str(label))
        elif bucket == "fake":
            fake_score += score
        elif bucket == "real":
            real_score += score

    if fake_score == 0 and real_score == 0:
        labels = ", ".join(unknown_labels) or "(no usable labels)"
        raise RuntimeError(
            "MODEL LABELS NOT RECOGNIZED\n"
            "--------------------------------\n"
            f"Model: {model_name}\n\n"
            f"Returned labels:\n{labels}\n\n"
            "Update LABEL_TO_BUCKET in detector.py to match this model's labels."
        )

    total = fake_score + real_score
    if total <= 0:
        raise RuntimeError("Unable to calculate probabilities from the model response.")

    fake_probability = fake_score / total * 100
    real_probability = real_score / total * 100
    prediction = "deepfake" if fake_probability >= real_probability else "real"
    confidence = max(fake_probability, real_probability)

    return {
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "fake_probability": round(fake_probability, 2),
        "real_probability": round(real_probability, 2),
        "raw_results": raw_results,
    }

def detect_image(image_bytes: bytes) -> dict:
    """
    Run deepfake detection.

    Parameters
    ----------
    image_bytes:
        Raw uploaded image bytes.

    Returns
    -------
    dict
        Example:

        {
            "prediction": "deepfake",
            "confidence": 91.24,
            "fake_probability": 91.24,
            "real_probability": 8.76,
            "raw_results": [...]
        }
    """

    # ============================================================
    # STEP 1 - PREPARE IMAGE
    # ============================================================

    normalized_image = prepare_image(
        image_bytes
    )

    # ============================================================
    # STEP 2 - CALL HUGGING FACE
    # ============================================================

    try:
        predictions = client.image_classification(
            normalized_image,
            model=HF_IMAGE_MODEL,
        )
        deepfake_result = build_detection_result(predictions, HF_IMAGE_MODEL)
    except Exception as exc:
        handle_huggingface_error(exc, HF_IMAGE_MODEL)
        return  # unreachable: handle_huggingface_error always raises

    # The deepfake model can miss artwork. Add a specialist AI-art model so
    # generated illustrations are not treated as ordinary authentic photos.
    try:
        ai_predictions = client.image_classification(
            normalized_image,
            model=HF_AI_IMAGE_MODEL,
        )
        ai_art_result = build_detection_result(ai_predictions, HF_AI_IMAGE_MODEL)
    except Exception:
        ai_art_result = None

    if ai_art_result is None:
        deepfake_result["image_models"] = [HF_IMAGE_MODEL]
        return deepfake_result

    ai_weight = AI_IMAGE_MODEL_WEIGHT
    deepfake_weight = 1.0 - ai_weight
    fake_probability = (
        deepfake_result["fake_probability"] * deepfake_weight
        + ai_art_result["fake_probability"] * ai_weight
    )
    real_probability = 100.0 - fake_probability
    prediction = "deepfake" if fake_probability >= real_probability else "real"
    return {
        "prediction": prediction,
        "confidence": round(max(fake_probability, real_probability), 2),
        "fake_probability": round(fake_probability, 2),
        "real_probability": round(real_probability, 2),
        "image_models": [HF_IMAGE_MODEL, HF_AI_IMAGE_MODEL],
        "model_results": {
            HF_IMAGE_MODEL: deepfake_result,
            HF_AI_IMAGE_MODEL: ai_art_result,
        },
    }


# ================================================================
# VIDEO DETECTION (VISUAL TRACK)
# ================================================================

def extract_video_frames(video_bytes: bytes, filename: str) -> list[bytes]:
    """Extract evenly spaced JPEG frames without keeping an uploaded video."""

    if not video_bytes:
        raise ValueError("No video data was provided.")

    suffix = Path(filename or "upload.mp4").suffix.lower() or ".mp4"
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(video_bytes)
            temp_path = temp_file.name

        capture = cv2.VideoCapture(temp_path)
        if not capture.isOpened():
            raise ValueError("The uploaded video could not be opened.")

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            capture.release()
            raise ValueError("The video contains no readable frames.")

        sample_count = min(VIDEO_FRAME_SAMPLES, frame_count)
        positions = [round(index * (frame_count - 1) / max(sample_count - 1, 1)) for index in range(sample_count)]
        frames = []
        for position in positions:
            capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            success, frame = capture.read()
            if not success:
                continue
            encoded, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if encoded:
                frames.append(jpeg.tobytes())
        capture.release()

        if not frames:
            raise ValueError("No readable frames could be extracted from this video.")
        return frames
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def detect_video(video_bytes: bytes, filename: str) -> dict:
    """Analyse sampled video frames and average their image-model probabilities."""

    frames = extract_video_frames(video_bytes, filename)
    frame_results = [detect_image(frame) for frame in frames]
    fake_probability = sum(item["fake_probability"] for item in frame_results) / len(frame_results)
    real_probability = sum(item["real_probability"] for item in frame_results) / len(frame_results)
    prediction = "deepfake" if fake_probability >= real_probability else "real"

    return {
        "prediction": prediction,
        "confidence": round(max(fake_probability, real_probability), 2),
        "fake_probability": round(fake_probability, 2),
        "real_probability": round(real_probability, 2),
        "media_type": "video",
        "frames_analyzed": len(frame_results),
        "frame_results": [
            {
                "frame": index + 1,
                "prediction": item["prediction"],
                "fake_probability": item["fake_probability"],
            }
            for index, item in enumerate(frame_results)
        ],
    }


# ================================================================
# AUDIO DETECTION (RUNS LOCALLY - see module docstring)
# ================================================================

# Cache so the model/feature extractor are loaded from disk only once
# per process, not on every detect_audio() call.
_AUDIO_MODEL_CACHE: dict[str, Any] = {}


def _load_local_audio_model():
    """
    Lazily import torch/transformers/librosa and load the configured
    audio model. Lazy so that projects that never use audio detection
    don't need these (heavier) dependencies installed at all.
    """

    if "model" in _AUDIO_MODEL_CACHE:
        return _AUDIO_MODEL_CACHE["model"], _AUDIO_MODEL_CACHE["feature_extractor"]

    try:
        import torch  # noqa: F401  (imported for side effect / availability check)
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    except ImportError as exc:
        raise RuntimeError(
            "\n\n"
            "AUDIO DETECTION DEPENDENCIES MISSING\n"
            "--------------------------------\n"
            "Local audio deepfake detection needs torch, transformers, "
            "and librosa. These aren't required for image/video detection.\n\n"
            "Install them with:\n"
            "pip install torch transformers librosa\n"
        ) from exc

    try:
        feature_extractor = AutoFeatureExtractor.from_pretrained(HF_AUDIO_MODEL)
        model = AutoModelForAudioClassification.from_pretrained(HF_AUDIO_MODEL)
        model.eval()
    except Exception as exc:
        raise RuntimeError(
            "\n\n"
            "COULD NOT LOAD LOCAL AUDIO MODEL\n"
            "--------------------------------\n"
            f"Configured model:\n{HF_AUDIO_MODEL}\n\n"
            "Check that HF_AUDIO_MODEL in your .env file is a valid "
            "model ID that supports AutoModelForAudioClassification.\n\n"
            f"Original error:\n{exc}"
        ) from exc

    _AUDIO_MODEL_CACHE["model"] = model
    _AUDIO_MODEL_CACHE["feature_extractor"] = feature_extractor
    return model, feature_extractor


def detect_audio(audio_bytes: bytes, filename: str) -> dict:
    """
    Run deepfake detection on an audio clip.

    Unlike detect_image(), this does NOT call the Hugging Face hosted
    Inference API. Most audio deepfake-classification models (including
    the default HF_AUDIO_MODEL) aren't deployed on any HF Inference
    Provider, so that call would just fail. Instead the model weights
    are downloaded once (via transformers) and inference runs locally.
    """

    if not HF_AUDIO_MODEL:
        raise RuntimeError(
            "Audio detection has not been configured. Add HF_AUDIO_MODEL=<audio "
            "deepfake model id> to your .env file, then restart Streamlit."
        )
    if not audio_bytes:
        raise ValueError("No audio data was provided.")

    try:
        import librosa
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "\n\n"
            "AUDIO DETECTION DEPENDENCIES MISSING\n"
            "--------------------------------\n"
            "Install them with:\n"
            "pip install torch transformers librosa\n"
        ) from exc

    model, feature_extractor = _load_local_audio_model()

    try:
        audio, _sample_rate = librosa.load(io.BytesIO(audio_bytes), sr=16000, mono=True)
    except Exception as exc:
        raise ValueError(
            f"Unable to process the uploaded audio: {exc}"
        ) from exc

    inputs = feature_extractor(
        audio,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True,
    )

    try:
        with torch.no_grad():
            logits = model(**inputs).logits
            probabilities = torch.nn.functional.softmax(logits, dim=-1)[0]
    except Exception as exc:
        raise RuntimeError(
            f"Local audio inference failed:\n{exc}"
        ) from exc

    id2label = model.config.id2label
    predictions = [
        {
            "label": id2label.get(index, str(index)),
            "score": float(probabilities[index]),
        }
        for index in range(probabilities.shape[0])
    ]

    result = build_detection_result(predictions, HF_AUDIO_MODEL)
    result["media_type"] = "audio"
    return result