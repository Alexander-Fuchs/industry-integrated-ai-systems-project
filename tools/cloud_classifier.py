"""Cloud-type classification from webcam images - adapted from Project 4.

Uses a ResNet-18 (frozen ImageNet backbone + trained classification head)
to identify the dominant WMO cloud genus in a sky photograph.  Webcam
images are fetched from the Windy Webcams API by location.
"""

import io
import json
import os
from pathlib import Path

import requests
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TIMEOUT = 15

CLOUD_DESCRIPTIONS = {
    "Ac": "altocumulus - mid-level patchy cloud layer",
    "As": "altostratus - mid-level uniform grey sheet",
    "Cb": "cumulonimbus - towering storm cloud, associated with thunderstorms",
    "Cc": "cirrocumulus - high-level small rippled patches",
    "Ci": "cirrus - high, thin, wispy ice-crystal clouds",
    "Cs": "cirrostratus - high thin veil, often producing halos",
    "Ct": "contrails - aircraft condensation trails",
    "Cu": "cumulus - fair-weather puffy clouds",
    "Ns": "nimbostratus - thick dark layer producing steady rain or snow",
    "Sc": "stratocumulus - low lumpy grey layer",
    "St": "stratus - low uniform grey overcast",
}

CLOUD_CLASSES = list(CLOUD_DESCRIPTIONS.keys())

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_eval_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE + 16),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def build_resnet18(num_classes: int = 11) -> nn.Module:
    """Pretrained ResNet-18 with frozen backbone and a fresh classifier head."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


class CloudClassifier:
    """Classifies cloud types from images, with Windy webcam integration."""

    def __init__(self):
        self._model: nn.Module | None = None
        self._device = torch.device(
            "mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available()
            else "cpu"
        )

    # --- model management ---

    def load_model(self, checkpoint_path: str | Path | None = None):
        """Load the trained cloud classifier.

        If *checkpoint_path* is given, loads saved weights.  Otherwise builds
        a fresh ResNet-18 with ImageNet weights (the head will be untrained).
        """
        model = build_resnet18(num_classes=len(CLOUD_CLASSES))

        if checkpoint_path and Path(checkpoint_path).exists():
            state = torch.load(checkpoint_path, map_location=self._device, weights_only=True)
            model.load_state_dict(state)
            print(f"Loaded checkpoint from {checkpoint_path}")

        model.to(self._device).eval()
        self._model = model

    # --- webcam fetching ---

    @staticmethod
    def fetch_webcam_image(latitude: float, longitude: float, radius_km: int = 50) -> dict:
        """Find the nearest Windy webcam and download its current image.

        Tries increasing radii (50 → 100 → 200 km) until a camera is found.
        Returns a dict with image bytes, camera title, and location info.
        """
        api_key = os.environ.get("WINDY_API_KEY", "")
        if not api_key:
            return {"error": "WINDY_API_KEY environment variable not set"}

        headers = {"X-WINDY-API-KEY": api_key}
        base_url = "https://api.windy.com/webcams/api/v3/webcams"

        radii = [radius_km, 100, 200]
        webcams = []

        for r in radii:
            params = {
                "nearby": f"{latitude},{longitude},{r}",
                "include": "images,location",
                "limit": 3,
            }
            try:
                resp = requests.get(base_url, headers=headers, params=params, timeout=TIMEOUT)
                resp.raise_for_status()
                data = resp.json()
                webcams = data.get("webcams", [])
                if webcams:
                    break
            except Exception:
                continue

        if not webcams:
            return {"error": f"No webcams found within 200 km of ({latitude}, {longitude})"}

        cam = webcams[0]
        title = cam.get("title", "Unknown webcam")
        loc = cam.get("location", {})

        # get the current preview image
        images = cam.get("images", {})
        current = images.get("current", {})
        preview_url = current.get("preview") or current.get("thumbnail")

        if not preview_url:
            return {"error": "Webcam found but no image URL available"}

        try:
            img_resp = requests.get(preview_url, timeout=TIMEOUT)
            img_resp.raise_for_status()
            image_bytes = img_resp.content
        except Exception as exc:
            return {"error": f"Failed to download webcam image: {exc}"}

        return {
            "image_bytes": image_bytes,
            "title": title,
            "city": loc.get("city", ""),
            "region": loc.get("region", ""),
            "country": loc.get("country", ""),
            "latitude": loc.get("latitude"),
            "longitude": loc.get("longitude"),
        }

    # --- classification ---

    def classify_image(self, image: Image.Image, top_k: int = 3) -> list[dict]:
        """Run the cloud classifier on a PIL image, return top-k predictions."""
        if self._model is None:
            self.load_model(CHECKPOINT_DIR / "cloud_resnet18.pt")

        tensor = _eval_transform(image.convert("RGB")).unsqueeze(0).to(self._device)

        with torch.no_grad():
            logits = self._model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze()

        top_probs, top_idx = probs.topk(top_k)
        results = []
        for prob, idx in zip(top_probs, top_idx):
            label = CLOUD_CLASSES[idx.item()]
            results.append({
                "class": label,
                "description": CLOUD_DESCRIPTIONS[label],
                "confidence": round(prob.item(), 3),
            })
        return results

    # --- combined tool method (for the agent) ---

    def classify_webcam(self, latitude: float, longitude: float) -> str:
        """Fetch a nearby webcam image, classify clouds, return JSON result.

        Saves the webcam image to data/ so it can be displayed in the notebook.
        """
        try:
            cam_data = self.fetch_webcam_image(latitude, longitude)

            if "error" in cam_data:
                return json.dumps(cam_data)

            image = Image.open(io.BytesIO(cam_data["image_bytes"]))
            predictions = self.classify_image(image)

            # save the image for notebook display
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            img_path = DATA_DIR / "last_webcam.jpg"
            image.save(img_path)

            return json.dumps({
                "webcam_title": cam_data["title"],
                "webcam_city": cam_data["city"],
                "webcam_region": cam_data["region"],
                "webcam_location": {
                    "latitude": cam_data["latitude"],
                    "longitude": cam_data["longitude"],
                },
                "predictions": predictions,
                "image_path": str(img_path),
                "note": (
                    "Cloud classification is based on a ResNet-18 model trained on "
                    "the CCSN dataset (ground-based sky photos). Webcam images may "
                    "differ in framing and quality, so treat predictions as indicative."
                ),
            })
        except Exception as exc:
            return json.dumps({"error": str(exc)})
