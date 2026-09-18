"""Load YOLO models and normalize their detections for the tracker.

The mating-pair model is the decision model. It draws one box around a possible
mating pair. When a fly model is enabled, its tracked boxes supply identities and
movement context; they cannot create a mating by themselves.

``YOLODetector`` hides the differences between PyTorch, TensorRT, and ONNX files.
The conversion and fusion helpers remove duplicate boxes, convert Ultralytics
objects into ``FlyDetection`` records, and associate a pair box with up to two fly
track IDs. In pair-only mode, ``synthetic_pair_from_boxes`` creates the minimal
tracking records needed by the same downstream monitor.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from . import config
from .tracking import Detection, bbox_iou, bbox_center

logger = logging.getLogger(__name__)


# Common detection record used by both model backends.
@dataclass
class FlyDetection:
    """Normalized box, confidence, center, area, and optional tracker ID."""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    center: Tuple[int, int]
    area: float
    track_id: Optional[int] = None

    @classmethod
    def from_yolo_box(cls, box) -> "FlyDetection":
        """Convert one Ultralytics box into integer image coordinates."""
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        confidence = float(box.conf[0])
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        area = (x2 - x1) * (y2 - y1)
        return cls(bbox=(x1, y1, x2, y2), confidence=confidence, center=center, area=area)


# Conversion and duplicate suppression before tracking.
def to_v2_detection(det) -> Detection:
    """Convert a ``FlyDetection`` into the tracker's float-coordinate record."""
    return Detection(
        bbox=tuple(float(x) for x in det.bbox),
        confidence=float(det.confidence),
    )


def _det_iou(a, b) -> float:
    """Return intersection over union for two normalized detections."""
    ax1, ay1, ax2, ay2 = a.bbox
    bx1, by1, bx2, by2 = b.bbox
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    union = max(1.0, a.area + b.area - inter)
    return inter / union


def _det_overlap_smaller_fraction(a, b) -> float:
    """Return intersection area divided by the smaller detection's area."""
    ax1, ay1, ax2, ay2 = a.bbox
    bx1, by1, bx2, by2 = b.bbox
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    return inter / max(1.0, min(a.area, b.area))


def _suppress_duplicate_detections(detections: List, center_distance_px: float) -> List:
    """Keep the highest-confidence box from each overlapping detection cluster."""
    kept = []
    for det in sorted(detections, key=lambda item: item.confidence, reverse=True):
        duplicate = False
        for kept_det in kept:
            dx = det.center[0] - kept_det.center[0]
            dy = det.center[1] - kept_det.center[1]
            center_distance = math.hypot(dx, dy)
            if (
                _det_iou(det, kept_det) >= 0.22
                or _det_overlap_smaller_fraction(det, kept_det) >= 0.60
                or center_distance <= center_distance_px
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(det)
    kept.sort(key=lambda item: item.confidence, reverse=True)
    return kept


# Pure helpers that associate pair boxes with fly tracks.
def _center_in_bbox(center, bbox) -> bool:
    """Return whether a point lies inside a box, including its boundary."""
    x, y = center
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def two_fly_ids_closest_to(box: Detection,
                           fly_tracks: Sequence[Tuple[str, Detection]]
                           ) -> List[str]:
    """Return up to two fly track ids that a pair-box contains.

    Ranking (section 5.3): containment first (fly centre inside the box), then
    IoU with the box, then centre distance. Deterministic tie-break by track_id.
    It is OK to return 0 or 1 ids -- during a tight mount the fly model often sees
    fewer than two flies inside the box (anchoring carries members forward).
    """
    box_center = bbox_center(box.bbox)

    def sort_key(item):
        """Rank contained and overlapping fly tracks ahead of distant tracks."""
        track_id, det = item
        contained = _center_in_bbox(det.center, box.bbox)
        iou = bbox_iou(det.bbox, box.bbox)
        d = math.hypot(det.center[0] - box_center[0], det.center[1] - box_center[1])
        # higher contained, higher iou, lower distance == better; track_id breaks ties.
        return (0 if contained else 1, -iou, d, str(track_id))

    ranked = sorted(fly_tracks, key=sort_key)
    members: List[str] = []
    for track_id, det in ranked:
        contained = _center_in_bbox(det.center, box.bbox)
        iou = bbox_iou(det.bbox, box.bbox)
        # a fly is a plausible member if it is inside the box or overlaps it at all.
        if contained or iou > 0.0:
            members.append(track_id)
        if len(members) == 2:
            break
    return members


def fuse(frame_index: int,
         pair_boxes: Sequence[Detection],
         fly_tracks: Sequence[Tuple[str, Detection]],
         fly_length: float) -> List[Tuple[Detection, List[str]]]:
    """Per-frame fusion: bind each pair-box to the (<=2) fly tracks it contains.

    Returns a list of (pair_box, [member_fly_id, ...]) bindings for this frame.
    The pair-box is the truth about WHETHER mating; the fly tracks are the truth
    about WHO and (when the box drops) WHERE. Never let the absence of two visible
    fly boxes block a pair-box: a binding with 0 or 1 members is still emitted.
    """
    bindings: List[Tuple[Detection, List[str]]] = []
    for box in pair_boxes:
        members = two_fly_ids_closest_to(box, fly_tracks)
        bindings.append((box, members))
    return bindings


# ===========================================================================
# Pair-box-only synthesis (shared by the offline runner and the live camera path)
# ===========================================================================
def synthetic_pair_from_boxes(pair_dets: List["FlyDetection"]) -> List["FlyDetection"]:
    """Pair-box-only mode: with no fly model, stand in two placeholder "flies" inside each pair-box
    so the rest of the pipeline (candidate -> persistence -> confirm -> count) runs unchanged, but
    the mating is now carried by the box instead of by two real flies.

    Shared by offline_runner (offline clips) and hardware.ThreadedFrameProcessor (live camera) so
    both feed the monitor byte-identical placeholder flies for the same boxes.

    Two placeholders sit to either side of the box centre, far enough apart to be two distinct tracks
    but close enough to always form one pair candidate, and each is about fly-sized (roughly half the
    box) because the tracker rejects sub-fly-sized detections. Their ids come from the box's stable
    track id (assigned by PairBoxTracker), so the pair keeps the same two ids as it walks across the
    dish; a box elsewhere gets different ids and its own mating. There is at most one pair per box, so
    the fly-pairing duplicate (two fly pairs claiming one box) cannot happen here.

    Fallback: a box with no track id (a caller that didn't run the box tracker) still gets a grid-cell
    id from its centre, which keeps a stationary mating stable but changes when it moves -- the old
    behaviour, kept only so an un-tracked caller doesn't break."""
    flies: List[FlyDetection] = []
    for box in pair_dets:
        x1, y1, x2, y2 = box.bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
        if box.track_id is not None:
            base = (int(box.track_id) & 0x3FFFFF) * 2
        else:
            base = ((int(cx // 20) * 4096 + int(cy // 20)) & 0x3FFFFF) * 2
        # Pair-derived placeholders use high confidence so the individual-fly
        # filter does not discard the monitor input synthesized from a valid box.
        fw, fh = w * 0.45, h * 0.7
        for k, sign in enumerate((-1, 1)):
            fcx = cx + sign * w * 0.28
            flies.append(FlyDetection(
                bbox=(int(fcx - fw / 2), int(cy - fh / 2), int(fcx + fw / 2), int(cy + fh / 2)),
                confidence=0.9,
                center=(int(fcx), int(cy)),
                area=float(fw * fh),
                track_id=base + k,
            ))
    return flies


# ===========================================================================
# Ultralytics model wrapper used by live and offline inference.
# ===========================================================================
class YOLODetector:
    """Load and run either the fly model or the mating-pair model."""

    def __init__(self, model_path: str, kind: str = "fly"):
        """Store the requested path and model role without loading weights yet."""
        self.model_path = str(model_path)
        self.kind = kind  # "fly" or "mating-pair"
        self.model = None
        self.last_inference_error: Optional[str] = None
        self.inference_error_count = 0
        self.logger = logging.getLogger(f"{__name__}.YOLODetector")

    def load(self) -> bool:
        """Load the YOLO model. Raises a friendly FileNotFoundError if the weights
        are absent (they are runtime inputs, never stubbed)."""
        # Validate the path first so a missing .pt gives a clear, actionable error
        # rather than a cryptic ultralytics traceback.
        resolved = config.resolve_model_path(self.model_path, self.kind)  # friendly raise if missing
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required to load YOLO models "
                "(pip install ultralytics)."
            ) from exc
        # The path exists (resolve_model_path validated it); a present-but-unloadable
        # file returns False so GUI callers can show their own error and continue.
        try:
            self.model = YOLO(str(resolved))
        except Exception as exc:
            self.logger.error("Failed to load %s model from %s: %s", self.kind, resolved, exc)
            self.model = None
            return False
        self.last_inference_error = None
        self.inference_error_count = 0
        self.logger.info("Loaded %s model from %s", self.kind, resolved)
        return True

    def _record_inference_error(self, exc: Exception) -> None:
        """Save an inference error for the frame processor and session log."""
        self.last_inference_error = f"{type(exc).__name__}: {exc}"
        self.inference_error_count += 1
        self.logger.error("Detection failed: %s", exc)

    def _predict_kwargs(self) -> dict:
        """Build Ultralytics arguments for this model role and backend."""
        kwargs = {"verbose": False}
        if config.YOLO_DEVICE:
            kwargs["device"] = config.YOLO_DEVICE
        is_tensorrt_engine = Path(self.model_path).suffix.lower() == ".engine"
        if (config.YOLO_HALF and config.YOLO_DEVICE and config.YOLO_DEVICE.lower() != "cpu"
                and not is_tensorrt_engine):
            kwargs["half"] = True
        if self.kind == "mating-pair":
            kwargs["conf"] = config.MATING_PAIR_CONF
        elif self.kind == "fly":
            kwargs["conf"] = config.MIN_DETECTION_CONFIDENCE
        return kwargs

    def detect(self, frame, conf: Optional[float] = None) -> List[FlyDetection]:
        """Plain prediction (no tracking). Used by the pair model. `conf` overrides the confidence
        floor for this call -- pair-only lowers it to the sustain floor so weak boxes are kept."""
        if self.model is None:
            return []
        try:
            kwargs = self._predict_kwargs()
            if conf is not None:
                kwargs["conf"] = float(conf)
            results = self.model(frame, **kwargs)
            detections = []
            for result in results:
                boxes = getattr(result, "boxes", None)
                if not boxes:
                    continue
                for box in boxes:
                    detections.append(FlyDetection.from_yolo_box(box))
            self.last_inference_error = None
            return detections
        except Exception as exc:
            self._record_inference_error(exc)
            return []
    def track(self, frame) -> List[FlyDetection]:
        """ByteTrack path: persistent ids across frames (used by the fly model).
        Falls back to plain predict if .track is unavailable so detection never dies.
        """
        if self.model is None:
            return []
        predict_kwargs = self._predict_kwargs()
        try:
            results = None
            if config.USE_BYTETRACK:
                try:
                    results = self.model.track(
                        frame, persist=True, tracker=config.BYTETRACK_CONFIG, **predict_kwargs
                    )
                except Exception as track_exc:
                    self.logger.warning("ByteTrack unavailable, using predict: %s", track_exc)
                    results = None
            if results is None:
                try:
                    results = self.model(frame, **predict_kwargs)
                except TypeError:
                    results = self.model(frame, verbose=False)

            detections = []
            for result in results:
                boxes = getattr(result, "boxes", None)
                if not boxes:
                    continue
                ids = boxes.id.tolist() if getattr(boxes, "id", None) is not None else None
                for i, box in enumerate(boxes):
                    det = FlyDetection.from_yolo_box(box)
                    if ids is not None and i < len(ids):
                        raw = ids[i]
                        if raw == raw:  # filter NaN
                            det.track_id = int(raw)
                    detections.append(det)
            self.last_inference_error = None
            return detections
        except Exception as exc:
            self._record_inference_error(exc)
            return []


def load_model_file(model_path: str, kind: str = "mating-pair", detector_factory=YOLODetector):
    """Load one user-selected model without letting a bad selection close the GUI.

    A filename is never used as a model-type gate: any existing file is handed to Ultralytics, which
    decides whether it is compatible YOLO weights. The returned error is display-ready, so callers can
    preserve an already-loaded model and let the user immediately choose another file.
    """
    requested = Path(str(model_path).strip()).expanduser()
    try:
        resolved = config.resolve_model_path(requested, kind)
    except (OSError, ValueError) as exc:
        return None, str(requested), str(exc)

    try:
        detector = detector_factory(str(resolved), kind=kind)
    except Exception as exc:
        return None, str(resolved), f"Could not prepare {kind} model: {exc}"
    try:
        loaded = detector.load()
    except Exception as exc:
        return None, str(resolved), f"Could not load {kind} model: {exc}"
    if not loaded:
        return None, str(resolved), (
            f"Could not load {kind} model from {resolved}. "
            "Choose another compatible YOLO .pt file or a TensorRT engine built on this Jetson."
        )
    return detector, str(resolved), None
