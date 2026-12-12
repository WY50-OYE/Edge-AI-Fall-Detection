from __future__ import annotations

import math
import threading
from collections import Counter, deque
from enum import Enum

import cv2
import numpy as np


NOSE = 0
L_EYE, R_EYE = 1, 2
L_EAR, R_EAR = 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16


class PostureState(str, Enum):
    STANDING = "standing"
    SITTING = "sitting"
    CROUCHING = "crouching"
    FALLING = "falling"
    FALLEN = "fallen"
    LYING = "lying"
    UNKNOWN = "unknown"


class Config:
    KPT_CONF_MIN = 0.25
    BBOX_ASPECT_LYING = 1.25
    BBOX_ASPECT_SITTING_MAX = 0.95
    TORSO_ANGLE_LYING = 50.0
    TORSO_ANGLE_CROUCH = 25.0
    HEAD_HIP_NORM_LYING = 0.30
    FALL_VELOCITY_THRESH = 22.0
    STATE_SMOOTH_WINDOW = 6
    FALLEN_ALERT_FRAMES = 25
    FALLING_ALERT_FRAMES = 10
    MAX_TRACK_GAP = 30
    IOU_MATCH_THRESH = 0.18
    SITTING_TORSO_MAX = 40.0 
    SITTING_KNEE_ANGLE_MAX = 150 
    STANDING_KNEE_ANGLE_MIN = 150
    STANDING_TORSO_MAX = 20.0 
    CROUCHING_KNEE_ANGLE_MAX = 160 
    CROUCHING_ANKLE_REL_MIN = -1.5
    CROUCHING_TORSO_MIN = 25.0


_cfg_lock = threading.Lock()


def get_cfg_dict():
    with _cfg_lock:
        return {k: v for k, v in vars(Config).items()
                if not k.startswith("_") and k.isupper()}


def set_cfg(**kwargs):
    with _cfg_lock:
        upper_map = {k.upper(): k for k in vars(Config).keys()
                     if k.isupper()}
        for k, v in kwargs.items():
            target = upper_map.get(k.upper())
            if target is None:
                raise KeyError(f"unknown config field: {k}")
            setattr(Config, target, v)


STATE_COLORS = {
    "standing":  (60, 220, 60),
    "sitting":   (60, 200, 220),
    "crouching": (220, 200, 60),
    "falling":   (40, 90, 255),
    "fallen":    (30, 30, 230),
    "unknown":   (140, 140, 140),
}


def get_kpt(kpts, idx, conf_min=None):
    if conf_min is None:
        conf_min = Config.KPT_CONF_MIN
    if idx >= len(kpts):
        return None
    x, y, c = kpts[idx]
    if c < conf_min:
        return None
    return (x, y, c)


def midpoint(kpts, i1, i2, conf_min=None):
    a = get_kpt(kpts, i1, conf_min)
    b = get_kpt(kpts, i2, conf_min)
    if a is None or b is None:
        return None
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, min(a[2], b[2]))


def _angle_at(a, b, c):
    if a is None or b is None or c is None:
        return None
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-3 or n2 < 1e-3:
        return None
    cos = (v1x * v2x + v1y * v2y) / (n1 * n2)
    cos = max(-1.0, min(1.0, cos))
    return math.degrees(math.acos(cos))


def extract_features(kpts, box, prev_nose_y=None):
    feats = {"_kpts": kpts, "_box": box}
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    feats["bbox_w"] = float(w)
    feats["bbox_h"] = float(h)
    feats["bbox_aspect"] = w / max(h, 1)
    feats["bbox_extent"] = h / max(w, 1)
    feats["bbox_area"] = float(w * h)

    sh_mid = midpoint(kpts, L_SHOULDER, R_SHOULDER)
    hip_mid = midpoint(kpts, L_HIP, R_HIP)
    nose = get_kpt(kpts, NOSE)
    knee_mid = midpoint(kpts, L_KNEE, R_KNEE)
    ankle_mid = midpoint(kpts, L_ANKLE, R_ANKLE)

    torso_len = 0.0
    if sh_mid and hip_mid:
        dx = sh_mid[0] - hip_mid[0]
        dy = sh_mid[1] - hip_mid[1]
        torso_len = math.hypot(dx, dy)
        feats["torso_len"] = torso_len
        feats["torso_angle"] = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))
    else:
        feats["torso_len"] = 0.0
        feats["torso_angle"] = None

    if nose and hip_mid and torso_len > 1:
        feats["head_hip_vert"] = abs(nose[1] - hip_mid[1]) / torso_len
    else:
        feats["head_hip_vert"] = None

    if knee_mid and hip_mid and torso_len > 1:
        feats["knee_rel_y"] = (knee_mid[1] - hip_mid[1]) / torso_len
    else:
        feats["knee_rel_y"] = None

    if ankle_mid and hip_mid and torso_len > 1:
        feats["ankle_rel_y"] = (ankle_mid[1] - hip_mid[1]) / torso_len
    else:
        feats["ankle_rel_y"] = None

    knee_angles = []
    for h_pt, k_pt, a_pt in [
        (get_kpt(kpts, L_HIP), get_kpt(kpts, L_KNEE), get_kpt(kpts, L_ANKLE)),
        (get_kpt(kpts, R_HIP), get_kpt(kpts, R_KNEE), get_kpt(kpts, R_ANKLE)),
    ]:
        ang = _angle_at(h_pt, k_pt, a_pt)
        if ang is not None:
            knee_angles.append(ang)
    if knee_angles:
        feats["knee_angle"] = sum(knee_angles) / len(knee_angles)
    else:
        feats["knee_angle"] = None

    if nose and prev_nose_y is not None:
        feats["nose_velocity"] = nose[1] - prev_nose_y
    else:
        feats["nose_velocity"] = None

    if nose:
        feats["nose_y"] = nose[1]
        feats["nose_x"] = nose[0]
    return feats


def classify_posture(feats):
    angle     = feats.get("torso_angle")
    aspect    = feats.get("bbox_aspect")
    extent    = feats.get("bbox_extent")
    head_hip  = feats.get("head_hip_vert")
    knee_rel  = feats.get("knee_rel_y")
    ankle_rel = feats.get("ankle_rel_y")
    knee_ang  = feats.get("knee_angle")
    velocity  = feats.get("nose_velocity")

    if (
        velocity is not None
        and velocity > Config.FALL_VELOCITY_THRESH
        and angle is not None
        and angle > 20
    ):
        return PostureState.FALLING

    if angle is not None and angle > Config.TORSO_ANGLE_LYING:
        return PostureState.FALLEN
    if aspect is not None and aspect > Config.BBOX_ASPECT_LYING:
        return PostureState.FALLEN
    if (
        head_hip is not None
        and head_hip < Config.HEAD_HIP_NORM_LYING
        and angle is not None
        and angle > 30
    ):
        return PostureState.FALLEN

    if (
        angle is not None
        and Config.CROUCHING_TORSO_MIN < angle <= Config.TORSO_ANGLE_LYING
        and knee_ang is not None
        and knee_ang < Config.CROUCHING_KNEE_ANGLE_MAX
    ):
        return PostureState.CROUCHING

    if (
        angle is not None
        and angle <= Config.SITTING_TORSO_MAX
        and knee_ang is not None
        and knee_ang < Config.SITTING_KNEE_ANGLE_MAX
    ):
        if extent is None or extent < 2.5:
            return PostureState.SITTING

    if (
        angle is not None
        and angle < Config.STANDING_TORSO_MAX
        and (knee_ang is None or knee_ang > Config.STANDING_KNEE_ANGLE_MIN)
    ):
        return PostureState.STANDING

    return PostureState.UNKNOWN


def iou(a, b):
    if a is None or b is None:
        return 0.0
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = max(1, (a[2] - a[0])) * max(1, (a[3] - a[1]))
    areaB = max(1, (b[2] - b[0])) * max(1, (b[3] - b[1]))
    return inter / (areaA + areaB - inter + 1e-5)


class Track:
    _next_id = 1
    _id_lock = threading.Lock()

    def __init__(self, box, raw_state, frame_id, feats=None):
        with Track._id_lock:
            self.id = Track._next_id
            Track._next_id += 1
        self.box = box
        self.state = raw_state
        self.state_history = deque(maxlen=Config.STATE_SMOOTH_WINDOW * 3)
        self.state_history.append(raw_state)
        self.state_start_frame = frame_id
        self.frame_id = frame_id
        self.frames_since_update = 0
        self.alerted = False
        self.prev_nose_y = None
        self.feats = feats
        if feats is not None and feats.get("nose_y") is not None:
            self.prev_nose_y = feats["nose_y"]

    def update(self, box, raw_state, feats, frame_id):
        self.box = box
        self.frame_id = frame_id
        self.frames_since_update = 0
        self.state_history.append(raw_state)
        self.feats = feats

        if feats.get("nose_velocity") is not None and feats.get("nose_y") is not None:
            self.prev_nose_y = feats["nose_y"]

        counter = Counter(self.state_history)
        new_state, _ = counter.most_common(1)[0]

        if new_state != self.state:
            self.state = new_state
            self.state_start_frame = frame_id
            if new_state not in (PostureState.FALLEN, PostureState.FALLING):
                self.alerted = False

        return self.state

    def tick(self):
        self.frames_since_update += 1

    @property
    def is_alive(self):
        return self.frames_since_update < Config.MAX_TRACK_GAP

    @property
    def time_in_state(self):
        return self.frame_id - self.state_start_frame


class Tracker:
    def __init__(self):
        self.tracks = []

    def update(self, detections, frame_id):
        for t in self.tracks:
            t.tick()

        n_d = len(detections)
        if n_d == 0:
            self.tracks = [t for t in self.tracks if t.is_alive]
            return []

        n_t = len(self.tracks)

        if n_t == 0:
            for det in detections:
                trk = Track(det["box"], det["raw_state"], frame_id, det["feats"])
                self.tracks.append(trk)
                det["track_id"] = trk.id
                det["state"] = trk.state
            return detections

        det_boxes = np.array([d["box"] for d in detections], dtype=np.float32)
        trk_boxes = np.array([t.box for t in self.tracks], dtype=np.float32)

        iou_matrix = _iou_matrix(det_boxes, trk_boxes)

        used_d, used_t, pairs = set(), set(), []
        if iou_matrix.size:
            order = np.dstack(
                np.unravel_index(
                    np.argsort(-iou_matrix.ravel()), iou_matrix.shape
                )
            )[0]
            for di, ti in order:
                if iou_matrix[di, ti] < Config.IOU_MATCH_THRESH:
                    break
                if di in used_d or ti in used_t:
                    continue
                used_d.add(di)
                used_t.add(ti)
                pairs.append((di, ti))

        for di, ti in pairs:
            trk = self.tracks[ti]
            det = detections[di]
            trk.update(det["box"], det["raw_state"], det["feats"], frame_id)
            det["track_id"] = trk.id
            det["state"] = trk.state

        for i, det in enumerate(detections):
            if i not in used_d:
                trk = Track(det["box"], det["raw_state"], frame_id, det["feats"])
                self.tracks.append(trk)
                det["track_id"] = trk.id
                det["state"] = trk.state

        self.tracks = [t for t in self.tracks if t.is_alive]
        return detections

    def get_track(self, track_id):
        for t in self.tracks:
            if t.id == track_id:
                return t
        return None


def _iou_matrix(det_boxes, trk_boxes):
    if det_boxes.size == 0 or trk_boxes.size == 0:
        return np.zeros((det_boxes.shape[0], trk_boxes.shape[0]), dtype=np.float32)

    d_x1, d_y1, d_x2, d_y2 = det_boxes[:, 0], det_boxes[:, 1], det_boxes[:, 2], det_boxes[:, 3]
    t_x1, t_y1, t_x2, t_y2 = trk_boxes[:, 0], trk_boxes[:, 1], trk_boxes[:, 2], trk_boxes[:, 3]

    xA = np.maximum(d_x1[:, None], t_x1[None, :])
    yA = np.maximum(d_y1[:, None], t_y1[None, :])
    xB = np.minimum(d_x2[:, None], t_x2[None, :])
    yB = np.minimum(d_y2[:, None], t_y2[None, :])
    inter_w = np.maximum(0.0, xB - xA)
    inter_h = np.maximum(0.0, yB - yA)
    inter = inter_w * inter_h

    area_d = np.maximum(1.0, (d_x2 - d_x1)) * np.maximum(1.0, (d_y2 - d_y1))
    area_t = np.maximum(1.0, (t_x2 - t_x1)) * np.maximum(1.0, (t_y2 - t_y1))
    union = area_d[:, None] + area_t[None, :] - inter
    return inter / (union + 1e-5)


def should_alert(track):
    if track.alerted:
        return False, None
    if (
        track.state == PostureState.FALLEN
        and track.time_in_state >= Config.FALLEN_ALERT_FRAMES
    ):
        return True, "fallen"
    if (
        track.state == PostureState.FALLING
        and track.time_in_state >= Config.FALLING_ALERT_FRAMES
    ):
        return True, "falling"
    return False, None


def draw_state_overlay(image, tracks, x=10, y_top=70, line_h=22):
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, t in enumerate(tracks):
        color = STATE_COLORS.get(t.state.value, (140, 140, 140))
        y = y_top + i * line_h
        cv2.rectangle(image, (x, y - 14), (x + 18, y + 4), color, -1)
        text = f"ID {t.id:>2} | {t.state.value.upper():<9} | {t.time_in_state}f"
        if t.alerted:
            text += " [ALERT]"
        cv2.putText(image, text, (x + 24, y), font, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, text, (x + 24, y), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)