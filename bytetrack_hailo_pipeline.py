"""
ByteTrack + Hailo GStreamer Pipeline — Tek Pencere
----------------------------------------------------
Tek OpenCV penceresinde:
  - Yesil kutu  : Hailo modeli tespiti
  - Lacivert kutu: ByteTrack takip sonucu (ID + kilit sayaci)

Kullanim:
  source /home/poyraz/Desktop/hailo-rpi5-examples/venv_hailo_rpi_examples/bin/activate
  cd /home/poyraz/Desktop/hailo-rpi5-examples

  python /home/poyraz/ByteTrack/bytetrack_hailo_pipeline.py \
    --hef-path /home/poyraz/hailo-rpi5-examples/modelim_yeni.hef \
    --input /home/poyraz/hailo-rpi5-examples/ornek2.mp4 \
    --use-frame --show-fps

  python /home/poyraz/ByteTrack/bytetrack_hailo_pipeline.py \
    --hef-path /home/poyraz/hailo-rpi5-examples/modelim_yeni.hef \
    --input /dev/video0 \
    --use-frame --show-fps
"""

import os
import sys
import time
import numpy as np
from pathlib import Path
from types import SimpleNamespace

# RPi 5'te numpy/OpenCV'nin tum cekirdekleri kilitlemesini engelle
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import hailo
import cv2
cv2.setNumThreads(2)

from hailo_apps.hailo_app_python.core.gstreamer.gstreamer_app import app_callback_class
from hailo_apps.hailo_app_python.apps.detection_simple.detection_pipeline_simple import GStreamerDetectionApp

sys.path.insert(0, '/home/poyraz/ByteTrack/src')
from tracker.byte_tracker import BYTETracker

GREEN  = (0, 255, 0)    # Hailo model kutusu (yesil)
NAVY   = (128, 0, 0)    # ByteTrack kutusu (lacivert, BGR)
LOCKED = (0, 0, 255)    # Kilitlendi (kirmizi)


class SingleWindowDetectionApp(GStreamerDetectionApp):
    """GStreamer penceresini kapatir; sadece bizim cv2 penceremiz acilir."""
    def get_pipeline_string(self):
        s = super().get_pipeline_string()
        return s.replace("autovideosink", "fakesink")


class user_app_callback_class(app_callback_class):
    def __init__(self):
        super().__init__()
        tracker_args = SimpleNamespace(
            track_thresh=0.4,
            track_buffer=60,
            match_thresh=0.8,
            mot20=False,
        )
        self.tracker        = BYTETracker(tracker_args, frame_rate=30)
        self.lock_start     = {}
        self.lock_last_seen = {}
        self.lock_dur       = 4.0
        self.grace          = 2.0
        self.frame_w        = None
        self.frame_h        = None
        self.pending_frame   = None
        self.window_created  = False
        self.display_pending = False
        self.display_skip    = 3   # her 3 frame'de 1 goster
        self.fps             = 0.0
        self._fps_count      = 0
        self._fps_t          = time.time()


def _show_frame(user_data):
    """GLib main loop'unda cagrilir — thread-safe cv2.imshow"""
    frame = user_data.pending_frame
    if frame is not None:
        if not user_data.window_created:
            cv2.namedWindow("UAV Tracker", cv2.WINDOW_NORMAL)
            cv2.setWindowProperty("UAV Tracker", cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN)
            user_data.window_created = True
        cv2.imshow("UAV Tracker", frame)
        cv2.waitKey(1)
        user_data.pending_frame = None
        user_data.display_pending = False
    return False


def app_callback(pad, info, user_data):
    user_data.increment()

    buffer = info.get_buffer()
    if buffer is None:
        return Gst.PadProbeReturn.OK

    # Frame boyutlarini al (ilk frame'de)
    if user_data.frame_w is None:
        caps = pad.get_current_caps()
        if caps:
            s = caps.get_structure(0)
            user_data.frame_w = s.get_value("width")
            user_data.frame_h = s.get_value("height")

    W = user_data.frame_w or 640
    H = user_data.frame_h or 640

    roi        = hailo.get_roi_from_buffer(buffer)
    hailo_dets = roi.get_objects_typed(hailo.HAILO_DETECTION)

    # Hailo tespitlerini sakla
    raw_dets = []
    for det in hailo_dets:
        bbox = det.get_bbox()
        conf = det.get_confidence()
        lbl  = det.get_label()
        x1 = bbox.xmin() * W
        y1 = bbox.ymin() * H
        x2 = (bbox.xmin() + bbox.width())  * W
        y2 = (bbox.ymin() + bbox.height()) * H
        raw_dets.append((x1, y1, x2, y2, conf, lbl))

    dets_np = (np.array([[d[0], d[1], d[2], d[3], d[4]] for d in raw_dets], dtype=np.float32)
               if raw_dets else np.empty((0, 5), dtype=np.float32))

    # ByteTrack guncelle
    tracks = user_data.tracker.update(dets_np)

    # Kilit zamanlayicisi
    now         = time.time()
    current_ids = set()
    for t in tracks:
        tid = t.track_id
        current_ids.add(tid)
        user_data.lock_last_seen[tid] = now
        if tid not in user_data.lock_start:
            user_data.lock_start[tid] = now

    for tid in list(user_data.lock_start):
        if (tid not in current_ids
                and now - user_data.lock_last_seen.get(tid, now) > user_data.grace):
            del user_data.lock_start[tid]
            user_data.lock_last_seen.pop(tid, None)

    # FPS hesapla
    user_data._fps_count += 1
    _now = time.time()
    if _now - user_data._fps_t >= 0.5:
        user_data.fps = user_data._fps_count / (_now - user_data._fps_t)
        user_data._fps_count = 0
        user_data._fps_t = _now

    # Frame'i buffer'dan oku (her display_skip frame'de bir)
    if user_data.get_count() % user_data.display_skip != 0:
        return Gst.PadProbeReturn.OK

    success, map_info = buffer.map(Gst.MapFlags.READ)
    if success:
        try:
            frame = np.frombuffer(map_info.data, dtype=np.uint8).reshape(H, W, 3).copy()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            # 1) Yesil kutular: Hailo model tespitleri
            for (x1, y1, x2, y2, conf, lbl) in raw_dets:
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
                model_lbl = f"{lbl} {conf:.0%}"
                cv2.putText(frame, model_lbl, (x1, max(12, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1, cv2.LINE_AA)

            # 2) Lacivert kutular: ByteTrack takip sonuclari
            for t in tracks:
                tid     = t.track_id
                x1, y1, x2, y2 = map(int, t.tlbr)
                elapsed = now - user_data.lock_start.get(tid, now)
                locked  = elapsed >= user_data.lock_dur
                color   = LOCKED if locked else NAVY
                thick   = 3 if locked else 2

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)

                label = (f"ID:{tid} KILITLENDI"
                         if locked else f"ID:{tid} {elapsed:.1f}s")
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cy1 = max(0, y1 - th - 8)
                cv2.rectangle(frame, (x1, cy1), (x1 + tw + 4, y1), color, -1)
                cv2.putText(frame, label, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255), 2, cv2.LINE_AA)

                if locked:
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    cv2.drawMarker(frame, (cx, cy), LOCKED,
                                   cv2.MARKER_CROSS, 24, 2)

            # Bilgi satiri
            info_txt = (f"FPS:{user_data.fps:.1f}  Tespit:{len(raw_dets)}  "
                        f"Takip:{len(tracks)}  Frame:{user_data.get_count()}")
            cv2.putText(frame, info_txt, (8, H - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (200, 200, 200), 1, cv2.LINE_AA)

            # Onceki frame henuz gosterilmediyse sadece guncelle, yeni kuyruk ekleme
            user_data.pending_frame = frame
            if not user_data.display_pending:
                user_data.display_pending = True
                GLib.idle_add(_show_frame, user_data)

        finally:
            buffer.unmap(map_info)

    return Gst.PadProbeReturn.OK


if __name__ == "__main__":
    project_root = Path("/home/poyraz/Desktop/hailo-rpi5-examples")
    env_file     = project_root / ".env"
    os.environ["HAILO_ENV_FILE"] = str(env_file)

    user_data = user_app_callback_class()
    app = SingleWindowDetectionApp(app_callback, user_data)
    app.run()
    cv2.destroyAllWindows()
