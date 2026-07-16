"""
ByteTrack + Hailo GStreamer Pipeline
-------------------------------------
hailo-rpi5-examples altyapisi uzerine ByteTrack entegrasyonu.
ByteTrack sonuclari Hailo'nun kendi overlay'ine verilir — ayri pencere acilmaz.

Kullanim (venv aktif olmali):
  source /home/poyraz/Desktop/hailo-rpi5-examples/venv_hailo_rpi_examples/bin/activate
  cd /home/poyraz/Desktop/hailo-rpi5-examples

  # Video ile:
  python /home/poyraz/ByteTrack/bytetrack_hailo_pipeline.py \
    --hef-path /home/poyraz/hailo-rpi5-examples/modelim_yeni.hef \
    --input /home/poyraz/hailo-rpi5-examples/ornek2.mp4 \
    --use-frame --show-fps

  # Kamera ile:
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

import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst
import hailo

from hailo_apps.hailo_app_python.core.gstreamer.gstreamer_app import app_callback_class
from hailo_apps.hailo_app_python.apps.detection_simple.detection_pipeline_simple import GStreamerDetectionApp

sys.path.insert(0, '/home/poyraz/ByteTrack/src')
from tracker.byte_tracker import BYTETracker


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


def app_callback(pad, info, user_data):
    user_data.increment()

    buffer = info.get_buffer()
    if buffer is None:
        return Gst.PadProbeReturn.OK

    # Frame boyutlarini caps'ten al (ilk frame'de)
    if user_data.frame_w is None:
        caps = pad.get_current_caps()
        if caps:
            s = caps.get_structure(0)
            user_data.frame_w = s.get_value("width")
            user_data.frame_h = s.get_value("height")

    W = user_data.frame_w or 640
    H = user_data.frame_h or 640

    # Hailo tespitlerini al
    roi        = hailo.get_roi_from_buffer(buffer)
    hailo_dets = roi.get_objects_typed(hailo.HAILO_DETECTION)

    dets = []
    for det in hailo_dets:
        bbox = det.get_bbox()
        conf = det.get_confidence()
        x1 = bbox.xmin() * W
        y1 = bbox.ymin() * H
        x2 = (bbox.xmin() + bbox.width())  * W
        y2 = (bbox.ymin() + bbox.height()) * H
        dets.append([x1, y1, x2, y2, conf])

    dets_np = (np.array(dets, dtype=np.float32)
               if dets else np.empty((0, 5), dtype=np.float32))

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

    # Mevcut Hailo tespitlerini temizle
    for det in hailo_dets:
        roi.remove_object(det)

    # ByteTrack sonuclarini Hailo overlay'e ekle (ID label olarak)
    for t in tracks:
        x1, y1, x2, y2 = t.tlbr
        elapsed = now - user_data.lock_start.get(t.track_id, now)
        locked  = elapsed >= user_data.lock_dur

        label = (f"ID:{t.track_id} KILITLENDI"
                 if locked else f"ID:{t.track_id}")

        # Normalize koordinatlar (0-1)
        xmin = max(0.0, x1 / W)
        ymin = max(0.0, y1 / H)
        w    = min(1.0 - xmin, (x2 - x1) / W)
        h    = min(1.0 - ymin, (y2 - y1) / H)

        new_bbox = hailo.HailoBBox(xmin, ymin, w, h)
        new_det  = hailo.HailoDetection(new_bbox, label, float(t.score))
        roi.add_object(new_det)

    # Terminal ciktisi (her 30 frame'de bir)
    if user_data.get_count() % 30 == 0:
        print(f"Frame:{user_data.get_count()}  Hedef:{len(tracks)}")
        for t in tracks:
            elapsed = now - user_data.lock_start.get(t.track_id, now)
            print(f"  ID:{t.track_id}  sure:{elapsed:.1f}s  score:{t.score:.2f}")

    return Gst.PadProbeReturn.OK


if __name__ == "__main__":
    project_root = Path("/home/poyraz/Desktop/hailo-rpi5-examples")
    env_file     = project_root / ".env"
    os.environ["HAILO_ENV_FILE"] = str(env_file)

    user_data = user_app_callback_class()
    app = GStreamerDetectionApp(app_callback, user_data)
    app.run()
