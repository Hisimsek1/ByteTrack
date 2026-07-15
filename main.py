"""
UAV Lock Tracker
----------------
YOLOv8s + ByteTrack ile hedef tespiti ve 4 saniyelik kilit sayaci.

Kullanim:
  python main.py --video video.mp4 --model model.pt
  python main.py --video video.mp4 --model model.pt --skip 2   # her 2 frame'de 1 YOLO
  python main.py --camera 0 --model model.pt

Tuslar:
  q  -> cikis
  p  -> durdur / devam et
  s  -> o anki kareyi kaydet (frame_XXXX.jpg)
"""

import sys
import os
import cv2
import json
import time
import argparse
import numpy as np
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from tracker.byte_tracker import BYTETracker


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video",  default="videos/video.mp4",    help="Video dosyasi yolu")
    p.add_argument("--camera", type=int, default=None, help="Kamera indexi")
    p.add_argument("--model",  default="src/models/best.pt", help="YOLOv8s .pt model yolu")
    p.add_argument("--conf",   type=float, default=None, help="Tespit güven esigi")
    p.add_argument("--lock",   type=float, default=None, help="Kilit süresi (saniye)")
    p.add_argument("--buffer", type=int,   default=None, help="ByteTrack track_buffer (frame)")
    p.add_argument("--skip",   type=int,   default=1,    help="Her N frame'de bir YOLO calistir (varsayilan 1=hepsi)")
    p.add_argument("--config", default="src/config/config.json", help="Config dosyasi")
    p.add_argument("--save",   action="store_true", help="Cikis videosunu kaydet")
    return p.parse_args()


def load_config(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def id_color(tid):
    np.random.seed(int(tid) * 31 + 7)
    return tuple(int(c) for c in np.random.randint(60, 255, 3))


def draw_track(frame, track, elapsed, lock_dur, locked):
    x1, y1, x2, y2 = map(int, track.tlbr)
    color = (0, 0, 255) if locked else id_color(track.track_id)
    thick = 3 if locked else 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)

    label = f"ID:{track.track_id}  KILITLENDI" if locked else f"ID:{track.track_id}  {elapsed:.1f}/{lock_dur:.0f}s"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    if locked:
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.drawMarker(frame, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)


def main():
    args = parse_args()
    cfg  = load_config(args.config)

    conf_thresh  = args.conf   or cfg.get("detection", {}).get("conf_threshold", 0.35)
    iou_thresh   =              cfg.get("detection", {}).get("iou_threshold",   0.45)
    lock_dur     = args.lock   or cfg.get("lock", {}).get("duration_seconds",   4.0)
    grace        =              cfg.get("lock", {}).get("grace_period_seconds", 2.0)
    track_thresh =              cfg.get("tracker", {}).get("track_thresh",      0.4)
    track_buffer = args.buffer or cfg.get("tracker", {}).get("track_buffer",    60)
    match_thresh =              cfg.get("tracker", {}).get("match_thresh",      0.8)
    skip         = max(1, args.skip)

    from ultralytics import YOLO
    if not os.path.exists(args.model):
        print(f"[HATA] Model bulunamadi: {args.model}")
        sys.exit(1)
    model = YOLO(args.model)
    print(f"[OK] Model yüklendi: {args.model}")

    tracker_args = SimpleNamespace(
        track_thresh=track_thresh,
        track_buffer=track_buffer,
        match_thresh=match_thresh,
        mot20=False,
    )
    tracker = BYTETracker(tracker_args, frame_rate=30)

    if args.camera is not None:
        cap = cv2.VideoCapture(args.camera)
        src_label = f"Kamera {args.camera}"
        is_camera = True
    else:
        if not os.path.exists(args.video):
            print(f"[HATA] Video bulunamadi: {args.video}")
            sys.exit(1)
        cap = cv2.VideoCapture(args.video)
        src_label = args.video
        is_camera = False

    if not cap.isOpened():
        print(f"[HATA] Açilamadi: {src_label}")
        sys.exit(1)

    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_ms = 1000.0 / fps_src          # videonun hedef ms/frame suresi

    print(f"[OK] {src_label}  |  {W}x{H} @ {fps_src:.1f} fps")
    print(f"     conf={conf_thresh}  lock={lock_dur}s  buffer={track_buffer}  skip={skip}")

    writer = None
    if args.save:
        out_path = "output_tracked.mp4"
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (W, H))
        print(f"[OK] Kayit: {out_path}")

    lock_start     = {}
    lock_last_seen = {}
    online_targets = []
    frame_idx      = 0
    paused         = False
    pause_start    = 0.0
    total_paused   = 0.0
    fps_disp       = 0.0
    t_fps          = time.time()
    cnt_fps        = 0
    t_video_start  = time.time()
    last_frame     = None

    from tracker.byte_tracker import STrack

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if frame_idx > 0 and cv2.getWindowProperty("UAV Lock Tracker", cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord('p'):
            if not paused:
                pause_start = time.time()
            else:
                total_paused += time.time() - pause_start
            paused = not paused
        if key == ord('s') and last_frame is not None:
            fname = f"frame_{frame_idx:05d}.jpg"
            cv2.imwrite(fname, last_frame)
            print(f"[KAYDEDILDI] {fname}")

        if paused:
            if last_frame is not None:
                cv2.imshow("UAV Lock Tracker", last_frame)
            time.sleep(0.03)
            continue

        if not is_camera:
            # Duvar saatine göre hangi frame'de olmamız gerektiğini hesapla
            elapsed_real = time.time() - t_video_start - total_paused
            target_frame = int(elapsed_real * fps_src)

            # Geride kaldıysak (YOLO yavaş) ileri atla
            if target_frame > frame_idx + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                frame_idx = target_frame

        ret, frame = cap.read()
        if not ret:
            print("[BITTI] Video sona erdi.")
            break
        frame_idx += 1
        last_frame = frame.copy()

        # YOLO sadece her `skip` frame'de bir
        if frame_idx % skip == 0:
            results = model(frame, conf=conf_thresh, iou=iou_thresh, verbose=False)[0]
            if results.boxes is not None and len(results.boxes):
                boxes  = results.boxes.xyxy.cpu().numpy()
                scores = results.boxes.conf.cpu().numpy()
                dets   = np.hstack([boxes, scores[:, None]]).astype(np.float32)
            else:
                dets = np.empty((0, 5), dtype=np.float32)
            online_targets = tracker.update(dets)
        else:
            STrack.multi_predict(tracker.tracked_stracks)

        now = time.time()
        current_ids = set()

        for track in online_targets:
            tid = track.track_id
            current_ids.add(tid)
            lock_last_seen[tid] = now
            if tid not in lock_start:
                lock_start[tid] = now
            elapsed = now - lock_start[tid]
            draw_track(frame, track, elapsed, lock_dur, elapsed >= lock_dur)

        for tid in list(lock_start.keys()):
            if tid not in current_ids and now - lock_last_seen.get(tid, now) > grace:
                del lock_start[tid]
                lock_last_seen.pop(tid, None)

        cnt_fps += 1
        if now - t_fps >= 0.5:
            fps_disp = cnt_fps / (now - t_fps)
            cnt_fps  = 0
            t_fps    = now

        info = f"FPS:{fps_disp:.1f}  Frame:{frame_idx}  Hedef:{len(online_targets)}  [P]dur [Q]cik"
        cv2.putText(frame, info, (8, H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imshow("UAV Lock Tracker", frame)
        if writer:
            writer.write(frame)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"[BITTI] Toplam {frame_idx} frame islendi.")


if __name__ == "__main__":
    main()
