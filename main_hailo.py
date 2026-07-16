"""
UAV Lock Tracker — Hailo AI Kit Versiyonu
------------------------------------------
YOLOv8/v11 (.hef) + ByteTrack + Raspberry Pi Kamera veya USB kamera

Kullanim:
  python main_hailo.py                            # varsayilan (picamera2, 640x640 model)
  python main_hailo.py --camera 0                 # USB kamera
  python main_hailo.py --model src/models/modelim_yeni.hef
  python main_hailo.py --video videos/ornek2.mp4  # video dosyasi (test icin)

Tuslar:
  Q  -> cikis
  P  -> durdur / devam et
  S  -> o anki kareyi kaydet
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
from tracker.byte_tracker import BYTETracker, STrack


# ── Hailo ──────────────────────────────────────────────────────────────────
try:
    from hailo_platform import (
        HEF, VDevice, HailoStreamInterface,
        InferVStreams, ConfigureParams,
        InputVStreamParams, OutputVStreamParams,
        FormatType,
    )
    HAILO_AVAILABLE = True
except ImportError:
    HAILO_AVAILABLE = False
    print("[UYARI] hailo_platform bulunamadi. Hailo SDK kurulu oldugundan emin olun.")

# ── picamera2 (RPi kamera modulu) ──────────────────────────────────────────
try:
    from picamera2 import Picamera2
    PICAMERA_AVAILABLE = True
except ImportError:
    PICAMERA_AVAILABLE = False


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",        default="src/models/modelim_yeni.hef", help="Hailo .hef model dosyasi")
    p.add_argument("--video",        default="videos/ornek2.mp4",           help="Video dosyasi (test icin)")
    p.add_argument("--camera",       type=int, default=None,           help="USB kamera index (0, 1, ...)")
    p.add_argument("--use-picamera", action="store_true",              help="picamera2 kullan (RPi kamera modulu)")
    p.add_argument("--width",        type=int, default=1280,           help="Kamera genisligi")
    p.add_argument("--height",       type=int, default=720,            help="Kamera yuksekligi")
    p.add_argument("--imgsz",        type=int, default=640,            help="Hailo model giris boyutu")
    p.add_argument("--conf",         type=float, default=0.35,         help="Tespit guven esigi")
    p.add_argument("--lock",         type=float, default=4.0,          help="Kilit suresi (saniye)")
    p.add_argument("--config",       default="src/config/config.json", help="Config dosyasi")
    p.add_argument("--save",         action="store_true",              help="Cikis videosunu kaydet")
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


# ── Hailo inference motoru ─────────────────────────────────────────────────

class HailoDetector:
    """
    Hailo HEF modelini yukler ve YOLO tarzı NMS-sonrasi cikti uretir.

    Hailo Model Zoo'dan indirilen yolov8n/s HEF dosyalari genellikle su
    formatta cikti verir:
        shape: (1, num_detections, 6)
        format: [y1, x1, y2, x2, score, class_id]  (normalize 0-1)

    Eger modeliniz farkli format kullaniyorsa parse_output metodunu degistirin.
    """

    def __init__(self, hef_path, input_size=640):
        if not HAILO_AVAILABLE:
            raise RuntimeError("hailo_platform modulu bulunamadi.")
        if not os.path.exists(hef_path):
            raise FileNotFoundError(f"HEF dosyasi bulunamadi: {hef_path}")

        self.input_size = input_size
        self.hef        = HEF(hef_path)
        self.target     = VDevice()

        configure_params = ConfigureParams.create_from_hef(
            self.hef, interface=HailoStreamInterface.PCIe
        )
        self.network_groups = self.target.configure(self.hef, configure_params)
        self.network_group  = self.network_groups[0]

        self.input_params  = InputVStreamParams.make(
            self.network_group, format_type=FormatType.UINT8)
        self.output_params = OutputVStreamParams.make(
            self.network_group, format_type=FormatType.FLOAT32)

        self.in_name  = self.hef.get_input_vstream_infos()[0].name
        self.out_name = self.hef.get_output_vstream_infos()[0].name

        print(f"[OK] Hailo model yuklendi: {hef_path}")
        in_shape  = self.hef.get_input_vstream_infos()[0].shape
        out_shape = self.hef.get_output_vstream_infos()[0].shape
        print(f"     Giris : {self.in_name}  shape={in_shape}")
        print(f"     Cikti : {self.out_name}  shape={out_shape}")

    def preprocess(self, frame):
        resized = cv2.resize(frame, (self.input_size, self.input_size))
        rgb     = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return np.expand_dims(rgb, axis=0).astype(np.uint8)  # (1, H, W, 3)

    def infer(self, frame):
        """frame (BGR) -> detections (N, 5): [x1, y1, x2, y2, score]"""
        inp = self.preprocess(frame)
        with InferVStreams(self.network_group,
                           self.input_params,
                           self.output_params) as pipeline:
            results = pipeline.infer({self.in_name: inp})
        raw = results[self.out_name]
        return self.parse_output(raw, frame.shape)

    def parse_output(self, raw, frame_shape):
        """
        Hailo YOLO ciktisini [x1,y1,x2,y2,score] formatina donustur.
        raw shape: (1, num_det, 6)  ->  her satirda [y1, x1, y2, x2, score, class_id]
        Koordinatlar 0-1 araliginda normalize edilmistir.
        """
        H, W   = frame_shape[:2]
        data   = raw.squeeze(0)
        if data.ndim == 1:
            data = data.reshape(-1, 6)

        dets = []
        for row in data:
            if len(row) < 5:
                continue
            y1, x1, y2, x2, score = row[0], row[1], row[2], row[3], row[4]
            if score <= 0:
                continue
            # normalize koordinatlari piksele cevir
            if x2 <= 1.0:
                x1, x2 = x1 * W, x2 * W
                y1, y2 = y1 * H, y2 * H
            dets.append([x1, y1, x2, y2, float(score)])

        return np.array(dets, dtype=np.float32) if dets else np.empty((0, 5), dtype=np.float32)

    def close(self):
        try:
            self.target.__exit__(None, None, None)
        except Exception:
            pass


# ── Kamera yardimcilari ────────────────────────────────────────────────────

def open_picamera(width, height):
    cam = Picamera2()
    cfg = cam.create_preview_configuration(
        main={"size": (width, height), "format": "BGR888"}
    )
    cam.configure(cfg)
    cam.start()
    time.sleep(0.5)  # kameranin stabilize olmasi icin kisa bekleme
    return cam


# ── Ana dongu ───────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    cfg  = load_config(args.config)

    conf_thresh  = args.conf
    lock_dur     = args.lock
    grace        = cfg.get("lock",    {}).get("grace_period_seconds", 2.0)
    track_thresh = cfg.get("tracker", {}).get("track_thresh",          0.4)
    track_buffer = cfg.get("tracker", {}).get("track_buffer",          60)
    match_thresh = cfg.get("tracker", {}).get("match_thresh",          0.8)

    # --- Hailo Detector ---
    detector = HailoDetector(args.model, input_size=args.imgsz)

    # --- ByteTracker ---
    tracker_args = SimpleNamespace(
        track_thresh=track_thresh,
        track_buffer=track_buffer,
        match_thresh=match_thresh,
        mot20=False,
    )
    tracker = BYTETracker(tracker_args, frame_rate=30)

    # --- Kaynak sec ---
    use_picam = False
    picam     = None
    cap       = None

    if args.use_picamera:
        if not PICAMERA_AVAILABLE:
            print("[HATA] picamera2 kurulu degil: sudo apt install python3-picamera2")
            sys.exit(1)
        picam     = open_picamera(args.width, args.height)
        use_picam = True
        W, H      = args.width, args.height
        fps_src   = 30.0
        src_label = "RPi Kamera"
        print(f"[OK] picamera2: {W}x{H}")

    elif args.camera is not None:
        cap       = cv2.VideoCapture(args.camera)
        src_label = f"USB Kamera {args.camera}"
        if not cap.isOpened():
            print(f"[HATA] Kamera acilamadi: {src_label}")
            sys.exit(1)
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[OK] {src_label}  |  {W}x{H} @ {fps_src:.1f} fps")

    else:
        if not os.path.exists(args.video):
            print(f"[HATA] Video bulunamadi: {args.video}")
            sys.exit(1)
        cap       = cv2.VideoCapture(args.video)
        src_label = args.video
        if not cap.isOpened():
            print(f"[HATA] Video acilamadi: {src_label}")
            sys.exit(1)
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[OK] {src_label}  |  {W}x{H} @ {fps_src:.1f} fps")

    writer = None
    if args.save:
        writer = cv2.VideoWriter("output_tracked.mp4",
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (W, H))
        print("[OK] Kayit: output_tracked.mp4")

    # --- Durum degiskenleri ---
    lock_start     = {}
    lock_last_seen = {}
    online_targets = []
    frame_idx      = 0
    paused         = False
    fps_disp       = 0.0
    t_fps          = time.time()
    cnt_fps        = 0
    last_frame     = None

    print("[BASLADI] Q=cikis  P=dur/devam  S=ekran goruntüsu")

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if frame_idx > 0 and cv2.getWindowProperty("UAV Lock Tracker", cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord('p'):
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

        # Frame oku
        if use_picam:
            frame = picam.capture_array()
            ret   = frame is not None
        else:
            ret, frame = cap.read()

        if not ret or frame is None:
            print("[BITTI] Kaynak sona erdi.")
            break

        frame_idx += 1
        last_frame  = frame.copy()

        # Hailo inference + confidence filtresi
        dets = detector.infer(frame)
        if len(dets) > 0:
            dets = dets[dets[:, 4] >= conf_thresh]

        online_targets = tracker.update(dets)

        now         = time.time()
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

    # Temizlik
    if use_picam and picam:
        picam.stop()
    if cap:
        cap.release()
    if writer:
        writer.release()
    detector.close()
    cv2.destroyAllWindows()
    print(f"[BITTI] Toplam {frame_idx} frame islendi.")


if __name__ == "__main__":
    main()
