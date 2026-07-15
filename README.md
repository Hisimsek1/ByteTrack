# UAV Lock Tracker

YOLOv8s + ByteTrack algoritması ile gerçek zamanlı hedef tespiti ve 4 saniyelik kilit sayacı.  
GPU'lu PC, GPU'suz PC ve Raspberry Pi 5 + Hailo AI Kit üzerinde çalışır.

---

## Nasıl Çalışır

- YOLOv8s modeli her frame'de hedefi tespit eder
- ByteTrack algoritması Kalman filtresi ile hedefi takip eder — model 1-2 frame hedefi kaçırsa bile aynı ID korunur, kilit sayacı sıfırlanmaz
- Hedef 4 saniye boyunca kesintisiz takip edilince **KİLİTLENDİ** yazısı çıkar ve kutu kırmızıya döner

---

## PC'de Çalıştırma

### Gereksinimler
- Python 3.8+
- GPU varsa otomatik kullanılır, gerekmez

### Kurulum

```bash
pip install -r requirements.txt
```

### Çalıştırma

```bash
python main.py
```

Varsayılan olarak `videos/video.mp4` videosunu ve `src/models/best.pt` modelini kullanır.

### Seçenekler

```bash
# Farklı video veya model
python main.py --video baska_video.mp4 --model baska_model.pt

# GPU yoksa ve video atlıyorsa (her 3 frame'de 1 tespit)
python main.py --skip 3

# Kamera ile
python main.py --camera 0

# Çıkışı video olarak kaydet
python main.py --save

# Güven eşiği ve kilit süresi ayarla
python main.py --conf 0.4 --lock 4.0
```

### Tuşlar

| Tuş | Fonksiyon |
|---|---|
| `Q` | Çıkış |
| `P` | Durdur / Devam et |
| `S` | O anki kareyi kaydet |
| X butonu | Pencereyi kapat |

---

## Raspberry Pi 5 + Hailo AI Kit'te Çalıştırma

### Gereksinimler
- Raspberry Pi 5
- Hailo AI Kit (M.2 veya HAT+)
- HailoRT 4.23.0+
- Python 3.8+

### Adım 1 — Modeli .hef Formatına Dönüştür

Hailo AI Kit `.pt` modelini değil `.hef` modelini çalıştırır. Dönüşüm için Hailo Model Zoo kullanılır:

```bash
# Hailo Model Zoo kurulumu (PC'de yapılır)
pip install hailo-model-zoo

# YOLOv8s modelini dönüştür
hailomz compile yolov8s --ckpt src/models/best.pt --hw-arch hailo8l
```

Çıkan `best.hef` dosyasını `src/models/` klasörüne koy.

### Adım 2 — Raspberry Pi'ye Kopyala

Klasörün tamamını Raspberry Pi'ye kopyala:

```bash
scp -r YOLOv11-Hailo-Tracker pi@raspberrypi.local:/home/pi/
```

### Adım 3 — Bağımlılıkları Kur

```bash
pip install -r requirements.txt
# HailoRT Python paketi Hailo'nun sitesinden ayrıca kurulur
```

### Adım 4 — Çalıştır

Hazır video ile:
```bash
python main.py --video videos/video.mp4 --model src/models/best.hef
```

Raspberry Pi kamerası ile:
```bash
python main.py --camera 0 --model src/models/best.hef
```

---

## Klasör Yapısı

```
YOLOv11-Hailo-Tracker/
├── main.py                  ← ana çalıştırma dosyası
├── requirements.txt
├── src/
│   ├── config/
│   │   └── config.json      ← tracker ve kilit parametreleri
│   ├── models/
│   │   └── best.pt          ← YOLOv8s modeli
│   └── tracker/
│       ├── byte_tracker.py
│       ├── kalman_filter.py
│       ├── matching.py
│       └── basetrack.py
└── videos/
    └── video.mp4
```

---

## Parametreler (config.json)

```json
{
  "tracker": {
    "track_thresh": 0.4,      // bu eşiğin altındaki tespitler takibe alınmaz
    "track_buffer": 60,       // kaç frame kayıp kabul edilir (60 = 2 saniye @ 30fps)
    "match_thresh": 0.8       // track eşleştirme eşiği
  },
  "detection": {
    "conf_threshold": 0.35,   // YOLO güven eşiği
    "iou_threshold": 0.45
  },
  "lock": {
    "duration_seconds": 4.0,  // kilit için gereken süre
    "grace_period_seconds": 2.0  // bu süre kaybolursa sayaç sıfırlanır
  }
}
```
