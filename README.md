# SENTINEL — Real-Time Deepfake & Face-Swap Detection System

ระบบตรวจจับ **Real-time Face Swap / DeepLiveCam** บน PC แบบ Multi-Layer Forensic Pipeline รองรับทั้ง **Webcam / Virtual Camera (DeepLiveCam, OBS)**, **Screen Region Capture (จับภาพหน้าจอ Zoom / Google Meet / TikTok / YouTube แบบสด)** และ **Video File Analyzer**

---

## สถาปัตยกรรม 4 ชั้น (Multi-Layer Forensic Architecture)

```
[Webcam / Virtual Cam / Live Screen / Video File]  (Thread 1: Latest-Frame Queue)
                     │
                     ▼
     [Face Tracker: OpenCV YuNet ONNX + 5pt Landmarks + Head Pose + Quality Gate]
                     │
     ┌───────────────┼───────────────────┬────────────────────┐
     ▼               ▼                   ▼                    ▼
[1. Spatial AI]  [2. Temporal Flow]  [3. Frequency/Noise] [4. Active Stress Challenge]
SigLIP2 / ViT    Optical Flow Slip   SRM Noise-Floor Gap  Screen Light Reflection Test
Dual-Crop CUDA   Texture Flicker     2D FFT + 8x8 DCT     Profile Head-Turn Stress
(or ONNX CUDA)   LAB Color Drift     Mask Seam Gradient   Hand-Occlusion Stress
     └───────────────┴───────────────────┴────────────────────┘
                     │
                     ▼
         [Temporal Score Fusion (16-24 Frames EMA + Multi-Modal Consensus + Quality Gate)]
                     │
                     ▼
         [PySide6 SOC Monitoring Dashboard + Evidence Export (JSON/CSV/Snapshot)]
```

### ทำไมระบบนี้จึงตรวจจับ DeepLiveCam (`inswapper_128` + Poisson Blending + GFPGAN) ได้จริง?
1. **Spatial AI Detector (`sentinel/detectors/spatial.py`)**: ใช้โมเดล Foundation Vision-Language ที่ fine-tune สำหรับ Deepfake (`prithivMLmods/Deepfake-Detect-Siglip2` เป็นค่าเริ่มต้น และสลับโมเดล/ใช้ ONNX Runtime ได้) วิเคราะห์แบบ **Dual-Crop** (ใบหน้าชิด + กรอบกว้างรวมรอยต่อขอบหน้า) บน CUDA FP16
2. **Temporal Consistency (`sentinel/detectors/temporal.py`)**: จับจุดอ่อนของการทำ Face Swap เฟรมต่อเฟรม — วัด *Inner-vs-Outer High-Frequency Texture Flicker*, *Dense Optical Flow Slip* ระหว่างหน้ากากกับศีรษะ, *LAB Color-Blending Drift* และ *Mask Snap Micro-Glitches*
3. **Frequency & Noise-Floor Forensics (`sentinel/detectors/frequency.py`)**: จับร่องรอยการ Upscale จาก 128×128 และ GFPGAN — วัดความต่อเนื่องของ Camera Sensor Noise (SRM High-Pass) ระหว่างใบหน้าชั้นในกับวงแหวนผิว/คอชั้นนอก, 2D FFT Radial Spectrum, 8×8 DCT และ Chromatic Gradient ตามแนวขอบหน้ากาก
4. **Active Stress Challenge (`sentinel/detectors/liveness.py`)**: ไม่ใช่แค่เช็กกะพริบตา แต่ท้าพิสูจน์ด้วย **Screen-Light Photometric Reflection** (ยิงแสงสี Cyan/Magenta/Amber จากจอแล้ววัดการสะท้อนบนผิวหน้าเทียบกับคอด้านนอก), **Profile Head-Turn Stress**, และ **Hand-Occlusion Stress**
5. **Uncertainty / Quality Gate (`sentinel/fusion.py`)**: หากใบหน้าเล็กเกินไป มืดเกินไป หรือเบลอจัด ระบบจะแสดง `INSUFFICIENT EVIDENCE` แทนการแจ้งเตือนผิดพลาด (False Positive)

---

## วิธีรันใช้งาน

### 1. เปิดโปรแกรม Dashboard หลัก
ดับเบิลคลิกไฟล์ `launch_sentinel.bat` หรือรันใน PowerShell:
```powershell
C:\Users\user\sentinel_deepfake\launch_sentinel.bat
```
*(สภาพแวดล้อม Python `D:\sentinel_venv` และแคชโมเดล `D:\sentinel_cache` ถูกติดตั้งบนไดรฟ์ D: เพื่อไม่ให้กินพื้นที่ไดรฟ์ C:)*

### 2. โหมดการใช้งานบน Dashboard
* **Webcam / Virtual Cam:** เลือกกล้องจริง หรือเลือก `OBS Virtual Camera` / `Deep-Live-Cam` แล้วกด **START MONITOR** (ระบบแจ้ง Advisory เมื่อตรวจพบไดรเวอร์ Virtual Camera)
* **Screen Region (Zoom / Google Meet / TikTok / YouTube):** เลือก `Screen Region (Zoom/Meet)` → กด **Select Screen Box** ลากครอบหน้าต่างวิดีโอคอล → กด **START MONITOR** เพื่อจับภาพและวิเคราะห์สดทันที
* **Video File (.mp4):** เลือกไฟล์คลิป Real / DeepLiveCam เพื่อทดสอบซ้ำและเปรียบเทียบผล
* **Active Stress Tests:** กด **Screen Light Test (4.5s)**, **Head-Turn Stress**, หรือ **Hand-Occlusion Test** ขณะกำลัง Monitor
* **Export Report:** ส่งออกหลักฐาน `forensic_report.json`, `timeline.csv`, และภาพ `latest_snapshot.jpg` ลงในโฟลเดอร์ `reports/`

---

## Workflow ขั้นสูง (Phase 4–7: Custom DeepLiveCam Fine-Tuning + ONNX + Benchmark)

### 1. เก็บชุดข้อมูล Real vs DeepLiveCam (แยกตาม Subject/Session)
สามารถกด **Rec REAL / Rec FAKE** บนหน้าจอ Dashboard หรือรันผ่าน CLI:
```powershell
# เก็บหน้าจริง
.\.venv\Scripts\python.exe tools\record_dataset.py --label real --subject person01 --generator webcam_real --camera 0 --seconds 20

# เก็บหน้าผ่าน DeepLiveCam Virtual Camera
.\.venv\Scripts\python.exe tools\record_dataset.py --label fake --subject person01 --generator deeplivecam_gfpgan --camera 1 --seconds 20
```

### 2. Fine-Tune เฉพาะทางด้วย LayerNorm + Head PEFT (ป้องกัน Frame Leakage)
```powershell
D:\sentinel_venv\Scripts\python.exe tools\train_finetune.py --data-dir data\custom_live --epochs 5 --batch-size 16
```
*(หมายเหตุ: ค่าเริ่มต้นใช้ `onnxruntime-directml` เร่งความเร็วบนการ์ดจอ RTX 3050 สำหรับ Real-time Inference; หากต้องการเร่งการ Train ด้วย PyTorch CUDA เต็มรูปแบบ สามารถอัปเกรดเพิ่มได้ด้วย `D:\sentinel_venv\Scripts\python.exe -m pip install --no-cache-dir --force-reinstall torch --index-url https://download.pytorch.org/whl/cu130`)*

### 3. Export เป็น ONNX Runtime (CUDA / CPU)
```powershell
.\.venv\Scripts\python.exe tools\export_onnx.py --model-dir models\sentinel_finetuned --output models\sentinel_spatial_custom.onnx
```
*(เมื่อมีไฟล์ `models\sentinel_spatial_custom.onnx` ระบบ Sentinel จะโหลดใช้งาน ONNX Runtime อัตโนมัติ)*

### 4. ประเมินผล Precision / Recall / FPR / ROC-AUC / Latency
นำคลิปทดสอบใส่ไว้ใน `test_videos\real\*.mp4` และ `test_videos\fake\*.mp4` แล้วรัน:
```powershell
.\.venv\Scripts\python.exe tools\evaluate.py --test-dir test_videos
```
