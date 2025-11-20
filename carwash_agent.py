# carwash_agent_full.py
import os
import math
import time
import threading
import subprocess
import platform
import json
from datetime import datetime

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk

# YOLOv8
from ultralytics import YOLO

# OCR
try:
    import easyocr
    HAS_EASYOCR = True
except Exception:
    easyocr = None
    HAS_EASYOCR = False

try:
    import pytesseract
    HAS_PYTESS = True
except Exception:
    pytesseract = None
    HAS_PYTESS = False

# ---------------- CONFIG ----------------
MODEL_VEHICLES_PATH = "yolov8m.pt"                 # Modelo detección vehículos
MODEL_LPR_PATH = "yolov8n_license_plate.pt"       # Modelo detección placas (dentro del vehículo)

# Ajustes
CONF_VEHICLE = 0.35
CONF_PLATE = 0.25

DISPLAY_W, DISPLAY_H = 960, 540
LINE_POSITION_Y = int(DISPLAY_H * 0.45)  # línea virtual (puedes cambiar)

# IDs COCO que consideramos vehículo (estándar)
VEHICLE_COCO_IDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 4: "motorbike"}

# Archivo donde guardamos cámara seleccionada
CAM_SELECTED_FILE = "selected_camera.txt"

# ---------------- Helpers ----------------
def timestamp_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def timestamp_short():
    return datetime.now().strftime("%H:%M:%S")

def obtener_nombres_camaras_windows_powershell():
    """
    Intenta obtener nombres de dispositivos de video vía PowerShell/Get-CimInstance (Windows).
    Devuelve lista de strings con nombres (puede incluir otros dispositivos; filtramos luego).
    """
    if platform.system() != "Windows":
        return []
    try:
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_PnPEntity | Where-Object {$_.Name -match 'Camera|Webcam|Video|USB Video'}).Name"
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, encoding='utf-8', errors='ignore')
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        return lines
    except Exception:
        return []

def listar_camaras(max_test=8):
    """
    Devuelve lista de tuples (index, display_name).
    Primero intenta mapear nombres Windows detectados por PowerShell a índices probados por OpenCV.
    """
    names_win = obtener_nombres_camaras_windows_powershell()
    found = []
    wmi_idx = 0
    for i in range(max_test):
        # probar cada índice con DirectShow (Windows) para evitar detección de micrófonos
        try:
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if not cap or not cap.isOpened():
                try:
                    cap.release()
                except Exception:
                    pass
                continue
            ok, _ = cap.read()
            if ok:
                display_name = f"Cámara {i} – Desconocida"
                # si tenemos nombres de PowerShell asignar en orden aproximado
                if wmi_idx < len(names_win):
                    display_name = f"Cámara {i} – {names_win[wmi_idx]}"
                    wmi_idx += 1
                found.append((i, display_name))
            try:
                cap.release()
            except Exception:
                pass
        except Exception:
            # fallback si cv2 falla
            continue
    return found

# ---------------- Simple centroid tracker (no SORT) ----------------
class SimpleTracker:
    def __init__(self, max_lost=30, max_dist=60):
        """
        max_lost = TTL frames before forgetting an object
        max_dist = maximum distance to match centroids
        """
        self.next_id = 1
        self.tracks = {}  # id -> {'pos':(x,y), 'lost':int, 'counted':bool, 'last_plate':str}
        self.max_lost = max_lost
        self.max_dist = max_dist

    def update(self, detections_centroids):
        """
        detections_centroids: list of (x,y, bbox_info) where bbox_info can contain bbox coordinates, etc.
        Returns list of assigned tracks as dicts: {'id', 'pos', 'bbox'}
        """
        assigned = []
        # decrease lost counters
        for tid in list(self.tracks.keys()):
            self.tracks[tid]['lost'] += 1
            if self.tracks[tid]['lost'] > self.max_lost:
                del self.tracks[tid]

        # match detections to existing tracks by nearest centroid
        for cx, cy, bbox in detections_centroids:
            best_id = None
            best_dist = None
            for tid, info in self.tracks.items():
                tx, ty = info['pos']
                dist = math.hypot(cx - tx, cy - ty)
                if dist <= self.max_dist and (best_dist is None or dist < best_dist):
                    best_dist = dist
                    best_id = tid
            if best_id is not None:
                # update track
                self.tracks[best_id]['pos'] = (cx, cy)
                self.tracks[best_id]['lost'] = 0
                assigned.append({'id': best_id, 'pos': (cx, cy), 'bbox': bbox})
            else:
                # new track
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {'pos': (cx, cy), 'lost': 0, 'counted': False, 'last_plate': None}
                assigned.append({'id': tid, 'pos': (cx, cy), 'bbox': bbox})
        return assigned

    def mark_counted(self, tid):
        if tid in self.tracks:
            self.tracks[tid]['counted'] = True

    def is_counted(self, tid):
        return self.tracks.get(tid, {}).get('counted', False)

    def set_last_plate(self, tid, plate):
        if tid in self.tracks:
            self.tracks[tid]['last_plate'] = plate

    def get_last_plate(self, tid):
        return self.tracks.get(tid, {}).get('last_plate', None)

# ---------------- Agent ----------------
class CarWashAgent:
    def __init__(self, ui_callback):
        self.ui_callback = ui_callback

        # models (loaded lazily)
        self.vehicle_model = None
        self.lpr_model = None

        # tracker
        self.tracker = SimpleTracker(max_lost=40, max_dist=70)

        # runtime
        self.cap = None
        self.source = None
        self.running = False
        self.thread = None

        # stats
        self.counts = {"car":0, "motorcycle":0, "bus":0, "truck":0}
        self.history = []  # (timestamp, tipo, placa)
        self.seen_plates = set()

        # OCR reader
        self.easy_reader = None
        if HAS_EASYOCR:
            try:
                self.easy_reader = easyocr.Reader(['en'], gpu=False)
            except Exception:
                self.easy_reader = None

        # configure tesseract path automatically if possible (Windows default)
        if HAS_PYTESS:
            default_tess = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            if os.path.exists(default_tess):
                pytesseract.pytesseract.tesseract_cmd = default_tess

    def load_models(self):
        if self.vehicle_model is None:
            if not os.path.exists(MODEL_VEHICLES_PATH):
                messagebox.showwarning("Modelo faltante", f"No se encontró {MODEL_VEHICLES_PATH} en la carpeta.")
            try:
                self.vehicle_model = YOLO(MODEL_VEHICLES_PATH)
            except Exception as e:
                messagebox.showwarning("Error cargando modelo vehículos", str(e))
                self.vehicle_model = None

        if self.lpr_model is None and os.path.exists(MODEL_LPR_PATH):
            try:
                self.lpr_model = YOLO(MODEL_LPR_PATH)
            except Exception:
                self.lpr_model = None

    def start(self, source):
        """source: int index or video path"""
        if self.running:
            return
        self.load_models()
        self.source = source
        try:
            if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
                idx = int(source)
                self.cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            else:
                self.cap = cv2.VideoCapture(source)
        except Exception as e:
            raise RuntimeError(f"No se pudo abrir la fuente: {e}")

        if not self.cap or not self.cap.isOpened():
            raise RuntimeError("No se pudo abrir la cámara/archivo.")

        # reset stats/tracker
        self.tracker = SimpleTracker(max_lost=40, max_dist=70)
        self.counts = {"car":0, "motorcycle":0, "bus":0, "truck":0}
        self.history.clear()
        self.seen_plates.clear()

        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        try:
            if self.cap:
                self.cap.release()
        except Exception:
            pass
        self.cap = None

    def export_txt(self, path):
        # write unique lines only (tipo + placa)
        seen = set()
        with open(path, "w", encoding="utf-8") as f:
            for ts, tipo, placa in self.history:
                key = (tipo, placa)
                if key in seen:
                    continue
                seen.add(key)
                f.write(f"{ts} | {tipo} | {placa}\n")

    def ocr_plate(self, img):
        """Try EasyOCR first then pytesseract. Returns cleaned text or None."""
        text = None
        try:
            if self.easy_reader is not None:
                try:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                except Exception:
                    img_rgb = img
                res = self.easy_reader.readtext(img_rgb, detail=0)
                if isinstance(res, list) and len(res) > 0:
                    text = "".join(res)
        except Exception:
            text = None

        if not text and HAS_PYTESS:
            try:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                txt = pytesseract.image_to_string(th, config="--psm 7")
                text = txt
            except Exception:
                text = None

        if not text:
            return None
        # clean
        text = "".join([c for c in str(text).upper() if c.isalnum()])
        # reasonable length filter
        if 3 <= len(text) <= 12:
            return text
        return None

    def detect_plate_in_crop(self, crop):
        """Given a crop likely containing a vehicle, attempt to detect plate using lpr model (if present) then OCR."""
        # 1) If we have an LPR model, use it to find plate bbox inside crop
        if self.lpr_model is not None:
            try:
                lres = self.lpr_model(crop, verbose=False)[0]
                best = None
                best_conf = 0.0
                for b in lres.boxes.data.tolist():
                    px1, py1, px2, py2, pconf, pcl = b
                    if pconf < CONF_PLATE:
                        continue
                    if pconf > best_conf:
                        best_conf = pconf
                        best = (int(px1), int(py1), int(px2), int(py2))
                if best is not None:
                    x1, y1, x2, y2 = best
                    # crop plate region
                    h, w = crop.shape[:2]
                    # sanitize
                    x1 = max(0, min(w-1, x1)); x2 = max(0, min(w-1, x2))
                    y1 = max(0, min(h-1, y1)); y2 = max(0, min(h-1, y2))
                    if x2 > x1 and y2 > y1:
                        pr = crop[y1:y2, x1:x2]
                        plate_txt = self.ocr_plate(pr)
                        if plate_txt:
                            return plate_txt
            except Exception:
                pass
        # 2) fallback OCR on entire crop
        try:
            return self.ocr_plate(crop)
        except Exception:
            return None

    def _loop(self):
        while self.running and self.cap:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                break

            # Resize to consistent display size for predictability
            frame_disp = cv2.resize(frame, (DISPLAY_W, DISPLAY_H))

            detections = []
            if self.vehicle_model is not None:
                try:
                    res = self.vehicle_model(frame_disp)[0]
                    # boxes.data: [x1,y1,x2,y2,conf,cls]
                    for b in res.boxes.data.tolist():
                        x1, y1, x2, y2, conf, cls = b
                        if conf < CONF_VEHICLE:
                            continue
                        cls_i = int(cls)
                        if cls_i in VEHICLE_COCO_IDS:
                            detections.append((int(x1), int(y1), int(x2), int(y2), float(conf), int(cls_i)))
                except Exception:
                    detections = []

            # Build centroids list for tracker
            centroids = []
            for (x1, y1, x2, y2, conf, cls_i) in detections:
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                bbox = (x1, y1, x2, y2, cls_i, conf)
                centroids.append((cx, cy, bbox))

            assigned = self.tracker.update(centroids)

            # Process each track
            for t in assigned:
                tid = t['id']
                cx, cy = t['pos']
                x1, y1, x2, y2, cls_i, conf = t['bbox']
                tipo = VEHICLE_COCO_IDS.get(cls_i, "unknown")

                # Draw bbox on display (use bbox coords)
                cv2.rectangle(frame_disp, (x1, y1), (x2, y2), (0, 180, 0), 2)
                cv2.putText(frame_disp, f"{tipo} ID:{tid}", (x1, max(0, y1-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 0), 2)

                # Check crossing: if not counted and centroid crosses line (either direction)
                prev_pos = None
                # We can check lost/pos by reading from tracker.tracks internal
                # But we saved pos in tracker, so we can only detect crossing if we had previous frame pos.
                # For simplicity, check if not counted and cy is across the line and previous lost was small.
                if not self.tracker.is_counted(tid):
                    # decide crossing if center is near line and moving across from previous pos:
                    # We'll approximate: if cy within +-15 px of line, count it.
                    if (abs(cy - LINE_POSITION_Y) <= 12) or ( (self.tracker.tracks.get(tid,{}).get('pos', (0,0))[1] < LINE_POSITION_Y <= cy) or (self.tracker.tracks.get(tid,{}).get('pos', (0,0))[1] > LINE_POSITION_Y >= cy) ):
                        # Attempt to get plate
                        # Crop vehicle region from frame_disp
                        sx1 = max(0, x1); sy1 = max(0, y1); sx2 = min(DISPLAY_W-1, x2); sy2 = min(DISPLAY_H-1, y2)
                        crop = frame_disp[sy1:sy2, sx1:sx2]
                        plate_text = None
                        if crop is not None and crop.size > 0:
                            plate_text = self.detect_and_ocr_plate_safe(crop)

                        if not plate_text:
                            plate_text = "N/A"

                        # Register count and history (avoid counting same plate twice)
                        # If plate known and already seen -> avoid increment counts again
                        new_count = True
                        if plate_text != "N/A":
                            if plate_text in self.seen_plates:
                                new_count = False
                        if new_count:
                            # increment count for type
                            if tipo in self.counts:
                                self.counts[tipo] += 1
                            ts = timestamp_str()
                            self.history.append((ts, tipo, plate_text))
                            if plate_text != "N/A":
                                self.seen_plates.add(plate_text)
                        # mark track counted to avoid double count
                        self.tracker.mark_counted(tid)
                        # store plate in track
                        if plate_text and plate_text != "N/A":
                            self.tracker.set_last_plate(tid, plate_text)

                        # put text on frame
                        cv2.putText(frame_disp, f"PLACA:{plate_text}", (x1, y2 + 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2)

                else:
                    # If already counted, still show last known plate if exists
                    last_plate = self.tracker.get_last_plate(tid)
                    if last_plate:
                        cv2.putText(frame_disp, f"PLACA:{last_plate}", (x1, y2 + 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2)

            # Draw counting line
            cv2.line(frame_disp, (0, LINE_POSITION_Y), (DISPLAY_W, LINE_POSITION_Y), (255,255,0), 2)

            # Send frame + counters to UI
            try:
                frame_rgb = cv2.cvtColor(frame_disp, cv2.COLOR_BGR2RGB)
                counters_copy = dict(self.counts)
                self.ui_callback(frame_rgb, counters_copy)
            except Exception:
                pass

            time.sleep(0.01)

        # end loop
        self.stop()

    # small wrapper to attempt detection safely
    def detect_and_ocr_plate_safe(self, crop):
        try:
            return self.detect_plate_in_crop(crop)
        except Exception:
            return None

# ---------------- GUI App ----------------
class App:
    def __init__(self, root):
        self.root = root
        root.title("CarWash Agent - YOLOv8m + LPR + EasyOCR")
        root.geometry("1280x760")
        self.agent = CarWashAgent(self.ui_update)

        self.selected_source = None  # int or path
        self.selected_camera_name = None
        self.detect_enabled = tk.BooleanVar(value=True)

        self._build_ui()
        # if saved camera exists, load it
        self._load_saved_camera()

    def _build_ui(self):
        # video area
        self.video_label = tk.Label(self.root, bg="black")
        self.video_label.place(x=20, y=20, width=DISPLAY_W, height=DISPLAY_H)

        # buttons
        ttk.Button(self.root, text="Seleccionar Cámara", command=self.open_camera_selection).place(x=20, y=590)
        ttk.Button(self.root, text="Iniciar Cámara", command=self.start_camera).place(x=200, y=590)
        ttk.Button(self.root, text="Detener Cámara", command=self.stop_camera).place(x=340, y=590)
        ttk.Button(self.root, text="Cargar Video", command=self.load_video).place(x=480, y=590)
        ttk.Button(self.root, text="Exportar registro (.txt)", command=self.export_history).place(x=640, y=590)
        ttk.Checkbutton(self.root, text="Activar detección", variable=self.detect_enabled).place(x=860, y=590)
        ttk.Button(self.root, text="Mostrar Panel de control avanzado", command=self.open_stats_panel).place(x=980, y=590)
        ttk.Button(self.root, text="Salir", command=self.on_exit).place(x=1180, y=590)

        # info labels
        self.cam_label = tk.Label(self.root, text="Fuente: Ninguna", fg="white", bg="#111111")
        self.cam_label.place(x=20, y=560)
        self.counter_label = tk.Label(self.root, text="Autos: 0 | Motos: 0 | Buses:0 | Trucks:0",
                                      fg="lime", bg="#111111", font=("Consolas",12))
        self.counter_label.place(x=220, y=560)

        # log
        tk.Label(self.root, text="LOG", bg="#111111", fg="cyan", font=("Arial",12,"bold")).place(x=1030, y=20)
        self.log_box = scrolledtext.ScrolledText(self.root, width=30, height=30, bg="#0b0b0b", fg="#0f0", font=("Consolas",10))
        self.log_box.place(x=1030, y=50)
        self.log("Agente listo.")

    def log(self, msg):
        entry = f"[{timestamp_short()}] {msg}\n"
        self.log_box.insert(tk.END, entry)
        self.log_box.see(tk.END)

    def _load_saved_camera(self):
        if os.path.exists(CAM_SELECTED_FILE):
            try:
                with open(CAM_SELECTED_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                cam_id = data.get("id", None)
                cam_name = data.get("name", None)
                if cam_id is not None:
                    self.selected_source = cam_id
                    self.selected_camera_name = cam_name
                    self.cam_label.config(text=f"Fuente: {cam_name} (ID {cam_id})")
                    self.log(f"Cámara cargada desde archivo: {cam_name} (ID {cam_id})")
            except Exception:
                pass

    def open_camera_selection(self):
        cams = listar_camaras(max_test=8)
        if not cams:
            messagebox.showwarning("Cámaras", "No se detectaron cámaras")
            return
        win = tk.Toplevel(self.root)
        win.title("Seleccionar cámara")
        win.geometry("460x320")

        tk.Label(win, text="Seleccione una cámara (modelo mostrado si está disponible):").pack(pady=6)

        lb = tk.Listbox(win, font=("Consolas", 11), width=60, height=10)
        lb.pack(expand=True, fill="both", padx=10, pady=6)
        for idx, name in cams:
            lb.insert(tk.END, f"{idx} | {name}")

        def apply():
            sel = lb.curselection()
            if not sel:
                messagebox.showwarning("Aviso", "Selecciona una cámara.")
                return
            raw = lb.get(sel[0])
            cam_id = int(raw.split("|")[0].strip())
            cam_name = raw.split("|",1)[1].strip()
            self.selected_source = cam_id
            self.selected_camera_name = cam_name
            self.cam_label.config(text=f"Fuente: {cam_name} (ID {cam_id})")
            # save selection to file
            try:
                with open(CAM_SELECTED_FILE, "w", encoding="utf-8") as f:
                    json.dump({"id": cam_id, "name": cam_name}, f, ensure_ascii=False, indent=2)
                self.log(f"Cámara seleccionada y guardada: {cam_name} (ID {cam_id})")
            except Exception as e:
                self.log(f"Error guardando cámara: {e}")
            win.destroy()

        ttk.Button(win, text="Aceptar y Guardar", command=apply).pack(pady=8)

    def start_camera(self):
        if self.agent.running:
            self.log("El agente ya está corriendo.")
            return
        if self.selected_source is None:
            messagebox.showwarning("Fuente", "Selecciona una cámara o carga un video.")
            return
        try:
            self.agent.start(self.selected_source)
            self.log(f"Agent started on camera {self.selected_source}")
            # start UI frame updates (agent will call ui_update)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            self.log(f"ERROR iniciar: {e}")

    def stop_camera(self):
        if not self.agent.running:
            self.log("Agent no está corriendo.")
            return
        self.agent.stop()
        self.log("Agent detenido.")

    def load_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return
        self.selected_source = path
        self.cam_label.config(text=f"Fuente: {os.path.basename(path)}")
        self.log(f"Archivo seleccionado: {path}")

    def export_history(self):
        if not self.agent.history:
            messagebox.showinfo("Exportar", "No hay datos para exportar.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text files","*.txt")])
        if not path:
            return
        try:
            self.agent.export_txt(path)
            messagebox.showinfo("Exportar", f"Exportado a {path}")
            self.log(f"Historial exportado: {path}")
        except Exception as e:
            messagebox.showerror("Error exportar", str(e))
            self.log(f"ERROR exportar: {e}")

    def ui_update(self, frame_rgb, counters):
        # update UI from agent (called in agent loop)
        def _update():
            try:
                img = Image.fromarray(frame_rgb)
                imgtk = ImageTk.PhotoImage(img)
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
            except Exception:
                pass
            cars = counters.get("car", 0)
            motos = counters.get("motorcycle", 0)
            buses = counters.get("bus", 0)
            trucks = counters.get("truck", 0)
            self.counter_label.config(text=f"Autos: {cars} | Motos: {motos} | Buses: {buses} | Trucks: {trucks}")
        self.root.after(0, _update)

    def open_stats_panel(self):
        panel = tk.Toplevel(self.root)
        panel.title("Panel de Control Avanzado")
        panel.geometry("720x520")
        panel.configure(bg="#222")
        tk.Label(panel, text="ESTADÍSTICAS AVANZADAS", fg="cyan", bg="#222", font=("Arial", 16, "bold")).pack(pady=8)
        cols = ("Tiempo", "Tipo", "Placa")
        tree = ttk.Treeview(panel, columns=cols, show="headings")
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=220)
        tree.pack(expand=True, fill="both", padx=10, pady=10)
        for ts, tipo, placa in self.agent.history:
            tree.insert("", tk.END, values=(ts, tipo, placa))
        box = tk.Frame(panel, bg="#222")
        box.pack(pady=6)
        tk.Label(box, text="Filtrar placa:", fg="white", bg="#222").pack(side=tk.LEFT, padx=5)
        ent = tk.Entry(box)
        ent.pack(side=tk.LEFT)
        def apply_f():
            q = ent.get().upper().strip()
            for r in tree.get_children():
                tree.delete(r)
            for ts, tipo, placa in self.agent.history:
                if q in placa:
                    tree.insert("", tk.END, values=(ts, tipo, placa))
        ttk.Button(panel, text="Aplicar filtro", command=apply_f).pack(pady=6)

    def on_exit(self):
        if self.agent.running:
            if not messagebox.askyesno("Salir", "El agente está corriendo. ¿Deseas detener y salir?"):
                return
        self.agent.stop()
        self.root.destroy()

# ---------------- Run ----------------
if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
