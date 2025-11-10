import os
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageTk
import pytesseract
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from datetime import datetime
import threading
import math

# =======================
# CONFIGURACIÓN / MODELOS
# =======================
MODEL_VEHICLES = "yolov8n.pt"               # Detector general de COCO
MODEL_LPR = "yolov8n_license_plate.pt"      # Detector de placas (opcional)

VIDEO_WIDTH, VIDEO_HEIGHT = 960, 540
CONF_VEHICLE = 0.5
CONF_PLATE = 0.3

# =======================
# AGENTE
# =======================
class CarWashAgent:
    def __init__(self, root):
        self.root = root
        self.root.title("Agente Inteligente – LPR + Estadísticas")
        self.root.geometry("1250x750")
        self.root.configure(bg="#1e1e1e")

        # Estado
        self.running = False
        self.capture = None
        self.video_source = 0  # 0 = cámara

        # Contadores
        self.vehicle_count = 0
        self.motorcycle_count = 0

        # Placas únicas (vehículos)
        self.registered_plates = set()

        # Historial (hora, tipo, placa/opcional)
        self.history = []

        # Tracking simple de motos por centroides
        self.moto_tracks = []  # [{'pos':(x,y), 'last_seen':t}]
        self.MAX_DIST = 40
        self.FRAMES_TTL = 30

        # Cargar modelos (con manejo de errores)
        try:
            if not os.path.exists(MODEL_VEHICLES):
                raise FileNotFoundError(f"No se encontró {MODEL_VEHICLES}. Colócalo junto al .py.")
            self.vehicle_model = YOLO(MODEL_VEHICLES)
        except Exception as e:
            messagebox.showerror("Error cargando YOLO vehículos", str(e))
            raise

        # Modelo LPR opcional
        self.lpr_model = None
        if os.path.exists(MODEL_LPR):
            try:
                self.lpr_model = YOLO(MODEL_LPR)
            except Exception as e:
                # Si está corrupto, avisamos y seguimos sin LPR especializado
                messagebox.showwarning("LPR deshabilitado", f"No se pudo cargar {MODEL_LPR}:\n{e}\nSe usará OCR básico.")
                self.lpr_model = None
        else:
            self.lpr_model = None  # no está, usamos OCR básico

        # Interfaz
        self.build_interface()

    # ---------------- UI ----------------
    def build_interface(self):
        # Estilos para la barra de progreso
        self.style = ttk.Style(self.root)
        self.style.theme_use("clam")
        self.style.configure("green.Horizontal.TProgressbar")
        self.style.configure("red.Horizontal.TProgressbar")

        # Video
        self.video_label = tk.Label(self.root, bg="black")
        self.video_label.place(x=20, y=20, width=960, height=540)

        # Botones
        ttk.Button(self.root, text="Iniciar Cámara", command=self.start_camera).place(x=200, y=580)
        ttk.Button(self.root, text="Subir Video", command=self.load_video).place(x=350, y=580)
        ttk.Button(self.root, text="Detener", command=self.stop_agent).place(x=500, y=580)
        ttk.Button(self.root, text="Resumen Diario", command=self.save_summary).place(x=650, y=580)
        ttk.Button(self.root, text="Panel Avanzado", command=self.open_stats_panel).place(x=800, y=580)

        # Contadores
        self.counter_label = tk.Label(
            self.root, text="Vehículos: 0 | Motos: 0",
            fg="lime", bg="#1e1e1e", font=("Consolas", 15)
        )
        self.counter_label.place(x=420, y=630)

        # Log
        tk.Label(self.root, text="LOG", bg="#1e1e1e", fg="cyan",
                 font=("Arial", 12, "bold")).place(x=1030, y=20)
        self.log_box = scrolledtext.ScrolledText(
            self.root, width=35, height=35, bg="#111", fg="#0f0", font=("Consolas", 10)
        )
        self.log_box.place(x=1030, y=50)
        self.log("Agente listo.")

        # Barra de progreso (oculta por defecto)
        self.progress_var = tk.IntVar(value=0)
        self.progress_bar = ttk.Progressbar(
            self.root, orient="horizontal", length=400,
            mode="determinate", variable=self.progress_var,
            style="green.Horizontal.TProgressbar"
        )
        self.progress_bar.place(x=300, y=680)
        self.progress_bar.place_forget()

    # ------------- Control de video -------------
    def start_camera(self):
        if self.running:
            return
        self.video_source = 0
        self.start_video()

    def load_video(self):
        path = filedialog.askopenfilename(
            filetypes=(("Video Files", "*.mp4 *.avi *.mov *.mkv"),)
        )
        if path:
            self.video_source = path
            self.start_video()

    def start_video(self):
        try:
            self.capture = cv2.VideoCapture(self.video_source)
            if not self.capture.isOpened():
                raise RuntimeError("No se pudo abrir cámara/video.")
        except Exception as e:
            messagebox.showerror("Error de video", str(e))
            self.log(f"ERROR: {e}")
            return

        self.running = True
        self.log("Agente iniciado. Procesando video...")

        # Mostrar barra si es archivo
        if isinstance(self.video_source, str):
            self.progress_var.set(0)
            self.progress_bar.configure(style="green.Horizontal.TProgressbar")
            self.progress_bar.place(x=300, y=680)
        else:
            self.progress_bar.place_forget()

        threading.Thread(target=self.process_video, daemon=True).start()

    def stop_agent(self):
        self.running = False
        if self.capture:
            self.capture.release()
        self.progress_bar.place_forget()
        self.log("Agente detenido.")

    # ------------- Procesamiento principal -------------
    def process_video(self):
        # Para progreso
        total_frames = None
        if isinstance(self.video_source, str):
            total_frames = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            total_frames = total_frames if total_frames > 0 else None
        current_frame = 0
        start_time = datetime.now()

        while self.running:
            try:
                ret, frame = self.capture.read()
                if not ret:
                    self.log("Fin del video.")
                    break

                # Progreso
                if total_frames:
                    current_frame += 1
                    progress = int((current_frame / total_frames) * 100)
                    progress = max(0, min(100, progress))
                    self.progress_var.set(progress)

                    # Cambia el estilo al 90%
                    if progress >= 90:
                        self.progress_bar.configure(style="red.Horizontal.TProgressbar")
                    else:
                        self.progress_bar.configure(style="green.Horizontal.TProgressbar")

                    # ETA
                    elapsed = (datetime.now() - start_time).total_seconds()
                    if current_frame > 0:
                        remaining = (elapsed / current_frame) * (total_frames - current_frame)
                        remaining = max(0, int(remaining))
                        self.counter_label.config(
                            text=f"Vehículos: {self.vehicle_count} | Motos: {self.motorcycle_count} | Restante: {remaining}s"
                        )

                    self.progress_bar.update()

                # Resize
                frame = cv2.resize(frame, (VIDEO_WIDTH, VIDEO_HEIGHT))

                # Detección general
                results = self.vehicle_model(frame, verbose=False)[0]

                current_moto_centroids = []

                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    label = self.vehicle_model.names[cls_id]
                    conf = float(box.conf[0])
                    if conf < CONF_VEHICLE:
                        continue

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    if label in ["car", "truck", "bus"]:
                        plate = self.detect_plate(frame, x1, y1, x2, y2)
                        if plate:
                            self.register_vehicle(plate)
                            cv2.putText(frame, plate, (x1, y1 - 12),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        color = (0, 255, 0)

                    elif label == "motorcycle":
                        # Track por centroide
                        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                        current_moto_centroids.append((cx, cy))
                        color = (255, 255, 0)
                    else:
                        continue

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, y1 - 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                # Actualizar tracks de motos y contar nuevas
                self.update_moto_tracks(current_moto_centroids)

                # Pintar contadores
                self.update_canvas(frame)

            except Exception as e:
                messagebox.showerror("Error en procesamiento", str(e))
                self.log(f"ERROR: {e}")
                break

        self.running = False
        self.progress_bar.place_forget()
        # Restaurar texto de contadores
        self.counter_label.config(
            text=f"Vehículos: {self.vehicle_count} | Motos: {self.motorcycle_count}"
        )

    # ------------- LPR -------------
    def detect_plate(self, frame, x1, y1, x2, y2):
        """Devuelve texto de placa o None."""
        crop = frame[y1:y2, x1:x2]
        plate_text = None

        # Si hay modelo LPR, usarlo para localizar la placa dentro del crop
        if self.lpr_model is not None:
            try:
                lpr_res = self.lpr_model(crop, verbose=False)[0]
                for pbox in lpr_res.boxes:
                    pconf = float(pbox.conf[0])
                    if pconf < CONF_PLATE:
                        continue
                    px1, py1, px2, py2 = map(int, pbox.xyxy[0])
                    plate_roi = crop[py1:py2, px1:px2]
                    plate_text = self.ocr_plate(plate_roi)
                    if plate_text:
                        return plate_text
            except Exception as e:
                self.log(f"LPR error: {e}")

        # Fallback OCR directo al crop
        if plate_text is None:
            plate_text = self.ocr_plate(crop)

        return plate_text

    def ocr_plate(self, img_bgr):
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 9, 75, 75)
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        txt = pytesseract.image_to_string(th, config="--psm 7")
        txt = "".join(c for c in txt.upper() if c.isalnum())
        # Filtrar longitudes poco probables
        if 5 <= len(txt) <= 10:
            return txt
        return None

    # ------------- Registro único y tracking motos -------------
    def register_vehicle(self, plate):
        if plate not in self.registered_plates:
            self.registered_plates.add(plate)
            self.vehicle_count += 1
            self.history.append((self.timestamp(), "vehículo", plate))
            self.log(f"Vehículo registrado (PLACA: {plate})")

    def update_moto_tracks(self, centroids):
        # Desvanecer tracks antiguos
        for t in self.moto_tracks:
            t["last_seen"] -= 1
        self.moto_tracks = [t for t in self.moto_tracks if t["last_seen"] > 0]

        for (cx, cy) in centroids:
            matched = False
            for t in self.moto_tracks:
                dist = math.dist((cx, cy), t["pos"])
                if dist < self.MAX_DIST:
                    t["pos"] = (cx, cy)
                    t["last_seen"] = self.FRAMES_TTL
                    matched = True
                    break
            if not matched:
                # Nueva moto
                self.moto_tracks.append({"pos": (cx, cy), "last_seen": self.FRAMES_TTL})
                self.motorcycle_count += 1
                self.history.append((self.timestamp(), "moto", ""))
                self.log("Motocicleta detectada (nueva).")

    # ------------- UI helpers -------------
    def update_canvas(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video_label.imgtk = img
        self.video_label.configure(image=img)
        # Si no hay archivo, mantener contadores sin ETA
        if not isinstance(self.video_source, str):
            self.counter_label.config(
                text=f"Vehículos: {self.vehicle_count} | Motos: {self.motorcycle_count}"
            )

    # ------------- Panel de estadísticas -------------
    def open_stats_panel(self):
        panel = tk.Toplevel(self.root)
        panel.title("Estadísticas del Sistema")
        panel.geometry("650x520")
        panel.configure(bg="#222")

        tk.Label(panel, text="ESTADÍSTICAS AVANZADAS", fg="cyan",
                 bg="#222", font=("Arial", 16, "bold")).pack(pady=10)

        cols = ("Hora", "Tipo", "Placa")
        table = ttk.Treeview(panel, columns=cols, show="headings")
        for col in cols:
            table.heading(col, text=col)
            table.column(col, width=180)
        for h in self.history:
            table.insert("", tk.END, values=h)
        table.pack(expand=True, fill="both", padx=10, pady=10)

        # Filtro por placa
        box = tk.Frame(panel, bg="#222")
        box.pack(pady=5)
        tk.Label(box, text="Filtrar por placa:", fg="white", bg="#222").pack(side=tk.LEFT, padx=5)
        filter_entry = tk.Entry(box)
        filter_entry.pack(side=tk.LEFT)

        def apply_filter():
            q = filter_entry.get().upper().strip()
            for row in table.get_children():
                table.delete(row)
            for h in self.history:
                if q in h[2]:
                    table.insert("", tk.END, values=h)

        ttk.Button(panel, text="Aplicar Filtro", command=apply_filter).pack(pady=5)

    # ------------- Resumen -------------
    def save_summary(self):
        now = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"resumen_{now}.txt"
        text = (
            f"Vehículos únicos detectados: {self.vehicle_count}\n"
            f"Motocicletas detectadas: {self.motorcycle_count}\n"
            f"Placas registradas: {', '.join(sorted(self.registered_plates))}\n"
        )
        with open(filename, "w", encoding="utf-8") as f:
            f.write(text)
        self.log(f"Resumen guardado como {filename}")
        messagebox.showinfo("Resumen", text)

    # ------------- Util -------------
    def log(self, msg):
        entry = f"[{self.timestamp()}] {msg}"
        self.log_box.insert(tk.END, entry + "\n")
        self.log_box.see(tk.END)

    def timestamp(self):
        return datetime.now().strftime("%H:%M:%S")


# ============= MAIN =============
if __name__ == "__main__":
    root = tk.Tk()
    app = CarWashAgent(root)
    root.mainloop()
