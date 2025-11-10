import cv2
import pytesseract
import csv
import numpy as np

# --- CONFIGURACIÓN DE TESSERACT ---
# Si estás en Windows, ajusta la ruta donde se instaló Tesseract:
# Ejemplo:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# --- FUNCIÓN: asociar una placa a un vehículo detectado ---
def get_car(license_plate, vehicle_track_ids):
    """
    Asigna una placa a un vehículo en función de la superposición (IoU)
    entre el bbox de la placa y los de los vehículos rastreados.

    Retorna:
        (xcar1, ycar1, xcar2, ycar2, car_id)
    o (-1) si no encuentra vehículo correspondiente.
    """
    x1, y1, x2, y2, score, class_id = license_plate
    plate_center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])

    for track in vehicle_track_ids:
        xcar1, ycar1, xcar2, ycar2, car_id = track
        if (xcar1 <= plate_center[0] <= xcar2) and (ycar1 <= plate_center[1] <= ycar2):
            return xcar1, ycar1, xcar2, ycar2, int(car_id)
    return -1, -1, -1, -1, -1


# --- FUNCIÓN: leer el texto de una placa ---
def read_license_plate(plate_crop):
    """
    Extrae el texto de una imagen de placa con Tesseract OCR.

    Devuelve:
        (texto_detectado, confianza)
    o (None, 0) si no se detecta texto.
    """
    try:
        config = "--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        text_data = pytesseract.image_to_data(plate_crop, config=config, output_type=pytesseract.Output.DICT)

        best_text = ""
        best_conf = 0

        for i in range(len(text_data["text"])):
            txt = text_data["text"][i].strip()
            if txt == "":
                continue
            try:
                conf = int(text_data["conf"][i])
            except:
                conf = 0
            if conf > best_conf:
                best_text = txt
                best_conf = conf

        clean_text = "".join([c for c in best_text if c.isalnum()])
        if len(clean_text) >= 4:
            return clean_text, best_conf
        else:
            return None, 0
    except Exception as e:
        print(f"⚠️ Error leyendo placa: {e}")
        return None, 0


# --- FUNCIÓN: escribir resultados en CSV ---
def write_csv(results, path="./test.csv"):
    """
    Guarda los resultados en formato CSV.

    Estructura:
    frame_nmr, car_id, car_bbox, license_plate_bbox, license_plate_bbox_score, license_number, license_number_score
    """
    with open(path, "w", newline="") as csvfile:
        fieldnames = [
            "frame_nmr",
            "car_id",
            "car_bbox",
            "license_plate_bbox",
            "license_plate_bbox_score",
            "license_number",
            "license_number_score",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for frame_nmr, frame_data in results.items():
            for car_id, data in frame_data.items():
                car_bbox = data["car"]["bbox"]
                lp_data = data["license_plate"]
                writer.writerow({
                    "frame_nmr": frame_nmr,
                    "car_id": car_id,
                    "car_bbox": car_bbox,
                    "license_plate_bbox": lp_data["bbox"],
                    "license_plate_bbox_score": lp_data["bbox_score"],
                    "license_number": lp_data["text"],
                    "license_number_score": lp_data["text_score"],
                })

    print(f"✅ Resultados guardados correctamente en {path}")
