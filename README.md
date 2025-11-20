
**README – Carwash Agent System**

**Carwash Agent – Vehicle Detection & Tracking System**

Carwash Agent es un sistema inteligente que utiliza **YOLOv8** y **SORT** para detectar, rastrear y registrar vehículos dentro de un autolavado en tiempo real.
Incluye reconocimiento de placas, interfaz gráfica con Tkinter, manejo de cámaras, registro de eventos y almacenamiento local.

# 📌 **Características principales**

* Detección de vehículos usando **YOLOv8**
* Reconocimiento de placas (OCR con Tesseract + modelo YOLO para placas)
* Seguimiento multi-objeto con **SORT**
* Interfaz gráfica (GUI) en **Tkinter**
* Selección de cámaras
* Registro automático de placas detectadas
* Módulos separados para orden y mantenimiento


# 🛠️ **Requisitos del sistema**

### **Python**

Versión recomendada: **Python 3.10 – 3.12**

### **Sistemas operativos compatibles**

* Windows 10/11
* Linux
* macOS (excepto OCR de placas sin ajustes especiales)

---

# 📦 **Instalación de dependencias**

Ejecuta estos comandos en tu entorno virtual o en la consola del proyecto:

### **1. Crear entorno virtual (opcional pero recomendado)**

```bash
python -m venv venv
```

Activarlo:

* **Windows**

```bash
venv\Scripts\activate
```

* **Linux / macOS**

```bash
source venv/bin/activate
```

---

# **2. Instalar librerías requeridas**

```bash
pip install ultralytics
pip install opencv-python
pip install pillow
pip install numpy
pip install pytesseract
pip install scipy
pip install filterpy
pip install matplotlib
```

Si usas SORT personalizado (como en el proyecto):

```bash
pip install lap
pip install scikit-image
```

---

# 🔠 **Instalar Tesseract OCR (requerido para leer placas)**

### **Windows**

1. Descargar instalador:
   [https://github.com/UB-Mannheim/tesseract/wiki](https://github.com/UB-Mannheim/tesseract/wiki)
2. Instalar y luego agregar la ruta en el código:

```python
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

### **Linux**

```bash
sudo apt install tesseract-ocr
sudo apt install libtesseract-dev
```

### **macOS**

```bash
brew install tesseract
```

---

# 📁 **Estructura recomendada del proyecto**

```
CarwashAgent/
│
├── sort/
│   ├── __init__.py
│   ├── sort.py
│
├── util.py
├── carwash_agent.py
│
├── yolov8m.pt
├── yolov8n_license_plate.pt
│
├── placas_detectadas.txt
├── selected_camera.txt
│
└── README.md
```

---

# 🧪 **Dataset**

El dataset se almacena externamente en Google Drive para su revisión.

Debe incluir:

```
dataset/
   images/
   videos/
   labels/ (opcional si hay YOLO annotations)
   README_dataset.txt
```

📌 **Enlace al dataset:** *(insertar aquí el link del Drive)*

---

# ▶️ **Cómo ejecutar el programa**

Una vez instaladas las dependencias:

```bash
python carwash_agent.py
```

---

# 🧩 **Funciones principales**

* **util.py** – Procesos de OCR, manejo de archivo de placas, utilidades.
* **sort/sort.py** – Algoritmo SORT adaptado para el proyecto.
* **carwash_agent.py** – Código principal del agente (detección, tracking y GUI).

---

# 👤 **Autor**

Proyecto desarrollado por: **(Tu nombre)**
Universidad: **(Tu institución)**
Año: **2025**

---

# Si quieres…

Puedo generarte también una **versión en formato IEEE**, o un **archivo README_dataset.md** separado para el dataset.

¿Quieres eso también?
