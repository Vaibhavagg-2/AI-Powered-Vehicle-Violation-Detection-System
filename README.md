# AI-Powered-Vehicle-Violation-Detection-System

An end-to-end computer vision pipeline that detects vehicles, tracks them, performs Automatic Number Plate Recognition (ANPR), and identifies traffic violations like **Triple Riding** and **Helmet Negligence**.

## 🚀 Features
* **Vehicle Detection:** Real-time detection using YOLOv8.
* **Violation Detection:** Custom-trained model (from Google Colab) to detect triple riding and helmet usage.
* **ANPR:** Extracts license plate numbers from offending vehicles.
* **Tracking:** Maintains unique IDs for vehicles to avoid duplicate violation logging.

## 🛠️ Tech Stack
* **Language:** Python
* **Computer Vision:** OpenCV, Ultralytics YOLOv8
* **OCR:** [Insert OCR used, e.g., EasyOCR or PaddleOCR]
* **Environment:** VS Code, Google Colab (for training)
