import os
import cv2
import easyocr
from ultralytics import YOLO

from utils_patentes import leer_patente_multivariante

# Archivo para prueba con fotos
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASES_VEHICULOS = {2, 3, 5, 7}

modelo_patentes = YOLO(os.path.join(BASE_DIR, 'yolo_patentes.pt'))
modelo_auto = YOLO(os.path.join(BASE_DIR, 'yolov8n.pt'))
lector = easyocr.Reader(['en', 'es'])

img_original = cv2.imread(os.path.join(BASE_DIR, 'media', 'auto.jpg'))
alto_orig, ancho_orig = img_original.shape[:2]
escala = min(1280.0 / ancho_orig, 960.0 / alto_orig, 1.0)
img = cv2.resize(img_original, (int(ancho_orig * escala), int(alto_orig * escala))) if escala < 1.0 else img_original.copy()

resultado_auto = modelo_auto(img, verbose=False)
autos = resultado_auto[0].boxes

if autos is not None:
    for det in autos:
        clase_auto = int(det.cls[0])
        conf_auto = float(det.conf[0])

        if clase_auto in CLASES_VEHICULOS and conf_auto >= 0.45:
            x1, y1, x2, y2 = map(int, det.xyxy[0])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)

            ox1, oy1 = max(0, int(x1 / escala)), max(0, int(y1 / escala))
            ox2, oy2 = min(ancho_orig, int(x2 / escala)), min(alto_orig, int(y2 / escala))
            auto_roi = img_original[oy1:oy2, ox1:ox2]
            if auto_roi.size == 0:
                continue

            resultado_patente = modelo_patentes(auto_roi, verbose=False)
            detecciones = resultado_patente[0].boxes
            if detecciones is None or len(detecciones) == 0:
                continue

            for det_p in detecciones:
                if float(det_p.conf[0]) > 0.35:
                    px1, py1, px2, py2 = map(int, det_p.xyxy[0])
                    px1, py1 = max(0, px1), max(0, py1)
                    px2 = min(auto_roi.shape[1], px2)
                    py2 = min(auto_roi.shape[0], py2)

                    px1_global = int((ox1 + px1) * escala)
                    py1_global = int((oy1 + py1) * escala)
                    px2_global = int((ox1 + px2) * escala)
                    py2_global = int((oy1 + py2) * escala)

                    cv2.rectangle(img, (px1_global, py1_global), (px2_global, py2_global), (0, 255, 255), 2)

                    patente_roi = auto_roi[py1:py2, px1:px2]
                    if patente_roi.size == 0:
                        continue

                    patente_leida, conf_ocr, texto_bruto = leer_patente_multivariante(lector, patente_roi)
                    etiqueta = patente_leida if patente_leida else texto_bruto

                    if patente_leida:
                        print(f"Patente: {patente_leida} (Confianza OCR: {conf_ocr:.2f})")
                    else:
                        print(f"[Descartado] '{texto_bruto}' no cumple el formato.")

                    if etiqueta:
                        cv2.putText(
                            img, f'PATENTE: {etiqueta}', (px1_global, max(20, py1_global - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                        )

cv2.imshow('Sistema ALPR', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
