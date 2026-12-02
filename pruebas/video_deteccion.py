import os
from datetime import datetime
import cv2
import easyocr
import requests
from ultralytics import YOLO

from utils_patentes import GestorPatentes, leer_patente_multivariante

API_URL = "http://127.0.0.1:8000/api/tracker/ingesta/"
CAMARA_ID = "CAM-CENTRO-01"
CLASES_VEHICULOS = {2, 3, 5, 7}  # auto, moto, colectivo, camioneta/camion
patentes_enviadas = set()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def enviar_al_backend(patente):
    if patente in patentes_enviadas:
        return
    payload = {
        "patente_leida": patente,
        "codigo_camara": CAMARA_ID,
        "timestamp": datetime.now().isoformat()
    }
    try:
        res = requests.post(API_URL, json=payload, timeout=3)
        if res.status_code == 201:
            patentes_enviadas.add(patente)
            print(f"[BACKEND OK] Deteccion enviada: {patente} en {CAMARA_ID}")
            data = res.json()
            if data.get("ALERTA SOSPECHOSO"):
                print(f"[ALERTA] El vehiculo {patente} es sospechoso. Plan de bloqueo activado.")
        else:
            print(f"[BACKEND ERROR] Codigo {res.status_code}: {res.text}")
    except requests.exceptions.RequestException:
        print(f"[BACKEND] No se pudo conectar a {API_URL}. Compruebe que Django este iniciado.")


reader = easyocr.Reader(['en', 'es'])
modelo_vehiculos = YOLO(os.path.join(BASE_DIR, 'yolov8n.pt'))
modelo_patentes = YOLO(os.path.join(BASE_DIR, 'yolo_patentes.pt'))

ruta_video = os.path.join(BASE_DIR, 'media', 'Autos1.mov')
if not os.path.exists(ruta_video):
    ruta_video = os.path.join(BASE_DIR, 'media', 'HAVALH6.mp4')

cap = cv2.VideoCapture(ruta_video)

# Mas comparaciones con votacion ponderada caracter por caracter y consenso
gestor = GestorPatentes(min_votos=8, max_votos=16, umbral_consenso=0.65)


while cap.isOpened():
    exito, frame_original = cap.read()
    if not exito:
        print("Fin del video o error al leer la camara.")
        break

    alto_orig, ancho_orig = frame_original.shape[:2]
    escala = min(1280.0 / ancho_orig, 960.0 / alto_orig, 1.0)
    nuevo_ancho = int(ancho_orig * escala)
    nuevo_alto = int(alto_orig * escala)
    frame = cv2.resize(frame_original, (nuevo_ancho, nuevo_alto)) if escala < 1.0 else frame_original.copy()

    resultados_vehiculos = modelo_vehiculos.track(frame, persist=True, verbose=False)

    if resultados_vehiculos[0].boxes is not None:
        for det_vehiculo in resultados_vehiculos[0].boxes:
            clase_v = int(det_vehiculo.cls[0])
            conf_v = float(det_vehiculo.conf[0])

            if clase_v in CLASES_VEHICULOS and conf_v > 0.45 and det_vehiculo.id is not None:
                id_auto = int(det_vehiculo.id[0])
                vx1, vy1, vx2, vy2 = map(int, det_vehiculo.xyxy[0])
                vx1, vy1 = max(0, vx1), max(0, vy1)
                vx2, vy2 = min(nuevo_ancho, vx2), min(nuevo_alto, vy2)

                cv2.rectangle(frame, (vx1, vy1), (vx2, vy2), (0, 255, 0), 2)
                cv2.putText(
                    frame, f'Auto ID: {id_auto}', (vx1, max(20, vy1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                )

                patente_guardada = gestor.obtener_patente_definitiva(id_auto)
                if patente_guardada:
                    cv2.putText(
                        frame, f'[{patente_guardada}]', (vx1, min(nuevo_alto - 10, vy2 + 25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
                    )
                    continue

                progreso = gestor.obtener_progreso(id_auto)
                if progreso > 0:
                    candidata = gestor.obtener_candidata_actual(id_auto) or "..."
                    cv2.putText(
                        frame, f'[{candidata}? {progreso}/{gestor.max_votos}]',
                        (vx1, min(nuevo_alto - 10, vy2 + 25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 165, 255), 2
                    )

                # Recortar desde el frame original en alta resolucion para conservar nitidez en angulo
                ox1 = max(0, int(vx1 / escala))
                oy1 = max(0, int(vy1 / escala))
                ox2 = min(ancho_orig, int(vx2 / escala))
                oy2 = min(alto_orig, int(vy2 / escala))

                roi_auto = frame_original[oy1:oy2, ox1:ox2]
                if roi_auto.size == 0:
                    continue

                resultados_patentes = modelo_patentes(roi_auto, verbose=False)

                for det_patente in resultados_patentes[0].boxes:
                    conf_p = float(det_patente.conf[0])

                    if conf_p > 0.35:
                        px1_rel, py1_rel, px2_rel, py2_rel = map(int, det_patente.xyxy[0])
                        px1_rel, py1_rel = max(0, px1_rel), max(0, py1_rel)
                        px2_rel = min(roi_auto.shape[1], px2_rel)
                        py2_rel = min(roi_auto.shape[0], py2_rel)

                        px1_final = int((ox1 + px1_rel) * escala)
                        py1_final = int((oy1 + py1_rel) * escala)
                        px2_final = int((ox1 + px2_rel) * escala)
                        py2_final = int((oy1 + py2_rel) * escala)

                        roi_patente = roi_auto[py1_rel:py2_rel, px1_rel:px2_rel]
                        if roi_patente.size == 0:
                            continue

                        patente_leida, conf_ocr, texto_bruto = leer_patente_multivariante(reader, roi_patente)

                        if patente_leida:
                            confirmada, ganadora = gestor.registrar_lectura(id_auto, patente_leida, conf_ocr)

                            if confirmada:
                                print(f"[OK] Auto {id_auto} confirmado con patente: {ganadora}")
                                enviar_al_backend(ganadora)
                            else:
                                progreso = gestor.obtener_progreso(id_auto)
                                candidata = gestor.obtener_candidata_actual(id_auto)
                                print(
                                    f"ID {id_auto} {progreso}/{gestor.max_votos}: lectura={patente_leida} "
                                    f"(Conf OCR: {conf_ocr:.2f}) | candidata={candidata}"
                                )
                        elif texto_bruto and texto_bruto != "[borroso]":
                            print(f"   [Descartado] '{texto_bruto}' no cumple el formato.")

                        cv2.rectangle(frame, (px1_final, py1_final), (px2_final, py2_final), (0, 255, 255), 2)

    cv2.imshow('Sistema ALPR - Tiempo Real', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
