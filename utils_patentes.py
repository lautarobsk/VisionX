import collections
import math
import re
import cv2
import numpy as np

REGEX_PATENTE = re.compile(r'^[A-Z]{3}\d{3}$|^[A-Z]{2}\d{3}[A-Z]{2}$')
ALLOWLIST_OCR = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'

NUM_A_LETRA = {
    '0': 'O', '1': 'I', '2': 'Z', '3': 'B', '4': 'A',
    '5': 'S', '6': 'G', '7': 'T', '8': 'B', '9': 'P'
}
LETRA_A_NUM = {
    'O': '0', 'D': '0', 'Q': '0', 'I': '1', 'L': '1', 'J': '1',
    'Z': '2', 'A': '4', 'S': '5', 'G': '6', 'T': '7', 'B': '8'
}


def limpiar_texto_patente(texto):
    """Elimina caracteres no alfanumericos y ruido de cabeceras argentinas/Mercosur."""
    texto = re.sub(r'[^A-Z0-9]', '', texto.upper())
    for ruido in ('REPUBLICAARGENTINA', 'ARGENTINA', 'REPUBLICA', 'MERCOSUR'):
        texto = texto.replace(ruido, '')
    return texto


def autocorregir_patente(texto):
    """Corrige confusiones tipicas letra/numero segun posicion (Mercosur AA000BB o vieja AAA000)."""
    texto = limpiar_texto_patente(texto)

    if len(texto) == 7:
        texto_corregido = list(texto)
        for i in (0, 1, 5, 6):
            if texto_corregido[i] in NUM_A_LETRA:
                texto_corregido[i] = NUM_A_LETRA[texto_corregido[i]]
        for i in (2, 3, 4):
            if texto_corregido[i] in LETRA_A_NUM:
                texto_corregido[i] = LETRA_A_NUM[texto_corregido[i]]
        return "".join(texto_corregido)

    if len(texto) == 6:
        texto_corregido = list(texto)
        for i in (0, 1, 2):
            if texto_corregido[i] in NUM_A_LETRA:
                texto_corregido[i] = NUM_A_LETRA[texto_corregido[i]]
        for i in (3, 4, 5):
            if texto_corregido[i] in LETRA_A_NUM:
                texto_corregido[i] = LETRA_A_NUM[texto_corregido[i]]
        return "".join(texto_corregido)

    return texto


def extraer_patente_valida(texto):
    """Valida y extrae una patente argentina valida. Devuelve (patente, factor_confianza)."""
    limpio = limpiar_texto_patente(texto)

    if len(limpio) in (6, 7):
        corregida = autocorregir_patente(limpio)
        if REGEX_PATENTE.fullmatch(corregida):
            return corregida, 1.0

    # Si hay 1 o 2 caracteres extra en bordes (tornillos/marco), buscar subcadena valida
    if 8 <= len(limpio) <= 9:
        for largo in (7, 6):
            for inicio in range(len(limpio) - largo + 1):
                sub = limpio[inicio:inicio + largo]
                corregida = autocorregir_patente(sub)
                if REGEX_PATENTE.fullmatch(corregida):
                    return corregida, 0.85

    return None, 0.0


def _ordenar_puntos_quad(pts):
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # arriba-izq
    rect[2] = pts[np.argmax(s)]   # abajo-der
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # arriba-der
    rect[3] = pts[np.argmax(diff)]  # abajo-izq
    return rect


def rectificar_perspectiva(roi_bgr):
    """Detecta el cuadrilatero de la patente y corrige perspectiva 3D cuando es visible."""
    h, w = roi_bgr.shape[:2]
    if h < 18 or w < 35:
        return None

    gris = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.bilateralFilter(gris, 7, 50, 50)
    med = np.median(blur)
    edges = cv2.Canny(blur, int(max(10, 0.5 * med)), int(min(255, 1.5 * med)))
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_total = float(h * w)
    mejor = None
    mejor_area = 0.0

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        area = cv2.contourArea(cnt)
        if area < 0.35 * area_total or area > 0.98 * area_total:
            continue
        peri = cv2.arcLength(cnt, True)
        for eps in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = _ordenar_puntos_quad(approx.reshape(4, 2).astype(np.float32))
                w_est = max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3]))
                h_est = max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1]))
                if h_est >= 12 and w_est >= 30 and 1.4 <= (w_est / h_est) <= 5.2 and area > mejor_area:
                    mejor_area = area
                    mejor = (quad, w_est, h_est)
                break

    if mejor is None:
        return None

    quad, w_est, h_est = mejor
    dst_h = 140
    aspecto_obj = max(2.6, min(3.3, w_est / h_est))
    dst_w = int(dst_h * aspecto_obj)
    dst = np.array(
        [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
        dtype=np.float32
    )
    matriz = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(
        roi_bgr, matriz, (dst_w, dst_h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def estimar_angulo_inclinacion(gris):
    """Estima el angulo (en grados) de inclinacion de la matricula usando lineas dominantes."""
    h, w = gris.shape[:2]
    edges = cv2.Canny(gris, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=max(15, w // 6),
        minLineLength=max(20, w // 4),
        maxLineGap=10
    )
    angulos = []
    pesos = []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            dx, dy = x2 - x1, y2 - y1
            if abs(dx) < 5:
                continue
            ang = math.degrees(math.atan2(dy, dx))
            if -30.0 <= ang <= 30.0:
                angulos.append(ang)
                pesos.append(math.hypot(dx, dy))

    if not angulos:
        return 0.0

    orden = np.argsort(angulos)
    angulos_ord = np.array(angulos)[orden]
    pesos_ord = np.array(pesos)[orden]
    idx = np.searchsorted(np.cumsum(pesos_ord), np.sum(pesos_ord) / 2.0)
    return float(angulos_ord[min(idx, len(angulos_ord) - 1)])


def aplicar_cizallamiento_vertical(img, angulo_deg):
    """Endereza matriculas en angulo lateral sin inclinar los trazos verticales de las letras."""
    h, w = img.shape[:2]
    shear = -math.tan(math.radians(angulo_deg))
    extra_h = int(abs(shear * w))
    matriz = np.array(
        [[1.0, 0.0, 0.0],
         [shear, 1.0, -shear * (w / 2.0) + extra_h / 2.0]],
        dtype=np.float32
    )
    return cv2.warpAffine(
        img, matriz, (w, h + extra_h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def calcular_nitidez(gris):
    """Mide nitidez por varianza del Laplaciano (permite descartar frames con motion blur)."""
    return float(cv2.Laplacian(gris, cv2.CV_64F).var())


def es_patente_oscura(gris):
    """Detecta patentes de fondo negro (formato argentino antiguo AAA 000)."""
    h, w = gris.shape[:2]
    centro = gris[int(h * 0.28):int(h * 0.90), int(w * 0.08):int(w * 0.92)]
    if centro.size == 0:
        return False
    return float(np.median(centro)) < 110.0


def ejecutar_ocr_ordenado(reader, img):
    """Ejecuta EasyOCR, filtra la cabecera superior y ordena bloques estrictamente de izquierda a derecha."""
    h_img = img.shape[0]
    resultados = reader.readtext(img, allowlist=ALLOWLIST_OCR, paragraph=False)
    if not resultados:
        return None, 0.0, ""

    cajas = []
    for bbox, texto, conf in resultados:
        if conf < 0.15:
            continue
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        y_min, y_max = min(ys), max(ys)
        alto = y_max - y_min
        x_centro = (min(xs) + max(xs)) / 2.0
        cajas.append({
            'x_centro': x_centro,
            'y_min': y_min,
            'y_max': y_max,
            'alto': alto,
            'texto': texto,
            'conf': float(conf)
        })

    if not cajas:
        return None, 0.0, ""

    max_alto = max(c['alto'] for c in cajas)
    # Descartar texto pequeno superior ("REPUBLICA ARGENTINA" / "ARGENTINA")
    filtradas = [
        c for c in cajas
        if c['alto'] >= 0.45 * max_alto and not (c['y_max'] < 0.34 * h_img and c['alto'] < 0.65 * max_alto)
    ]
    if not filtradas:
        filtradas = cajas

    filtradas.sort(key=lambda c: c['x_centro'])

    texto_bruto = "".join(c['texto'] for c in filtradas)
    total_chars = sum(max(1, len(limpiar_texto_patente(c['texto']))) for c in filtradas)
    conf_media = sum(
        c['conf'] * max(1, len(limpiar_texto_patente(c['texto'])))
        for c in filtradas
    ) / max(1, total_chars)

    patente, factor = extraer_patente_valida(texto_bruto)
    if patente:
        return patente, conf_media * factor, texto_bruto
    return None, 0.0, limpiar_texto_patente(texto_bruto)


def votar_caracteres(lecturas, exponente=2.5):
    """
    Votacion ponderada no lineal caracter por caracter.
    Devuelve (patente, consenso_promedio, consenso_minimo, votos_exactos, confianza_estimada).
    """
    grupos = {6: [], 7: []}
    for pat, conf in lecturas:
        if len(pat) in grupos:
            peso = max(0.05, float(conf)) ** exponente
            grupos[len(pat)].append((pat, peso, float(conf)))

    peso_7 = sum(p for _, p, _ in grupos[7])
    peso_6 = sum(p for _, p, _ in grupos[6])
    largo = 7 if peso_7 >= peso_6 else 6
    grupo = grupos[largo]
    if not grupo:
        return None, 0.0, 0.0, 0, 0.0

    reconstruida = []
    consensos = []
    for pos in range(largo):
        pesos_char = collections.defaultdict(float)
        total = 0.0
        for pat, peso, _ in grupo:
            pesos_char[pat[pos]] += peso
            total += peso
        ch_ganador, peso_ganador = max(pesos_char.items(), key=lambda kv: kv[1])
        reconstruida.append(ch_ganador)
        consensos.append(peso_ganador / max(1e-9, total))

    pat_final = autocorregir_patente("".join(reconstruida))
    if not REGEX_PATENTE.fullmatch(pat_final):
        return None, 0.0, 0.0, 0, 0.0

    c_min = min(consensos)
    c_prom = sum(consensos) / len(consensos)
    exactas = sum(1 for pat, _, _ in grupo if pat == pat_final)
    confs_match = [c for pat, _, c in grupo if pat == pat_final]
    conf_est = max(confs_match) if confs_match else (sum(c for _, _, c in grupo) / len(grupo))
    return pat_final, c_prom, c_min, exactas, conf_est


def leer_patente_multivariante(reader, roi_patente_bgr, umbral_nitidez=25.0):
    """
    Rectifica angulo/perspectiva y ejecuta OCR sobre multiples variantes (gris rectificado,
    Otsu, estiramiento horizontal para escorzo, inversion y perspectiva 4 puntos),
    combinando los resultados del frame por votacion caracter a caracter.
    """
    if roi_patente_bgr is None or roi_patente_bgr.size == 0:
        return None, 0.0, ""

    h0, w0 = roi_patente_bgr.shape[:2]
    if h0 < 12 or w0 < 25:
        return None, 0.0, ""

    aspecto = w0 / float(h0)
    target_h = 140 if h0 < 140 else min(h0, 220)
    escala = target_h / float(h0)
    norm = cv2.resize(
        roi_patente_bgr,
        (max(25, int(w0 * escala)), target_h),
        interpolation=cv2.INTER_CUBIC if escala > 1.0 else cv2.INTER_AREA
    )

    gris_norm = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    if calcular_nitidez(gris_norm) < umbral_nitidez:
        return None, 0.0, "[borroso]"

    angulo = estimar_angulo_inclinacion(gris_norm)
    oscura = es_patente_oscura(gris_norm)

    # Rectificacion por cizallamiento vertical si la matricula esta inclinada
    rect = aplicar_cizallamiento_vertical(norm, angulo) if abs(angulo) >= 2.0 else norm
    g_rect = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    blur_rect = cv2.GaussianBlur(g_rect, (5, 5), 0)
    _, otsu_rect = cv2.threshold(blur_rect, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    variantes = [
        g_rect,
        otsu_rect,
    ]

    # Compensar escorzo horizontal por angulo lateral y tipografias angostas
    stretch = 1.32 if aspecto < 2.4 else 1.22
    estirada = cv2.resize(
        rect,
        (int(rect.shape[1] * stretch), rect.shape[0]),
        interpolation=cv2.INTER_CUBIC
    )
    g_est = cv2.cvtColor(estirada, cv2.COLOR_BGR2GRAY)
    _, otsu_est = cv2.threshold(cv2.GaussianBlur(g_est, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variantes.append(g_est)
    variantes.append(otsu_est)

    # Inversion util para patentes negras viejas o baja resolucion
    if oscura or h0 < 50:
        variantes.append(cv2.bitwise_not(otsu_rect))
        variantes.append(cv2.bitwise_not(g_rect))

    # Rectificacion de perspectiva 4 puntos cuando los bordes son nitidos
    warped = rectificar_perspectiva(norm)
    if warped is not None:
        variantes.append(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))

    lecturas_validas = []
    ultimo_bruto = ""

    for idx, img_var in enumerate(variantes):
        pat, conf, bruto = ejecutar_ocr_ordenado(reader, img_var)
        if bruto:
            ultimo_bruto = bruto
        if pat:
            lecturas_validas.append((pat, conf))
            # Salida rapida si la primera lectura frontal es muy nitida
            if idx == 0 and conf >= 0.85 and abs(angulo) < 3.0 and aspecto >= 2.2:
                return pat, conf, bruto

    if not lecturas_validas:
        return None, 0.0, ultimo_bruto

    pat_frame, _, _, exactas, conf_est = votar_caracteres(lecturas_validas, exponente=2.5)
    if pat_frame is None:
        pat_frame, conf_est = max(lecturas_validas, key=lambda x: x[1])
    elif exactas >= 2:
        conf_est = min(0.99, conf_est * 1.05)

    return pat_frame, conf_est, ultimo_bruto


class GestorPatentes:
    """
    Acumula multiples comparaciones entre frames y confirma una patente mediante
    votacion ponderada caracter por caracter con verificacion de consenso.
    """

    def __init__(self, max_votos=16, min_votos=8, umbral_consenso=0.65, conf_minima=0.20):
        self.historial_patentes = {}
        self.patentes_definitivas = {}
        self.max_votos = max(1, int(max_votos))
        self.min_votos = min(self.max_votos, max(1, int(min_votos)))
        self.umbral_consenso = float(umbral_consenso)
        self.conf_minima = float(conf_minima)

    def obtener_patente_definitiva(self, id_auto):
        return self.patentes_definitivas.get(id_auto)

    def obtener_progreso(self, id_auto):
        return len(self.historial_patentes.get(id_auto, []))

    def obtener_candidata_actual(self, id_auto):
        lecturas = self.historial_patentes.get(id_auto, [])
        if not lecturas:
            return None
        pat, _, _, _, _ = votar_caracteres(lecturas, exponente=2.5)
        return pat

    def registrar_lectura(self, id_auto, texto_detectado, confianza=0.5):
        if confianza < self.conf_minima:
            return False, None

        if id_auto not in self.historial_patentes:
            self.historial_patentes[id_auto] = []

        lecturas = self.historial_patentes[id_auto]
        lecturas.append((texto_detectado, float(confianza)))
        n = len(lecturas)

        if n < self.min_votos:
            return False, None

        pat, c_prom, c_min, exactas, _ = votar_caracteres(lecturas, exponente=2.5)
        if pat is None:
            return False, None

        # Confirmacion temprana al superar min_votos solo si el consenso es muy alto
        if c_min >= 0.78 and c_prom >= 0.88 and exactas >= max(4, self.min_votos // 2):
            self.patentes_definitivas[id_auto] = pat
            return True, pat

        # Al alcanzar max_votos, confirmar si cumple el umbral o rotar la lectura mas debil
        if n >= self.max_votos:
            if c_prom >= self.umbral_consenso and c_min >= 0.50:
                self.patentes_definitivas[id_auto] = pat
                return True, pat
            idx_peor = min(range(max(1, n // 2)), key=lambda i: lecturas[i][1])
            lecturas.pop(idx_peor)

        return False, None
