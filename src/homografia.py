"""Homografía video → pista (metros), errores de calibración y movimiento de cámara.

Convención: H transforma coordenadas de imagen (u, v) en píxeles del video ORIGINAL a coordenadas
de pista (x, y) en metros. Las cajas de detecciones.csv ya están en píxeles del video original:
Ultralytics aplica letterbox a imgsz y deshace el padding y la escala con scale_boxes antes de
exportar, por lo que no hace falta ninguna conversión adicional.
"""
import itertools
import math

import cv2
import numpy as np


def distancia_m(xa: float, ya: float, xb: float, yb: float) -> float:
    """distancia_m = sqrt((x_A - x_B)^2 + (y_A - y_B)^2)."""
    return math.sqrt((xa - xb) ** 2 + (ya - yb) ** 2)


def proyectar(H: np.ndarray, pts) -> np.ndarray:
    """Aplica H a puntos N x 2. Devuelve NaN donde la transformación es degenerada (w≈0)."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    with np.errstate(all="ignore"):
        hom = np.column_stack([p, np.ones(len(p))]) @ H.T
        w = hom[:, 2]
        out = np.full((len(p), 2), np.nan)
        ok = np.isfinite(hom).all(1) & (np.abs(w) > 1e-12)
        out[ok] = hom[ok, :2] / w[ok, None]
    return out


def pista_a_imagen(H: np.ndarray, pts_m, uv_ref=(960.0, 900.0)) -> np.ndarray:
    """Proyecta puntos de pista (m) al video con H⁻¹ y descarta los que quedan detrás de la cámara.

    Un punto está delante de la cámara si su coordenada homogénea w tiene el mismo signo que la de
    un punto del hielo visible (uv_ref, por defecto parte baja central de la imagen)."""
    Hinv = np.linalg.inv(H)
    ref = proyectar(H, [uv_ref])[0]
    w_ref = (Hinv @ np.r_[ref, 1.0])[2]
    p = np.asarray(pts_m, dtype=np.float64).reshape(-1, 2)
    hom = np.column_stack([p, np.ones(len(p))]) @ Hinv.T
    out = np.full((len(p), 2), np.nan)
    ok = (np.sign(hom[:, 2]) == np.sign(w_ref)) & (np.abs(hom[:, 2]) > 1e-12)
    out[ok] = hom[ok, :2] / hom[ok, 2:3]
    return out


def imagen_a_pista(H: np.ndarray, pts_uv, uv_ref=(960.0, 900.0)) -> np.ndarray:
    """Proyecta píxeles a la pista con H y descarta los que están por encima del horizonte
    (coordenada homogénea con signo opuesto a la de un punto del hielo visible)."""
    p = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
    hom = np.column_stack([p, np.ones(len(p))]) @ H.T
    w_ref = (H @ np.r_[uv_ref, 1.0])[2]
    out = np.full((len(p), 2), np.nan)
    ok = (np.sign(hom[:, 2]) == np.sign(w_ref)) & (np.abs(hom[:, 2]) > 1e-12)
    out[ok] = hom[ok, :2] / hom[ok, 2:3]
    return out


def mascara_hielo(img_bgr, dilatar_px: int = 45) -> np.ndarray | None:
    """Región de hielo y bandas (zonas claras y poco saturadas), ampliada para incluir la base de
    las bandas. Devuelve None si no hay suficiente hielo visible (primer plano)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    claro = ((hsv[..., 2] > 150) & (hsv[..., 1] < 70)).astype(np.uint8)
    claro = cv2.morphologyEx(claro, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(claro)
    if n <= 1:
        return None
    grandes = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] > 0.05 * claro.size]
    if not grandes:
        return None
    m = np.isin(lab, grandes).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    return cv2.dilate(m, np.ones((dilatar_px, dilatar_px), np.uint8)) * 255


def _dist_punto_recta(p, a, b) -> float:
    ab = np.subtract(b, a)
    n = np.hypot(*ab)
    return abs(ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0])) / n if n > 0 else float(np.hypot(*np.subtract(p, a)))


def verificar_distribucion(mundo, tol_colineal_m: float = 0.5, area_min_m2: float = 25.0) -> dict:
    """Comprueba que las correspondencias permitan una homografía estable.

    Requiere >= 4 puntos, al menos un subconjunto de 4 sin tres puntos casi colineales
    (distancia a la recta < tol_colineal_m) y un área de envolvente convexa mínima en la pista.
    """
    w = np.asarray(mundo, dtype=np.float64).reshape(-1, 2)
    if len(w) < 4:
        raise ValueError(f"Se requieren al menos 4 correspondencias para el ajuste; hay {len(w)}.")

    def colineal(i, j, k):
        return min(_dist_punto_recta(w[k], w[i], w[j]), _dist_punto_recta(w[i], w[j], w[k]),
                   _dist_punto_recta(w[j], w[k], w[i])) < tol_colineal_m

    triples_colineales = [t for t in itertools.combinations(range(len(w)), 3) if colineal(*t)]
    bueno = next((q for q in itertools.combinations(range(len(w)), 4)
                  if not any(colineal(*t) for t in itertools.combinations(q, 3))), None)
    if bueno is None:
        raise ValueError("Configuración degenerada: no hay 4 correspondencias sin tres puntos colineales.")
    area = float(cv2.contourArea(cv2.convexHull(w.astype(np.float32))))
    if area < area_min_m2:
        raise ValueError(f"Correspondencias poco distribuidas: área de envolvente {area:.1f} m² < {area_min_m2} m².")
    return {"n": len(w), "area_envolvente_m2": round(area, 2), "triples_colineales": len(triples_colineales),
            "subconjunto_no_degenerado": list(bueno)}


def _refinar_con_rectas(H0, img, w, lineas):
    """Mínimos cuadrados (metros) con puntos inliers y restricciones punto-sobre-recta."""
    from scipy.optimize import least_squares

    def residuos(h):
        H = np.append(h, 1.0).reshape(3, 3)
        r = [(proyectar(H, img) - w).ravel()]
        if lineas:
            p = proyectar(H, [[l["u"], l["v"]] for l in lineas])
            r.append(np.array([p[i, 0 if l["tipo"] == "linea_x" else 1] - l["valor"] for i, l in enumerate(lineas)]))
        return np.concatenate(r)

    H0 = H0 / H0[2, 2]
    sol = least_squares(residuos, H0.ravel()[:8], method="lm")
    return np.append(sol.x, 1.0).reshape(3, 3)


def estimar_homografia(imagen, mundo, umbral_ransac_m: float = 0.5, lineas: list | None = None) -> dict:
    """Estima H imagen→pista. Con más de 4 puntos usa RANSAC.

    El umbral de RANSAC se expresa en METROS porque cv2.findHomography mide el error de
    reproyección en el sistema de destino, que aquí es la pista.
    lineas: restricciones opcionales {u, v, tipo: linea_x|linea_y, valor} (un píxel que está sobre una
    línea de la pista con x o y conocida). Si se dan, H se refina por mínimos cuadrados en metros con
    los puntos inliers y estas restricciones.
    """
    img = np.asarray(imagen, dtype=np.float64).reshape(-1, 2)
    w = np.asarray(mundo, dtype=np.float64).reshape(-1, 2)
    dist = verificar_distribucion(w)
    if len(img) == 4:
        H, mask = cv2.findHomography(img, w, 0)
        metodo = "exacto_4_puntos"
    else:
        H, mask = cv2.findHomography(img, w, cv2.RANSAC, ransacReprojThreshold=umbral_ransac_m,
                                     maxIters=5000, confidence=0.999)
        metodo = f"RANSAC (umbral {umbral_ransac_m} m)"
    if H is None:
        raise ValueError("OpenCV no pudo estimar la homografía con estas correspondencias.")
    inl = mask.ravel().astype(bool)
    if inl.sum() < 4:
        raise ValueError("RANSAC dejó menos de 4 inliers.")
    if inl.sum() > 4 and not inl.all():
        # Reajuste por mínimos cuadrados solo con inliers.
        H, _ = cv2.findHomography(img[inl], w[inl], 0)
    res_lineas = []
    if lineas:
        H = _refinar_con_rectas(H, img[inl], w[inl], lineas)
        metodo += f" + refinamiento con {len(lineas)} restricciones de recta"
        p = proyectar(H, [[l["u"], l["v"]] for l in lineas])
        res_lineas = [float(abs(p[i, 0 if l["tipo"] == "linea_x" else 1] - l["valor"])) for i, l in enumerate(lineas)]
    H = H / H[2, 2]
    res = np.linalg.norm(proyectar(H, img) - w, axis=1)
    return {"H": H, "inliers": inl, "residuos_m": res, "residuos_lineas_m": res_lineas, "metodo": metodo,
            "distribucion": dist, "rmse_inliers_m": float(np.sqrt(np.mean(np.r_[res[inl], res_lineas] ** 2)))}


def error_reserva(H: np.ndarray, ref: dict) -> float:
    """Error en metros de una referencia reservada.

    Tipos: punto (x_m, y_m conocidos) -> distancia euclídea; linea_x (solo x conocido) -> |x - x0|;
    linea_y (solo y conocido) -> |y - y0|; circulo (centro y radio) -> | |p - c| - r |.
    """
    x, y = proyectar(H, [[ref["u"], ref["v"]]])[0]
    tipo = ref.get("tipo", "punto")
    if tipo == "punto":
        return distancia_m(x, y, ref["x_m"], ref["y_m"])
    if tipo == "linea_x":
        return abs(x - ref["x_m"])
    if tipo == "linea_y":
        return abs(y - ref["y_m"])
    if tipo == "circulo":
        return abs(distancia_m(x, y, ref["cx_m"], ref["cy_m"]) - ref["r_m"])
    raise ValueError(f"Tipo de referencia desconocido: {tipo}")


# --------------------------------------------------------------------------------------------
# Movimiento de cámara entre fotogramas
# --------------------------------------------------------------------------------------------

def mascara_fondo(shape, cajas, zonas_excluidas, margen: int = 10) -> np.ndarray:
    """Máscara de píxeles válidos para seguir la cámara: excluye jugadores, árbitros, puck
    (cajas con margen) y las zonas del gráfico de TV indicadas en la calibración."""
    h, w = shape[:2]
    m = np.full((h, w), 255, np.uint8)
    for x1, y1, x2, y2 in zonas_excluidas:
        m[int(y1):int(y2), int(x1):int(x2)] = 0
    for x1, y1, x2, y2 in cajas:
        m[max(0, int(y1) - margen):min(h, int(y2) + margen), max(0, int(x1) - margen):min(w, int(x2) + margen)] = 0
    return m


def movimiento_camara(gris_prev, gris, mascara_prev, max_puntos: int = 1000) -> dict:
    """Homografía M que lleva píxeles del fotograma actual al anterior (actual → anterior).

    Para una cámara de TV que gira y hace zoom desde un punto fijo, el movimiento de cualquier
    punto estático de la escena se describe con una homografía, por eso se usan esquinas del hielo,
    de las marcas y de las bandas, excluyendo jugadores, puck y gráficos de TV.
    """
    p0 = cv2.goodFeaturesToTrack(gris_prev, max_puntos, 0.01, 10, mask=mascara_prev, blockSize=7)
    if p0 is None or len(p0) < 8:
        return {"M": None, "n": 0, "inliers": 0, "ratio": 0.0, "residuo_px": float("nan")}
    p1, st, _ = cv2.calcOpticalFlowPyrLK(gris_prev, gris, p0, None, winSize=(21, 21), maxLevel=3)
    # Comprobación ida y vuelta para descartar seguimientos inestables.
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gris, gris_prev, p1, None, winSize=(21, 21), maxLevel=3)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(p0 - p0r, axis=2).ravel() < 1.0)
    if ok.sum() < 8:
        return {"M": None, "n": int(ok.sum()), "inliers": 0, "ratio": 0.0, "residuo_px": float("nan")}
    a, b = p1[ok].reshape(-1, 2), p0[ok].reshape(-1, 2)
    M, mask = cv2.findHomography(a, b, cv2.RANSAC, 1.5, maxIters=3000, confidence=0.999)
    if M is None:
        return {"M": None, "n": int(ok.sum()), "inliers": 0, "ratio": 0.0, "residuo_px": float("nan")}
    inl = mask.ravel().astype(bool)
    res = np.linalg.norm(proyectar(M, a[inl]) - b[inl], axis=1)
    return {"M": M, "n": int(ok.sum()), "inliers": int(inl.sum()), "ratio": float(inl.mean()),
            "residuo_px": float(np.median(res))}


def encadenar(H_clave: np.ndarray, movimientos: dict, k: int, t: int) -> np.ndarray:
    """H del fotograma t a partir de la calibración del fotograma clave k.

    movimientos[i] lleva píxeles del fotograma i al i-1. Para t > k se encadenan M_{k+1}…M_t;
    para t < k se encadenan las inversas de M_{t+1}…M_k.
    """
    A = np.eye(3)
    if t > k:
        for i in range(t, k, -1):
            A = movimientos[i] @ A
    elif t < k:
        for i in range(t + 1, k + 1):
            A = np.linalg.inv(movimientos[i]) @ A
    H = H_clave @ A
    return H / H[2, 2]


def mascara_lineas(img_bgr) -> np.ndarray:
    """Píxeles de líneas pintadas en el hielo: estructuras finas más oscuras que el fondo local
    (las líneas rojas lejanas se ven casi grises) o con tinte rojo/azul."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)
    fondo = cv2.medianBlur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), 21).astype(np.int16)
    b, gg, r = [img_bgr[..., i].astype(np.int16) for i in range(3)]
    claro = fondo > 140  # solo sobre hielo/bandas claras
    return claro & (((fondo - g) > 6) | ((b - r) > 15) | ((r - np.maximum(gg, b)) > 8))


def puntuacion_alineacion(img_bgr, H: np.ndarray, polilineas, cajas, paso_m: float = 0.3,
                          radio_px: int = 3) -> dict:
    """Fracción de puntos de las líneas de la plantilla (proyectadas con H⁻¹) que caen sobre
    píxeles pintados de rojo o azul en el hielo. Se ignoran puntos fuera de la imagen o dentro
    de cajas de jugadores. Sirve para detectar una calibración desplazada."""
    h, w = img_bgr.shape[:2]
    pintado = mascara_lineas(img_bgr)
    pintado = cv2.dilate(pintado.astype(np.uint8), np.ones((2 * radio_px + 1, 2 * radio_px + 1), np.uint8)) > 0
    ocupado = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in cajas:
        ocupado[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)] = True
    total = aciertos = 0
    for color, pl in polilineas:
        if color == "banda":
            continue
        seg = []
        for a, b in zip(pl[:-1], pl[1:]):
            n = max(1, int(np.hypot(*(b - a)) / paso_m))
            seg.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
        pts = pista_a_imagen(H, np.vstack(seg))
        ok = np.isfinite(pts).all(1)
        pts = pts[ok]
        u, v = pts[:, 0].round().astype(int), pts[:, 1].round().astype(int)
        dentro = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v = u[dentro], v[dentro]
        libre = ~ocupado[v, u]
        u, v = u[libre], v[libre]
        total += len(u)
        aciertos += int(pintado[v, u].sum())
    return {"muestras": total, "puntuacion": aciertos / total if total else float("nan")}
