"""Calibración manual video → pista con fotogramas clave.

Subcomandos:
    extraer    guarda el fotograma de referencia de un instante del clip (PNG).
    marcar     interfaz OpenCV para hacer clic en marcas conocidas y guardar las correspondencias.
    verificar  ajusta la homografía de cada fotograma clave, reporta residuos y errores de las
               referencias reservadas en metros y guarda la plantilla superpuesta para revisión.

Ejemplos (desde la raíz del proyecto):
    .venv/bin/python -m src.calibracion_pista extraer --video videos/entrada/videoplayback.mp4 --frame 230 --salida ref_230.png
    .venv/bin/python -m src.calibracion_pista marcar --video videos/entrada/videoplayback.mp4 --frame 230 --calibracion calibraciones/mi_clip.json
    .venv/bin/python -m src.calibracion_pista verificar --calibracion calibraciones/videoplayback_0_15s.json --salida resultados/verificacion_calibracion
"""
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src import ROOT
from src.homografia import error_reserva, estimar_homografia, pista_a_imagen
from src.pista import Pista, cargar_pista

COLORES = {"roja": (40, 40, 230), "azul": (220, 120, 30), "area": (40, 40, 230), "banda": (0, 200, 255)}

# Los identificadores son las claves de los JSON y fijan el orden histórico del menú.
ETIQUETAS_MARCAS = {
    "apice_area_der": "Tip of right goal crease",
    "apice_area_izq": "Tip of left goal crease",
    "azul_der_banda_cercano": "Right blue line at near boards",
    "azul_der_banda_lejano": "Right blue line at far boards",
    "azul_izq_banda_cercano": "Left blue line at near boards",
    "azul_izq_banda_lejano": "Left blue line at far boards",
    "centro": "Center ice faceoff spot",
    "circulo_central_linea_central_cercano": "Near edge of center circle",
    "circulo_central_linea_central_lejano": "Far edge of center circle",
    "hash_der_cercano_exterior": "Outer hash marks on near right circle",
    "hash_der_cercano_interior": "Inner hash marks on near right circle",
    "hash_der_lejano_exterior": "Outer hash marks on far right circle",
    "hash_der_lejano_interior": "Inner hash marks on far right circle",
    "hash_izq_cercano_exterior": "Outer hash marks on near left circle",
    "hash_izq_cercano_interior": "Inner hash marks on near left circle",
    "hash_izq_lejano_exterior": "Outer hash marks on far left circle",
    "hash_izq_lejano_interior": "Inner hash marks on far left circle",
    "linea_central_banda_cercano": "Center line at near boards",
    "linea_central_banda_lejano": "Center line at far boards",
    "linea_gol_der_banda_cercano": "Right goal line at near boards",
    "linea_gol_der_banda_lejano": "Right goal line at far boards",
    "linea_gol_izq_banda_cercano": "Left goal line at near boards",
    "linea_gol_izq_banda_lejano": "Left goal line at far boards",
    "poste_der_cercano": "Near post of right goal",
    "poste_der_lejano": "Far post of right goal",
    "poste_izq_cercano": "Near post of left goal",
    "poste_izq_lejano": "Far post of left goal",
    "punto_neutral_der_cercano": "Near right neutral-zone faceoff spot",
    "punto_neutral_der_lejano": "Far right neutral-zone faceoff spot",
    "punto_neutral_izq_cercano": "Near left neutral-zone faceoff spot",
    "punto_neutral_izq_lejano": "Far left neutral-zone faceoff spot",
    "punto_zona_der_cercano": "Near right end-zone faceoff spot",
    "punto_zona_der_lejano": "Far right end-zone faceoff spot",
    "punto_zona_izq_cercano": "Near left end-zone faceoff spot",
    "punto_zona_izq_lejano": "Far left end-zone faceoff spot",
}


def ruta(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def leer_fotograma(video: Path, frame_id: int) -> np.ndarray:
    """Lectura secuencial (más fiable que posicionar en MP4 fragmentados)."""
    cap = cv2.VideoCapture(str(video))
    try:
        for i in range(frame_id + 1):
            ok, f = cap.read()
            if not ok:
                raise ValueError(f"No se pudo leer el fotograma {i} de {video}")
        return f
    finally:
        cap.release()


def refinar_punto_rojo(img: np.ndarray, u: float, v: float, radio: int = 30) -> tuple[float, float]:
    """Centroide del punto de faceoff rojo más cercano a (u, v) dentro de una ventana."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(u - radio)), max(0, int(v - radio)), min(w, int(u + radio)), min(h, int(v + radio))
    win = img[y0:y1, x0:x1].astype(np.int16)
    rojez = win[..., 2] - (win[..., 0] + win[..., 1]) / 2
    rojo = rojez > max(10.0, 0.5 * float(rojez.max()))  # umbral adaptativo: los puntos lejanos son tenues
    n, lab, stats, cent = cv2.connectedComponentsWithStats(rojo.astype(np.uint8))
    if n <= 1:
        return u, v
    c = min(range(1, n), key=lambda k: np.hypot(cent[k][0] + x0 - u, cent[k][1] + y0 - v) - 0.01 * stats[k, 4])
    return float(cent[c][0] + x0), float(cent[c][1] + y0)


def cargar_calibracion(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def calibrar_fotograma(kf: dict, pista: Pista, umbral_m: float) -> dict:
    """Ajusta H con los puntos de uso 'ajuste' y evalúa los de uso 'reserva' y las referencias."""
    marcas = pista.marcas()
    aj = [p for p in kf["puntos"] if p.get("uso", "ajuste") == "ajuste"]
    rectas = [r for r in kf.get("referencias", []) if r.get("uso") == "ajuste" and r["tipo"] in ("linea_x", "linea_y")]
    lineas = [{"u": r["u"], "v": r["v"], "tipo": r["tipo"], "valor": r["x_m"] if r["tipo"] == "linea_x" else r["y_m"]}
              for r in rectas]
    res = estimar_homografia([[p["u"], p["v"]] for p in aj], [marcas[p["marca"]] for p in aj], umbral_m, lineas or None)
    H = res["H"]
    reservas = []
    for p in kf["puntos"]:
        if p.get("uso") == "reserva":
            x, y = marcas[p["marca"]]
            reservas.append({"nombre": p["marca"], "tipo": "punto", "estado_marca": pista.estado_marca(p["marca"]),
                             "error_m": error_reserva(H, {"u": p["u"], "v": p["v"], "x_m": x, "y_m": y})})
    for r in kf.get("referencias", []):
        if r.get("uso") == "ajuste":
            continue
        reservas.append({"nombre": r.get("nota", r["tipo"]), "tipo": r["tipo"], "estado_marca": r.get("estado", "verificada"),
                         "error_m": error_reserva(H, r)})
    ajuste = [{"nombre": p["marca"], "residuo_m": float(r), "inlier": bool(i), "estado_marca": pista.estado_marca(p["marca"])}
              for p, r, i in zip(aj, res["residuos_m"], res["inliers"])]
    ajuste += [{"nombre": r.get("nota", r["tipo"]) + " (recta)", "residuo_m": e, "inlier": True,
                "estado_marca": r.get("estado", "verificada")} for r, e in zip(rectas, res["residuos_lineas_m"])]
    return {"frame_id": kf["frame_id"], "H": H, "metodo": res["metodo"], "distribucion": res["distribucion"],
            "rmse_inliers_m": res["rmse_inliers_m"], "ajuste": ajuste, "reservas": reservas}


def dibujar_plantilla(img: np.ndarray, H: np.ndarray, pista: Pista, alpha: float = 0.75, grosor: int = 2) -> np.ndarray:
    """Superpone las líneas de la plantilla usando la transformación inversa (pista → video)."""
    capa = img.copy()
    h, w = img.shape[:2]
    for color, pl in pista.polilineas():
        dens = []
        for a, b in zip(pl[:-1], pl[1:]):
            n = max(2, int(np.hypot(*(b - a)) / 0.5))
            dens.append(a + (b - a) * np.linspace(0, 1, n)[:, None])
        p = pista_a_imagen(H, np.vstack(dens))  # descarta puntos detrás de la cámara
        ok = np.isfinite(p).all(1)
        segs, cur = [], []
        for q, valido in zip(p, ok):
            if valido and -w <= q[0] <= 2 * w and -h <= q[1] <= 2 * h:
                cur.append(q)
            elif cur:
                segs.append(cur)
                cur = []
        if cur:
            segs.append(cur)
        for s in segs:
            if len(s) > 1:
                cv2.polylines(capa, [np.round(np.array(s)).astype(np.int32)], False, COLORES[color], grosor, cv2.LINE_AA)
    for x, y in pista.puntos_faceoff():
        q = pista_a_imagen(H, [[x, y]])[0]
        if np.isfinite(q).all() and 0 <= q[0] < w and 0 <= q[1] < h:
            cv2.circle(capa, tuple(np.round(q).astype(int)), 6, (40, 40, 230), 2, cv2.LINE_AA)
    return cv2.addWeighted(capa, alpha, img, 1 - alpha, 0)


def dibujar_correspondencias(img: np.ndarray, kf: dict, H: np.ndarray, pista: Pista) -> np.ndarray:
    """Marca los puntos clicados (verde = ajuste, magenta = reserva) y su posición reproyectada."""
    out = img.copy()
    marcas = pista.marcas()
    for p in kf["puntos"]:
        dibujar_marca(out, p)
        q = pista_a_imagen(H, [marcas[p["marca"]]])[0]
        if np.isfinite(q).all():
            cv2.drawMarker(out, tuple(np.round(q).astype(int)), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
    for r in kf.get("referencias", []):
        cv2.drawMarker(out, (int(r["u"]), int(r["v"])), (255, 0, 255), cv2.MARKER_DIAMOND, 14, 2)
    return out


def dibujar_marca(img: np.ndarray, punto: dict) -> None:
    x, y = int(punto["u"]), int(punto["v"])
    color = (0, 220, 0) if punto.get("uso", "ajuste") == "ajuste" else (255, 0, 255)
    etiqueta = ETIQUETAS_MARCAS[punto["marca"]]
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    escala = 0.65
    (ancho, alto), _ = cv2.getTextSize(etiqueta, fuente, escala, 1)
    origen = (max(2, min(x + 10, img.shape[1] - ancho - 3)), max(alto + 2, y - 10))
    cv2.circle(img, (x, y), 8, color, 2, cv2.LINE_AA)
    cv2.putText(img, etiqueta, origen, fuente, escala, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, etiqueta, origen, fuente, escala, color, 1, cv2.LINE_AA)


# --------------------------------------------------------------------------------------------
# Interfaz de clics
# --------------------------------------------------------------------------------------------

def marcar(video: Path, frame_id: int, salida: Path, pista: Pista) -> None:
    """Teclas: n/p cambia de marca, clic izquierdo fija la marca actual, r alterna ajuste/reserva,
    f refina al centroide del punto rojo, u deshace, s guarda, q sale."""
    img = leer_fotograma(video, frame_id)
    nombres = sorted(pista.marcas())
    datos = cargar_calibracion(salida) if salida.exists() else {
        "video": str(video), "pista": "config/pista_nhl.json", "umbral_ransac_m": 0.5,
        "zonas_excluidas_px": [[0, 0, img.shape[1], 165]], "fotogramas_clave": []}
    kf = next((k for k in datos["fotogramas_clave"] if k["frame_id"] == frame_id), None)
    if kf is None:
        kf = {"frame_id": frame_id, "rol": "calibracion", "puntos": [], "referencias": []}
        datos["fotogramas_clave"].append(kf)
    estado = {"i": 0, "uso": "ajuste"}

    def clic(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            kf["puntos"] = [p for p in kf["puntos"] if p["marca"] != nombres[estado["i"]]]
            kf["puntos"].append({"marca": nombres[estado["i"]], "u": float(x), "v": float(y), "uso": estado["uso"]})

    ventana = "Rink calibration"
    cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(ventana, clic)
    while True:
        vis = img.copy()
        for p in kf["puntos"]:
            dibujar_marca(vis, p)
        etiqueta = ETIQUETAS_MARCAS[nombres[estado["i"]]]
        uso = "fit" if estado["uso"] == "ajuste" else "check"
        cv2.rectangle(vis, (0, vis.shape[0] - 52), (vis.shape[1], vis.shape[0]), (0, 0, 0), -1)
        cv2.putText(vis, f"[{estado['i'] + 1}/{len(nombres)}] {etiqueta}  |  Use: {uso}",
                    (10, vis.shape[0] - 31), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, "n/p: next/previous  click: mark  r: fit/check  f: refine  u: undo  s: save  q: quit",
                    (10, vis.shape[0] - 9), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(ventana, vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("n"):
            estado["i"] = (estado["i"] + 1) % len(nombres)
        elif k == ord("p"):
            estado["i"] = (estado["i"] - 1) % len(nombres)
        elif k == ord("r"):
            estado["uso"] = "reserva" if estado["uso"] == "ajuste" else "ajuste"
        elif k == ord("u") and kf["puntos"]:
            kf["puntos"].pop()
        elif k == ord("f") and kf["puntos"]:
            p = kf["puntos"][-1]
            p["u"], p["v"] = refinar_punto_rojo(img, p["u"], p["v"])
        elif k == ord("s"):
            salida.parent.mkdir(parents=True, exist_ok=True)
            salida.write_text(json.dumps(datos, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Guardado: {salida}")
        elif k == ord("q"):
            break
    cv2.destroyAllWindows()


def verificar(calibracion: Path, salida: Path) -> list[dict]:
    datos = cargar_calibracion(calibracion)
    pista = cargar_pista(ruta(datos.get("pista", "config/pista_nhl.json")))
    video = ruta(datos["video"])
    salida.mkdir(parents=True, exist_ok=True)
    out = []
    for kf in datos["fotogramas_clave"]:
        if kf.get("rol", "calibracion") != "calibracion":
            continue  # los de validación se evalúan con la homografía propagada (src.proyeccion_tactica)
        r = calibrar_fotograma(kf, pista, datos.get("umbral_ransac_m", 0.5))
        img = leer_fotograma(video, kf["frame_id"])
        vis = dibujar_correspondencias(dibujar_plantilla(img, r["H"], pista), kf, r["H"], pista)
        cv2.imwrite(str(salida / f"plantilla_frame_{kf['frame_id']:06d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"frame {kf['frame_id']} ({kf.get('rol', 'calibracion')}): {r['metodo']}, RMSE ajuste {r['rmse_inliers_m']:.3f} m")
        for a in r["ajuste"]:
            print(f"   ajuste  {a['nombre']:<40} residuo {a['residuo_m']:.3f} m  inlier={a['inlier']}")
        for a in r["reservas"]:
            print(f"   reserva {a['nombre']:<40} error   {a['error_m']:.3f} m  ({a['tipo']}, {a['estado_marca']})")
        out.append(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extraer")
    e.add_argument("--video", required=True)
    e.add_argument("--frame", type=int, required=True)
    e.add_argument("--salida", required=True)
    m = sub.add_parser("marcar")
    m.add_argument("--video", required=True)
    m.add_argument("--frame", type=int, required=True)
    m.add_argument("--calibracion", required=True)
    v = sub.add_parser("verificar")
    v.add_argument("--calibracion", required=True)
    v.add_argument("--salida", required=True)
    a = ap.parse_args()
    if a.cmd == "extraer":
        Path(a.salida).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.salida, leer_fotograma(ruta(a.video), a.frame))
        print(a.salida)
    elif a.cmd == "marcar":
        marcar(ruta(a.video), a.frame, ruta(a.calibracion), cargar_pista())
    else:
        verificar(ruta(a.calibracion), ruta(a.salida))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
