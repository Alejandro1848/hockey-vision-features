"""Prueba de concepto: posiciones de jugadores en metros sobre una pista 2D vista desde arriba.

Reutiliza detecciones.csv (no vuelve a ejecutar YOLO), calibra con fotogramas clave, sigue la
cámara entre ellos con marcas fijas del hielo y de las bandas, asigna track_id, proyecta el punto
de contacto con el hielo (centro inferior de la caja) y calcula la distancia entre dos IDs.
El puck (una detección por fotograma, la de mayor confianza) se proyecta desde el centro de su caja
y se guarda en trayectorias.csv con track_id = -1 y rol = "puck".

Uso (desde la raíz del proyecto):
    .venv/bin/python -m src.proyeccion_tactica \
        --resultados resultados/videoplayback_640 \
        --calibracion calibraciones/videoplayback_0_15s.json \
        --inicio-s 0 --fin-s 15 [--ids 12 30] [--salida resultados/videoplayback_640/tactica_0-15s]

Repetir con otros dos IDs sin recalcular cámara ni seguimiento:
    .venv/bin/python -m src.proyeccion_tactica --resultados resultados/videoplayback_640 \
        --calibracion calibraciones/videoplayback_0_15s.json --inicio-s 0 --fin-s 15 \
        --reusar resultados/videoplayback_640/tactica_0-15s --ids 7 30 --salida resultados/videoplayback_640/tactica_0-15s_ids7_30
"""
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import math
import shlex
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import ROOT
from src.calibracion_pista import calibrar_fotograma, cargar_calibracion, dibujar_plantilla, ruta
from src.homografia import (distancia_m, encadenar, error_reserva, estimar_homografia, imagen_a_pista,
                            mascara_fondo, mascara_hielo, movimiento_camara, proyectar, puntuacion_alineacion)
from src.pista import Pista, cargar_pista
from src.seguimiento import seguir

CLASES_CAJA = ("player", "goalie", "referee", "puck")
COL_A, COL_B = (0, 140, 255), (255, 200, 0)   # BGR: naranja (A) y cian (B)
COL_PUCK = (255, 0, 255)                         # BGR: magenta


# --------------------------------------------------------------------------------------------
# Prueba sintética (geometría conocida)
# --------------------------------------------------------------------------------------------

def camara_sintetica() -> np.ndarray:
    """Homografía pista→imagen de una cámara de TV simulada (lateral, elevada)."""
    K = np.array([[1500.0, 0, 960], [0, 1500.0, 540], [0, 0, 1]])
    C = np.array([0.0, -32.0, 16.0])
    objetivo = np.array([6.0, 0.0, 0.0])
    z = (objetivo - C) / np.linalg.norm(objetivo - C)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    t = -R @ C
    return K @ np.column_stack([R[:, 0], R[:, 1], t])


def prueba_sintetica(pista: Pista) -> dict:
    G = camara_sintetica()                         # pista → imagen (verdad conocida)
    m = pista.marcas()
    nombres = ["punto_neutral_izq_lejano", "punto_neutral_der_lejano", "punto_neutral_izq_cercano",
               "punto_neutral_der_cercano", "linea_central_banda_lejano", "punto_zona_der_lejano",
               "punto_zona_izq_cercano", "azul_der_banda_lejano"]
    mundo = np.array([m[n] for n in nombres])
    img = proyectar(G, mundo)
    r = {}
    est = estimar_homografia(img, mundo, 0.5)
    H = est["H"]
    a, b = np.array([1.0, 2.0]), np.array([4.0, 6.0])  # separados 3 m en X y 4 m en Y
    ia, ib = proyectar(G, [a, b])
    pa, pb = proyectar(H, [ia, ib])
    r["recupera_punto_A_m"] = pa.round(6).tolist()
    r["recupera_punto_B_m"] = pb.round(6).tolist()
    r["distancia_3_4_m"] = round(distancia_m(*pa, *pb), 6)
    r["error_max_marcas_m"] = float(est["residuos_m"].max())
    # Dirección: H lleva imagen→pista. Usar la inversa (pista→imagen) daría píxeles, no metros.
    inv_mal = proyectar(np.linalg.inv(H), [ia])[0]
    r["direccion_correcta"] = bool(np.allclose(pa, a, atol=1e-6) and not np.allclose(inv_mal, a, atol=1.0))
    # Escala: 1 m en la pista debe medir 1 m tras ida y vuelta por la imagen.
    i0, i1 = proyectar(G, [[0, 0], [1, 0]])
    p0, p1 = proyectar(H, [i0, i1])
    r["escala_1m_m"] = round(float(np.linalg.norm(p1 - p0)), 6)
    # RANSAC: una correspondencia desplazada 2 m en X y 2 m en Y debe salir como outlier (umbral 0.5 m).
    malo = mundo.copy(); malo[2] += [2.0, 2.0]
    est2 = estimar_homografia(img, malo, 0.5)
    r["ransac_detecta_outlier"] = bool(not est2["inliers"][2] and est2["inliers"].sum() == len(mundo) - 1)
    r["ransac_rmse_inliers_m"] = float(est2["rmse_inliers_m"])
    # Referencia reservada (no entra al ajuste) con ruido gaussiano de 1 px en los puntos de ajuste.
    rng = np.random.default_rng(0)
    est3 = estimar_homografia(img[:7] + rng.normal(0, 1.0, (7, 2)), mundo[:7], 0.5)
    x8, y8 = mundo[7]
    r["error_reserva_ruido_1px_m"] = round(error_reserva(est3["H"], {"u": img[7, 0], "v": img[7, 1], "x_m": x8, "y_m": y8}), 4)
    # Propagación: la cámara gira (traslación de 25 px y zoom 1.02 por fotograma) durante 10 fotogramas.
    S = np.array([[1.02, 0, -25.0], [0, 1.02, -8.0], [0, 0, 1]])  # fotograma t-1 → t
    movs = {t: np.linalg.inv(S) for t in range(1, 11)}            # t → t-1
    Gt = np.linalg.matrix_power(S, 10) @ G
    Ht = encadenar(H, movs, 0, 10)
    q = proyectar(Gt, [a])
    r["propagacion_error_m"] = float(np.linalg.norm(proyectar(Ht, q)[0] - a))
    # Configuración degenerada: 4 puntos colineales deben rechazarse.
    try:
        estimar_homografia(img[:4], np.array([[0, 0], [1, 0], [2, 0], [3, 0.0]]))
        r["rechaza_colineales"] = False
    except ValueError:
        r["rechaza_colineales"] = True
    r["superada"] = bool(abs(r["distancia_3_4_m"] - 5) < 1e-6 and r["direccion_correcta"] and abs(r["escala_1m_m"] - 1) < 1e-6
                         and r["ransac_detecta_outlier"] and r["propagacion_error_m"] < 1e-6 and r["rechaza_colineales"])
    return r


# --------------------------------------------------------------------------------------------
# Pipeline real
# --------------------------------------------------------------------------------------------

def leer_clip(video: Path, f0: int, f1: int):
    """Generador secuencial (frame_id, imagen) para f0 <= frame_id < f1."""
    cap = cv2.VideoCapture(str(video))
    try:
        i = 0
        while i < f1:
            ok, img = cap.read()
            if not ok:
                break
            if i >= f0:
                yield i, img
            i += 1
    finally:
        cap.release()


def cajas_de(det: pd.DataFrame, t: int, clases=CLASES_CAJA) -> list:
    d = det[(det.frame_id == t) & det.class_name.isin(clases)]
    return d[["x1", "y1", "x2", "y2"]].to_numpy().tolist()


PUCK_TRACK_ID = -1   # el puck no se sigue con el tracker: una sola fila por fotograma con este track_id


def puck_por_fotograma(det: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Una detección de puck por fotograma (la de mayor confianza). Devuelve (filas, descartadas)."""
    p = det[det.class_name == "puck"]
    mejor = p.sort_values(["frame_id", "confidence"], ascending=[True, False]).drop_duplicates("frame_id")
    return mejor, len(p) - len(mejor)


def proyectar_puck(det: pd.DataFrame, Hs: dict, cal_df: pd.DataFrame, pista: Pista, ts: pd.Series) -> tuple[pd.DataFrame, int]:
    """Filas de puck con el mismo esquema que trayectorias.csv.

    El puck está sobre el hielo (≈2.5 cm de alto), así que se proyecta el CENTRO de la caja, no el
    centro inferior que se usa para los patinadores. Si el puck va por el aire, la posición es errónea."""
    mejor, descartadas = puck_por_fotograma(det)
    cols = ["timestamp_s", "frame_id", "track_id", "rol", "clase", "confianza", "u_px", "v_px", "x_m", "y_m",
            "calibration_valid", "dentro_pista", "x1", "y1", "x2", "y2"]
    filas = []
    for r in mejor.itertuples():
        tt = int(r.frame_id)
        u, v = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
        x = y = float("nan")
        valido = int(tt in Hs and tt in cal_df.index and cal_df.at[tt, "calibration_valid"] == 1)
        if valido:
            x, y = imagen_a_pista(Hs[tt], [[u, v]])[0]
        dentro = int(valido and bool(np.isfinite(x)) and pista.contiene(x, y, 1.0))
        filas.append({"timestamp_s": ts.get(tt, float("nan")), "frame_id": tt, "track_id": PUCK_TRACK_ID, "rol": "puck",
                      "clase": "puck", "confianza": float(r.confidence), "u_px": u, "v_px": v, "x_m": x, "y_m": y,
                      "calibration_valid": valido, "dentro_pista": dentro, "x1": r.x1, "y1": r.y1, "x2": r.x2, "y2": r.y2})
    return pd.DataFrame(filas, columns=cols), descartadas


def tramos(serie: pd.Series, ts: pd.Series) -> list[dict]:
    """Intervalos contiguos con el mismo valor de una serie categórica."""
    out, ini, prev = [], None, None
    for i, v in enumerate(serie.tolist() + [None]):
        if v != prev:
            if prev is not None:
                out.append({"valor": prev, "desde_frame": int(serie.index[ini]), "hasta_frame": int(serie.index[i - 1]),
                            "desde_s": round(float(ts.iloc[ini]), 3), "hasta_s": round(float(ts.iloc[i - 1]), 3),
                            "fotogramas": i - ini})
            ini, prev = i, v
    return out


def calcular_camara(video, f0, f1, det, zonas, min_inliers, min_ratio, usar_hielo=True):
    movs, stats = {}, []
    prev = None
    for t, img in leer_clip(video, f0, f1):
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        m = mascara_fondo(img.shape, cajas_de(det, t), zonas)
        hielo = mascara_hielo(img) if usar_hielo else None
        if hielo is not None:
            m = cv2.bitwise_and(m, hielo)
        if prev is not None:
            r = movimiento_camara(prev[0], gris, prev[1])
            corte = r["M"] is None or r["inliers"] < min_inliers or r["ratio"] < min_ratio
            movs[t] = None if corte else r["M"]
            desp = float("nan")
            if r["M"] is not None:
                c = np.array([[960, 700], [300, 900], [1600, 900]], float)
                desp = float(np.mean(np.linalg.norm(proyectar(r["M"], c) - c, axis=1)))
            stats.append({"frame_id": t, "inliers_camara": r["inliers"], "ratio_camara": round(r["ratio"], 3),
                          "residuo_camara_px": round(r["residuo_px"], 3), "desplazamiento_camara_px": round(desp, 2),
                          "corte": bool(corte)})
        else:
            stats.append({"frame_id": t, "inliers_camara": 0, "ratio_camara": float("nan"), "residuo_camara_px": float("nan"),
                          "desplazamiento_camara_px": float("nan"), "corte": True})
        prev = (gris, m)
    return movs, pd.DataFrame(stats).set_index("frame_id")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resultados", required=True, help="carpeta con detecciones.csv y metricas.json")
    ap.add_argument("--calibracion", required=True)
    ap.add_argument("--video", help="por defecto, el de la calibración")
    ap.add_argument("--inicio-s", type=float, default=0.0)
    ap.add_argument("--fin-s", type=float, default=15.0)
    ap.add_argument("--ids", type=int, nargs=2, metavar=("A", "B"), help="track_id de los jugadores A y B")
    ap.add_argument("--salida", help="carpeta nueva de salida")
    ap.add_argument("--reusar", help="carpeta de una ejecución previa: reutiliza cámara, calibración y trayectorias")
    ap.add_argument("--umbral-alineacion", type=float, default=0.5,
                    help="fracción mínima de la puntuación de alineación del fotograma clave de origen")
    ap.add_argument("--min-inliers-camara", type=int, default=40)
    ap.add_argument("--min-ratio-camara", type=float, default=0.30)
    ap.add_argument("--sin-video", action="store_true")
    a = ap.parse_args()
    t_inicio = time.perf_counter()
    tiempos = {}

    res_dir = ruta(a.resultados)
    calib = cargar_calibracion(ruta(a.calibracion))
    pista = cargar_pista(ruta(calib.get("pista", "config/pista_nhl.json")))
    video = ruta(a.video or calib["video"])
    meta = json.loads((res_dir / "metricas.json").read_text())
    fps = float(meta["source_fps"])
    W, Hh = meta["resolution"]
    f0, f1 = int(math.ceil(a.inicio_s * fps - 1e-9)), int(math.ceil(a.fin_s * fps - 1e-9))
    etiqueta = f"{a.inicio_s:g}-{a.fin_s:g}s"
    salida = ruta(a.salida) if a.salida else res_dir / (f"tactica_{etiqueta}" + (f"_ids{a.ids[0]}_{a.ids[1]}" if a.ids else ""))
    salida.mkdir(parents=True, exist_ok=False)  # nunca sobrescribir resultados
    comando = "cd " + shlex.quote(str(ROOT)) + " && .venv/bin/python -m src.proyeccion_tactica " + " ".join(shlex.quote(x) for x in sys.argv[1:])
    (salida / "comando.txt").write_text(comando + "\n", encoding="utf-8")
    shutil.copyfile(ruta(a.calibracion), salida / "calibracion_usada.json")

    t = time.perf_counter()
    det = pd.read_csv(res_dir / "detecciones.csv")
    det = det[(det.frame_id >= f0) & (det.frame_id < f1)].copy()
    ts_frame = det.groupby("frame_id")["timestamp_seconds"].first()
    frames = list(range(f0, f1))
    ts = pd.Series([float(ts_frame.get(i, i / fps)) for i in frames], index=frames)
    tiempos["lectura_detecciones_s"] = time.perf_counter() - t

    sint = prueba_sintetica(pista)
    claves = [k for k in calib["fotogramas_clave"] if f0 <= k["frame_id"] < f1]
    calibs = {k["frame_id"]: calibrar_fotograma(k, pista, calib.get("umbral_ransac_m", 0.5))
              for k in claves if k.get("rol", "calibracion") == "calibracion"}

    if a.reusar:
        prev_dir = ruta(a.reusar)
        cal_df = pd.read_csv(prev_dir / "calibracion_por_fotograma.csv").set_index("frame_id")
        tray = pd.read_csv(prev_dir / "trayectorias.csv")
        Hs = {int(i): r[[f"h{j}" for j in range(9)]].to_numpy(float).reshape(3, 3)
              for i, r in cal_df.iterrows() if not np.isnan(r["h0"])}
        validacion = json.loads((prev_dir / "reporte.json").read_text())["calibracion"]
        tiempos["reutilizado_de"] = str(prev_dir)
    else:
        # 1) Movimiento de cámara entre fotogramas consecutivos y cortes de toma.
        t = time.perf_counter()
        movs, cam = calcular_camara(video, f0, f1, det, calib.get("zonas_excluidas_px", []),
                                    a.min_inliers_camara, a.min_ratio_camara)
        tiempos["movimiento_camara_s"] = time.perf_counter() - t
        cortes = set(cam.index[cam.corte])
        toma = cam.corte.cumsum()
        # 2) Candidatas por fotograma: propagación desde el fotograma clave anterior y el siguiente de la misma toma.
        candidatas = {}
        for tt in frames:
            ks = sorted(k for k in calibs if toma[k] == toma[tt])
            ant = [k for k in ks if k <= tt]
            sig = [k for k in ks if k >= tt]
            elegidas = sorted({*(ant[-1:]), *(sig[:1])})
            if elegidas:
                candidatas[tt] = {k: encadenar(calibs[k]["H"], movs, k, tt) for k in elegidas}
        # 3) Comprobación de alineación después de propagar: se elige la candidata cuyas líneas proyectadas
        #    coinciden mejor con las líneas pintadas del hielo.
        t = time.perf_counter()
        Hs, origen, alineacion, alin_cands = {}, {}, {}, {}
        polil = pista.polilineas()
        for tt, img in leer_clip(video, f0, f1):
            if tt in candidatas:
                cajas = cajas_de(det, tt)
                sc = {k: puntuacion_alineacion(img, H, polil, cajas)["puntuacion"] for k, H in candidatas[tt].items()}
                k = max(sc, key=lambda k: -1 if np.isnan(sc[k]) else sc[k])
                Hs[tt], origen[tt], alineacion[tt] = candidatas[tt][k], k, sc[k]
                alin_cands[tt] = sc
        tiempos["alineacion_s"] = time.perf_counter() - t
        filas = []
        for tt in frames:
            motivo = ""
            if tt not in Hs:
                motivo = "sin_fotograma_clave_en_la_toma"
            else:
                ref = alineacion.get(origen[tt], float("nan"))
                if not (alineacion.get(tt, 0) >= a.umbral_alineacion * ref):
                    motivo = "alineacion_baja"
            H = Hs.get(tt, np.full((3, 3), np.nan))
            filas.append({"frame_id": tt, "timestamp_s": ts[tt], "toma": int(toma[tt]), "corte": bool(cam.at[tt, "corte"]),
                          "fotograma_clave": origen.get(tt, ""), "fotogramas_desde_clave": (tt - origen[tt]) if tt in origen else "",
                          "calibration_valid": int(motivo == ""), "motivo": motivo,
                          "alineacion": round(alineacion.get(tt, float("nan")), 4),
                          "alineacion_candidatas": json.dumps({str(k): round(v, 3) for k, v in alin_cands.get(tt, {}).items()}),
                          **{c: cam.at[tt, c] for c in ("inliers_camara", "ratio_camara", "residuo_camara_px", "desplazamiento_camara_px")},
                          **{f"h{j}": H.ravel()[j] for j in range(9)}})
        cal_df = pd.DataFrame(filas).set_index("frame_id")
        cal_df.to_csv(salida / "calibracion_por_fotograma.csv")
        # 4) Validación: fotogramas clave de validación y deriva entre fotogramas clave de calibración.
        validacion = {"fotogramas_clave": [], "deriva_entre_claves": []}
        marcas = pista.marcas()
        for k, c in calibs.items():
            validacion["fotogramas_clave"].append({
                "frame_id": k, "rol": "calibracion", "metodo": c["metodo"], "rmse_ajuste_m": round(c["rmse_inliers_m"], 4),
                "distribucion": c["distribucion"], "ajuste": c["ajuste"], "reservas": c["reservas"],
                "alineacion": round(alineacion.get(k, float("nan")), 4)})
        for kf in claves:
            k = kf["frame_id"]
            if kf.get("rol") == "validacion":
                errs = []
                for p in kf["puntos"]:
                    if k in Hs:
                        x, y = marcas[p["marca"]]
                        errs.append({"nombre": p["marca"], "tipo": "punto", "estado_marca": pista.estado_marca(p["marca"]),
                                     "error_m": error_reserva(Hs[k], {"u": p["u"], "v": p["v"], "x_m": x, "y_m": y})})
                for rr in kf.get("referencias", []):
                    if k in Hs:
                        errs.append({"nombre": rr.get("nota", rr["tipo"]), "tipo": rr["tipo"], "estado_marca": rr.get("estado", "verificada"),
                                     "error_m": error_reserva(Hs[k], rr)})
                validacion["fotogramas_clave"].append({
                    "frame_id": k, "rol": "validacion", "propagada_desde": origen.get(k), "fotogramas_desde_clave": (k - origen[k]) if k in origen else None,
                    "calibration_valid": int(cal_df.at[k, "calibration_valid"]), "reservas": errs,
                    "alineacion": round(alineacion.get(k, float("nan")), 4)})
        # Consistencia entre fotogramas clave CONSECUTIVOS de la misma toma: se propaga la calibración de uno
        # al otro y se mide el error en las marcas del segundo (incluye deriva y extrapolación de la homografía).
        orden = sorted(calibs)
        pares = [(a_, b_) for a_, b_ in zip(orden[:-1], orden[1:]) if toma[a_] == toma[b_]]
        kf_por_id = {kf["frame_id"]: kf for kf in claves}
        for k1, k2 in pares + [(b_, a_) for a_, b_ in pares]:
            Hp = encadenar(calibs[k1]["H"], movs, k1, k2)
            e = [error_reserva(Hp, {"u": p["u"], "v": p["v"], "x_m": marcas[p["marca"]][0], "y_m": marcas[p["marca"]][1]})
                 for p in kf_por_id[k2]["puntos"]]
            validacion["deriva_entre_claves"].append({"desde": k1, "hasta": k2, "fotogramas": k2 - k1,
                                                      "error_medio_m": round(float(np.mean(e)), 3),
                                                      "error_max_m": round(float(np.max(e)), 3)})
        # 5) Seguimiento y proyección.
        t = time.perf_counter()
        dets = {}
        for r in det[det.class_name.isin(["player", "goalie", "referee"])].itertuples():
            dets.setdefault(int(r.frame_id), []).append({"clase": r.class_name, "conf": float(r.confidence),
                                                         "caja": [r.x1, r.y1, r.x2, r.y2]})
        obs, roles = seguir(frames, dets, movs, cortes)
        tray = pd.DataFrame(obs)
        tray["rol"] = tray.track_id.map(roles)
        tray["u_px"] = (tray.x1 + tray.x2) / 2   # punto de contacto aproximado: centro inferior de la caja
        tray["v_px"] = tray.y2
        xy = np.full((len(tray), 2), np.nan)
        valid = np.zeros(len(tray), int)
        for tt, idx in tray.groupby("frame_id").groups.items():
            if tt in Hs and cal_df.at[tt, "calibration_valid"] == 1:
                xy[tray.index.get_indexer(idx)] = imagen_a_pista(Hs[tt], tray.loc[idx, ["u_px", "v_px"]].to_numpy())
                valid[tray.index.get_indexer(idx)] = 1
        tray["x_m"], tray["y_m"] = xy[:, 0], xy[:, 1]
        tray["calibration_valid"] = valid
        tray["dentro_pista"] = [int(v == 1 and np.isfinite(x) and pista.contiene(x, y, 1.0)) for x, y, v in zip(tray.x_m, tray.y_m, valid)]
        tray["timestamp_s"] = tray.frame_id.map(ts)
        tray = tray.rename(columns={"conf": "confianza"})
        tray = tray[["timestamp_s", "frame_id", "track_id", "rol", "clase", "confianza", "u_px", "v_px", "x_m", "y_m",
                     "calibration_valid", "dentro_pista", "x1", "y1", "x2", "y2"]].sort_values(["frame_id", "track_id"])
        tiempos["seguimiento_proyeccion_s"] = time.perf_counter() - t

    # 5b) Puck: una detección por fotograma, sin tracker (también se añade al reutilizar una ejecución sin puck).
    t = time.perf_counter()
    if not (tray.clase == "puck").any():
        puck, puck_descartadas = proyectar_puck(det, Hs, cal_df, pista, ts)
        tray = pd.concat([tray, puck], ignore_index=True).sort_values(["frame_id", "track_id"])
    else:
        puck_descartadas = None  # ya venía en las trayectorias reutilizadas
    tray.to_csv(salida / "trayectorias.csv", index=False, float_format="%.4f")
    tiempos["puck_s"] = time.perf_counter() - t
    puck = tray[tray.clase == "puck"]

    # 6) Resumen de tracks y selección de IDs (solo patinadores; el puck no es un track).
    pat = tray[tray.clase != "puck"]
    tray_v = pat[(pat.calibration_valid == 1) & (pat.dentro_pista == 1)]
    resumen = pat.groupby("track_id").agg(rol=("rol", "first"), primer_frame=("frame_id", "min"), ultimo_frame=("frame_id", "max"),
                                           fotogramas_observados=("frame_id", "nunique"), confianza_media=("confianza", "mean"))
    resumen["fotogramas_con_posicion_valida"] = tray_v.groupby("track_id").frame_id.nunique().reindex(resumen.index).fillna(0).astype(int)
    resumen["cobertura_clip_pct"] = (100 * resumen.fotogramas_observados / len(frames)).round(2)
    resumen["cobertura_valida_pct"] = (100 * resumen.fotogramas_con_posicion_valida / len(frames)).round(2)
    resumen.to_csv(salida / "tracks_resumen.csv", float_format="%.4f")
    if a.ids:
        id_a, id_b = a.ids
        for i in (id_a, id_b):
            if i not in resumen.index:
                raise SystemExit(f"El track_id {i} no existe en este clip. Consulta {salida / 'tracks_resumen.csv'}.")
        seleccion = "parametro --ids"
    else:
        fr = tray_v.groupby("track_id").frame_id.apply(set)
        porteros = [i for i in fr.index if resumen.at[i, "rol"] == "goalie"]
        jugadores = [i for i in fr.index if resumen.at[i, "rol"] == "player"]
        if porteros:
            id_b = max(porteros, key=lambda i: len(fr[i]))
            id_a = max(jugadores, key=lambda i: len(fr[i] & fr[id_b]))
            seleccion = "automática: portero con más fotogramas válidos (B) y jugador con más fotogramas simultáneos (A)"
        else:
            pares = [(len(fr[i] & fr[j]), i, j) for i in jugadores for j in jugadores if i < j]
            _, id_a, id_b = max(pares)
            seleccion = "automática: par de jugadores con más fotogramas simultáneos válidos"

    # 7) Distancia A–B por instante.
    pos = tray_v.set_index(["frame_id", "track_id"])[["x_m", "y_m"]]
    filas = []
    for tt in frames:
        cv_ = int(cal_df.at[tt, "calibration_valid"])
        pa = pos.loc[(tt, id_a)].to_numpy() if (tt, id_a) in pos.index else None
        pb = pos.loc[(tt, id_b)].to_numpy() if (tt, id_b) in pos.index else None
        if not cv_:
            estado = "sin_calibracion"
        elif pa is None and pb is None:
            estado = "faltan_A_y_B"
        elif pa is None:
            estado = "falta_A"
        elif pb is None:
            estado = "falta_B"
        else:
            estado = "ok"
        d = distancia_m(pa[0], pa[1], pb[0], pb[1]) if estado == "ok" else float("nan")
        filas.append({"timestamp_s": ts[tt], "frame_id": tt, "id_A": id_a, "id_B": id_b,
                      "x_A_m": pa[0] if pa is not None and cv_ else np.nan, "y_A_m": pa[1] if pa is not None and cv_ else np.nan,
                      "x_B_m": pb[0] if pb is not None and cv_ else np.nan, "y_B_m": pb[1] if pb is not None and cv_ else np.nan,
                      "distancia_m": d, "estado": estado})
    dist = pd.DataFrame(filas)
    dist.to_csv(salida / "distancia_A_B.csv", index=False, float_format="%.4f")
    pct_valido = 100 * dist.distancia_m.notna().mean()
    graficar(dist, cal_df, ts, id_a, id_b, resumen, pct_valido, salida / "distancia_A_B.png")

    # 8) Video sincronizado.
    if not a.sin_video:
        t = time.perf_counter()
        renderizar(video, f0, f1, fps, ts, tray, cal_df, Hs, pista, id_a, id_b, resumen, dist, salida / "tactica.mp4")
        tiempos["video_s"] = time.perf_counter() - t

    tiempos["total_s"] = time.perf_counter() - t_inicio
    sin_cal = [x for x in tramos(cal_df.motivo.replace("", "valida"), ts) if x["valor"] != "valida"]
    reporte = {
        "video": str(video), "clip": {"inicio_s": a.inicio_s, "fin_s": a.fin_s, "frame_inicial": f0, "frame_final": f1 - 1,
                                       "fotogramas": len(frames), "fps": fps},
        "detecciones": str(res_dir / "detecciones.csv"), "coordenadas_cajas": "píxeles del video original (Ultralytics deshace el letterbox con scale_boxes)",
        "prueba_sintetica": sint,
        "calibracion": validacion,
        "tomas": tramos(cal_df.toma, ts),
        "tramos_sin_calibracion": sin_cal,
        "calibracion_valida_pct": round(100 * cal_df.calibration_valid.mean(), 2),
        "ids": {"A": id_a, "B": id_b, "rol_A": resumen.at[id_a, "rol"], "rol_B": resumen.at[id_b, "rol"], "seleccion": seleccion},
        "cobertura": {str(i): {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v)
                               for k, v in resumen.loc[i].items()} for i in (id_a, id_b)},
        "distancia": {"porcentaje_clip_con_dato": round(pct_valido, 2),
                      "estados": dist.estado.value_counts().to_dict(),
                      "min_m": round(float(dist.distancia_m.min()), 3) if dist.distancia_m.notna().any() else None,
                      "max_m": round(float(dist.distancia_m.max()), 3) if dist.distancia_m.notna().any() else None,
                      "media_m": round(float(dist.distancia_m.mean()), 3) if dist.distancia_m.notna().any() else None},
        "puck": {"criterio": "una detección por fotograma (mayor confianza); se proyecta el centro de la caja (el puck está sobre el hielo)",
                 "track_id": PUCK_TRACK_ID,
                 "fotogramas_con_deteccion": int(len(puck)),
                 "fotogramas_con_posicion_2d": int(((puck.calibration_valid == 1) & (puck.dentro_pista == 1)).sum()),
                 "porcentaje_clip_con_posicion_2d": round(100 * float(((puck.calibration_valid == 1) & (puck.dentro_pista == 1)).sum()) / len(frames), 2),
                 "detecciones_duplicadas_descartadas": puck_descartadas},
        "tiempos": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in tiempos.items()},
        "comando": comando,
    }
    (salida / "reporte.json").write_text(json.dumps(reporte, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: reporte[k] for k in ("ids", "distancia", "puck", "calibracion_valida_pct", "tiempos")}, indent=2, ensure_ascii=False, default=str))
    print(f"Resultados en {salida}")
    return 0


# --------------------------------------------------------------------------------------------
# Gráfica y video
# --------------------------------------------------------------------------------------------

def graficar(dist, cal_df, ts, id_a, id_b, resumen, pct, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=130)
    t = dist.timestamp_s.to_numpy()
    inval = cal_df.calibration_valid.reindex(dist.frame_id).to_numpy() == 0
    falta = dist.estado.isin(["falta_A", "falta_B", "faltan_A_y_B"]).to_numpy()
    dt = 1 / 59.94
    for mask, color, lab in ((inval, "#d9d9d9", "calibración inválida"), (falta & ~inval, "#fde2c4", "falta A o B")):
        primero = True
        for x in t[mask]:
            ax.axvspan(x - dt / 2, x + dt / 2, color=color, lw=0, label=lab if primero else None)
            primero = False
    ax.plot(t, dist.distancia_m, color="#1f4e79", lw=1.6, label="distancia A–B")
    ax.set_xlabel("tiempo del clip (s)")
    ax.set_ylabel("distancia (m)")
    ax.set_xlim(t.min(), t.max())
    ax.grid(alpha=0.3)
    ax.set_title(f"Distancia entre jugador A (ID {id_a}, {resumen.at[id_a, 'rol']}) y jugador B (ID {id_b}, {resumen.at[id_b, 'rol']}) — "
                 f"{pct:.1f}% del clip con dato", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


class PanelPista:
    def __init__(self, pista: Pista, ancho=1280, alto=580, cab=34, pie=28):
        self.p, self.W, self.H, self.cab = pista, ancho, alto, cab
        self.s = min((ancho - 60) / pista.largo, (alto - cab - pie - 16) / pista.ancho)  # misma escala en x e y
        self.cx, self.cy = ancho / 2, cab + 8 + (alto - cab - pie - 16) / 2
        base = np.full((alto, ancho, 3), 235, np.uint8)
        for color, pl in pista.polilineas(paso=0.25):
            col = {"roja": (60, 60, 210), "azul": (200, 120, 40), "area": (60, 60, 210), "banda": (40, 40, 40)}[color]
            cv2.polylines(base, [self.px(pl)], color == "banda", col, 3 if color in ("azul", "banda") else 2, cv2.LINE_AA)
        hielo = np.zeros((alto, ancho), np.uint8)
        cv2.fillPoly(hielo, [self.px(pista.polilineas()[0][1])], 255)
        base[hielo > 0] = np.maximum(base[hielo > 0], 250)
        for color, pl in pista.polilineas(paso=0.25):
            col = {"roja": (60, 60, 210), "azul": (200, 120, 40), "area": (60, 60, 210), "banda": (40, 40, 40)}[color]
            cv2.polylines(base, [self.px(pl)], color == "banda", col, 3 if color in ("azul", "banda") else 2, cv2.LINE_AA)
        for x, y in pista.puntos_faceoff():
            cv2.circle(base, tuple(self.px([[x, y]])[0]), 4, (60, 60, 210), -1, cv2.LINE_AA)
        cv2.line(base, (30, alto - 12), (30 + int(5 * self.s), alto - 12), (60, 60, 60), 2)
        cv2.putText(base, "5 m   |   origen (0,0) = centro, x+ hacia la derecha, y+ hacia la banda lejana   |   "
                          "zona azul = area visible por la camara", (30 + int(5 * self.s) + 8, alto - 7), 0, 0.42,
                    (60, 60, 60), 1, cv2.LINE_AA)
        self.base = base

    def px(self, pts) -> np.ndarray:
        p = np.asarray(pts, float).reshape(-1, 2)
        return np.column_stack([self.cx + p[:, 0] * self.s, self.cy - p[:, 1] * self.s]).round().astype(np.int32)


def huella_camara(H, pista, W=1920, Hh=1080):
    uu, vv = np.meshgrid(np.linspace(0, W - 1, 33), np.linspace(0, Hh - 1, 19))
    p = imagen_a_pista(H, np.column_stack([uu.ravel(), vv.ravel()]))
    p = p[np.isfinite(p).all(1)]
    p = np.array([q for q in p if pista.contiene(q[0], q[1], 0.0)])
    if len(p) < 3:
        return None
    return cv2.convexHull(p.astype(np.float32)).reshape(-1, 2)


def renderizar(video, f0, f1, fps, ts, tray, cal_df, Hs, pista, id_a, id_b, resumen, dist, path):
    panel = PanelPista(pista)
    VW, VH = 1280, 720
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (VW, VH + panel.H))
    if not writer.isOpened():
        raise RuntimeError("No se pudo crear el MP4 de salida.")
    por_frame = dict(tuple(tray.groupby("frame_id")))
    dist_i = dist.set_index("frame_id")
    estela = {id_a: [], id_b: []}
    estela_puck = []
    sc = VW / 1920
    try:
        for t, img in leer_clip(video, f0, f1):
            valido = bool(cal_df.at[t, "calibration_valid"])
            H = Hs.get(t)
            vis = dibujar_plantilla(img, H, pista, alpha=0.55) if (valido and H is not None) else img.copy()
            obs = por_frame.get(t, pd.DataFrame(columns=tray.columns))
            for r in obs.itertuples():
                if r.clase == "puck":
                    c = (int(r.u_px), int(r.v_px))
                    rad = int(max(r.x2 - r.x1, r.y2 - r.y1) / 2) + 10
                    cv2.circle(vis, c, rad, (0, 0, 0), 7, cv2.LINE_AA)
                    cv2.circle(vis, c, rad, COL_PUCK, 4, cv2.LINE_AA)
                    cv2.putText(vis, f"puck {r.confianza:.2f}", (c[0] + rad + 4, c[1] + 8), 0, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
                    cv2.putText(vis, f"puck {r.confianza:.2f}", (c[0] + rad + 4, c[1] + 8), 0, 0.8, COL_PUCK, 2, cv2.LINE_AA)
                    continue
                sel = r.track_id in (id_a, id_b)
                col = COL_A if r.track_id == id_a else COL_B if r.track_id == id_b else ((150, 150, 150) if r.rol == "referee" else (255, 255, 255))
                cv2.rectangle(vis, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), col, 4 if sel else 1, cv2.LINE_AA)
                etiqueta = ("A " if r.track_id == id_a else "B " if r.track_id == id_b else "") + f"ID {r.track_id}" + (" P" if r.rol == "goalie" else "")
                cv2.putText(vis, etiqueta, (int(r.x1), int(r.y1) - 6), 0, 0.9 if sel else 0.6, col, 3 if sel else 2, cv2.LINE_AA)
                cv2.circle(vis, (int(r.u_px), int(r.v_px)), 9 if sel else 5, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(vis, (int(r.u_px), int(r.v_px)), 9 if sel else 5, (0, 0, 0), 1, cv2.LINE_AA)
            fila = cal_df.loc[t]
            if valido:
                txt = (f"calibracion VALIDA | clave {int(float(fila.fotograma_clave))} ({int(float(fila.fotogramas_desde_clave)):+d} fot.) | "
                       f"alineacion {fila.alineacion:.2f} | camara {fila.desplazamiento_camara_px:.1f} px/fot")
                col_txt = (0, 200, 0)
            else:
                txt = f"CALIBRACION INVALIDA: {fila.motivo}" + (" (corte de toma)" if fila.corte else "")
                col_txt = (0, 0, 255)
            top = cv2.resize(vis, (VW, VH), interpolation=cv2.INTER_AREA)
            cv2.rectangle(top, (0, VH - 34), (VW, VH), (0, 0, 0), -1)
            cv2.putText(top, txt, (10, VH - 11), 0, 0.62, col_txt, 2, cv2.LINE_AA)
            # Panel de pista.
            pan = panel.base.copy()
            d = dist_i.loc[t]
            if valido and H is not None:
                hu = huella_camara(H, pista)
                if hu is not None:
                    capa = pan.copy()
                    cv2.fillPoly(capa, [panel.px(hu)], (245, 220, 190))
                    pan = cv2.addWeighted(capa, 0.45, pan, 0.55, 0)
                    cv2.polylines(pan, [panel.px(hu)], True, (200, 160, 110), 1, cv2.LINE_AA)
                for r in obs.itertuples():
                    if r.calibration_valid and r.dentro_pista and r.clase != "puck" and r.track_id not in (id_a, id_b):
                        q = tuple(panel.px([[r.x_m, r.y_m]])[0])
                        col = (150, 150, 150) if r.rol == "referee" else (60, 60, 60)
                        cv2.circle(pan, q, 7 if r.rol == "goalie" else 6, col, -1, cv2.LINE_AA)
                        cv2.putText(pan, str(r.track_id), (q[0] + 7, q[1] - 5), 0, 0.4, col, 1, cv2.LINE_AA)
                for i, col in ((id_a, COL_A), (id_b, COL_B)):
                    xs = d.x_A_m if i == id_a else d.x_B_m
                    ys = d.y_A_m if i == id_a else d.y_B_m
                    if np.isfinite(xs):
                        estela[i].append((t, xs, ys))
                for i, col in ((id_a, COL_A), (id_b, COL_B)):
                    pts = [(x, y) for (tt, x, y) in estela[i] if t - tt <= 1.5 * fps]
                    if len(pts) > 1:
                        cv2.polylines(pan, [panel.px(pts)], False, col, 2, cv2.LINE_AA)
                if d.estado == "ok":
                    qa, qb = panel.px([[d.x_A_m, d.y_A_m]])[0], panel.px([[d.x_B_m, d.y_B_m]])[0]
                    cv2.line(pan, tuple(qa), tuple(qb), (30, 30, 30), 2, cv2.LINE_AA)
                    mid = ((qa + qb) / 2).astype(int)
                    pos_txt = (int(mid[0]) - 30, int(min(qa[1], qb[1])) - 22)  # encima de la línea, sin tapar a A ni a B
                    cv2.putText(pan, f"{d.distancia_m:.1f} m", pos_txt, 0, 0.8, (255, 255, 255), 5, cv2.LINE_AA)
                    cv2.putText(pan, f"{d.distancia_m:.1f} m", pos_txt, 0, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
                for i, col, xs, ys, lab in ((id_a, COL_A, d.x_A_m, d.y_A_m, "A"), (id_b, COL_B, d.x_B_m, d.y_B_m, "B")):
                    if np.isfinite(xs):
                        q = tuple(panel.px([[xs, ys]])[0])
                        cv2.circle(pan, q, 11, col, -1, cv2.LINE_AA)
                        cv2.circle(pan, q, 11, (0, 0, 0), 2, cv2.LINE_AA)
                        cv2.putText(pan, lab, (q[0] - 6, q[1] + 6), 0, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
                # Puck: estela de 0.5 s, cortada en huecos de más de 6 fotogramas sin detección.
                pk = obs[(obs.clase == "puck") & (obs.calibration_valid == 1) & (obs.dentro_pista == 1)]
                if len(pk):
                    if estela_puck and t - estela_puck[-1][0] > 6:
                        estela_puck = []
                    estela_puck.append((t, float(pk.x_m.iloc[0]), float(pk.y_m.iloc[0])))
                estela_puck = [e for e in estela_puck if t - e[0] <= 0.5 * fps]
                if len(estela_puck) > 1:
                    cv2.polylines(pan, [panel.px([(x, y) for _, x, y in estela_puck])], False, COL_PUCK, 2, cv2.LINE_AA)
                if len(pk):
                    q = tuple(panel.px([[pk.x_m.iloc[0], pk.y_m.iloc[0]]])[0])
                    cv2.circle(pan, q, 7, (20, 20, 20), -1, cv2.LINE_AA)
                    cv2.circle(pan, q, 9, COL_PUCK, 3, cv2.LINE_AA)
                    cv2.putText(pan, "puck", (q[0] + 11, q[1] + 16), 0, 0.5, (255, 255, 255), 4, cv2.LINE_AA)
                    cv2.putText(pan, "puck", (q[0] + 11, q[1] + 16), 0, 0.5, (150, 0, 150), 1, cv2.LINE_AA)
            else:
                capa = pan.copy()
                cv2.rectangle(capa, (0, panel.cab), (panel.W, panel.H), (200, 200, 200), -1)
                pan = cv2.addWeighted(capa, 0.5, pan, 0.5, 0)
                cv2.putText(pan, "sin calibracion: posiciones excluidas", (panel.W // 2 - 230, panel.H // 2), 0, 0.9, (0, 0, 200), 2, cv2.LINE_AA)
                estela = {id_a: [], id_b: []}
                estela_puck = []
            dist_txt = f"{d.distancia_m:.2f} m" if d.estado == "ok" else f"sin dato ({d.estado})"
            cv2.rectangle(pan, (0, 0), (panel.W, panel.cab), (30, 30, 30), -1)
            cv2.putText(pan, f"t = {ts[t]:6.3f} s | fotograma {t} | A = ID {id_a} ({resumen.at[id_a, 'rol']})  B = ID {id_b} ({resumen.at[id_b, 'rol']}) | distancia A-B: {dist_txt}",
                        (10, 23), 0, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(np.vstack([top, pan]))
    finally:
        writer.release()


if __name__ == "__main__":
    raise SystemExit(main())
