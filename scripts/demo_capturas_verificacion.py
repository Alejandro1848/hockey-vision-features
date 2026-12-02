"""Demo: capturas del video de inferencia y verificación de features_fotograma.csv.

Uso:
    python scripts/demo_capturas_verificacion.py --results resultados/<carpeta_video> --segundos 15

Salidas en <carpeta>/demo_<segundos>s/ (la carpeta no debe existir):
    fotogramas/frame_<id>_t<seg>s.jpg   una captura de video_anotado.mp4 por cada registro de
                                        features_fotograma.csv con timestamp_s < segundos
    verificacion/ejemplo_<k>_frame_<id>.jpg
                                        captura con la geometría de cada métrica dibujada y una tabla
                                        "valor del CSV vs valor recalculado" para 10 registros sin nulos
    verificacion/verificacion_ejemplos.csv
                                        comparación feature por feature de los 10 ejemplos

El recálculo es una implementación independiente (no importa generar_features.py): parte de
detecciones.csv, recalcula cada feature y la compara con el valor guardado en el CSV.
"""
import argparse
import math
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

SKATERS = ("player", "goalie")
CLASSES = ["player", "goalie", "referee", "puck", "goal", "faceoff", "centriod"]
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_B = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

# 10 casos distintos entre los registros sin nulos de los primeros 15 s
EJEMPLOS = [
    (503, "Jugada A: primer registro completo, 2 jugadores y puck lejos de ambos"),
    (507, "Jugada A: puck con confianza alta (0.64)"),
    (510, "Jugada A: último registro, puck acercándose a la portería"),
    (615, "Jugada B: primer registro completo, 6 jugadores"),
    (619, "Jugada B: puck a ~1.4 alturas del jugador más cercano"),
    (624, "Jugada B: primer registro con 1 jugador a menos de 1 altura del puck"),
    (625, "Anomalía: el puck 'salta' a la izquierda (posible falso positivo)"),
    (626, "Dos pucks detectados: se usa el de mayor confianza; velocidad inflada por el salto previo"),
    (633, "Puck más pegado a un jugador del tramo (0.36 alturas)"),
    (644, "Puck detectado lejos del juego (posible falso positivo, 2.5 alturas)"),
]

# BGR
YELLOW, CYAN, MAGENTA = (0, 230, 255), (255, 220, 0), (255, 0, 255)
GREEN, BLUE, RED, ORANGE, WHITE, GREY = (0, 220, 0), (255, 120, 0), (0, 0, 255), (0, 150, 255), (255, 255, 255), (170, 170, 170)


def recalcular(g: pd.DataFrame, prev: pd.DataFrame, ts: float, ts_prev: float, W: int, H: int) -> tuple[dict, dict]:
    """Recalcula las features de un fotograma desde sus detecciones. Devuelve (valores, geometría)."""
    v, geo = {}, {}
    for c in CLASSES:
        v[f"n_{c}"] = int((g.class_name == c).sum())
    sk = g[g.class_name.isin(SKATERS)]
    pl = g[g.class_name == "player"]
    pk = g[g.class_name == "puck"]
    go = g[g.class_name == "goal"]
    v["conf_media_player"] = statistics.fmean(pl.confidence) if len(pl) else math.nan
    v["conf_media_puck"] = statistics.fmean(pk.confidence) if len(pk) else math.nan

    feet = [((r.x1 + r.x2) / 2, r.y2) for r in sk.itertuples()]
    alturas = [r.y2 - r.y1 for r in sk.itertuples()]
    h = statistics.median(alturas) if alturas else math.nan
    v["altura_mediana_jugador_px"] = h
    xs, ys = [p[0] for p in feet], [p[1] for p in feet]
    v["jugadores_centroide_x_norm"] = statistics.fmean(xs) / W
    v["jugadores_centroide_y_norm"] = statistics.fmean(ys) / H
    v["jugadores_dispersion_x_px"] = statistics.pstdev(xs)
    v["jugadores_dispersion_y_px"] = statistics.pstdev(ys)
    pts = np.array(feet, dtype=np.float64)
    hull = cv2.convexHull(pts.astype(np.float32)) if len(pts) >= 3 else None
    v["jugadores_area_envolvente_px2"] = float(cv2.contourArea(hull)) if hull is not None else 0.0
    vecinos = []
    for i, a in enumerate(feet):
        j = min((k for k in range(len(feet)) if k != i), key=lambda k: math.dist(a, feet[k]))
        vecinos.append((i, j, math.dist(a, feet[j])))
    v["jugadores_dist_vecino_media_px"] = statistics.fmean(d for _, _, d in vecinos)
    v["jugadores_dist_vecino_media_alturas"] = v["jugadores_dist_vecino_media_px"] / h
    v["jugadores_tercio_izq"] = sum(x < W / 3 for x in xs)
    v["jugadores_tercio_centro"] = sum(W / 3 <= x < 2 * W / 3 for x in xs)
    v["jugadores_tercio_der"] = sum(x >= 2 * W / 3 for x in xs)

    best = pk.loc[pk.confidence.idxmax()]
    puck = ((best.x1 + best.x2) / 2, (best.y1 + best.y2) / 2)
    v["puck_detectado"] = 1
    v["puck_x_px"], v["puck_y_px"], v["puck_conf"] = puck[0], puck[1], float(best.confidence)
    v["puck_x_norm"], v["puck_y_norm"] = puck[0] / W, puck[1] / H
    dists = [math.dist(puck, f) for f in feet]
    i_min = int(np.argmin(dists))
    v["puck_jugador_mas_cercano_px"] = dists[i_min]
    v["puck_jugador_mas_cercano_alturas"] = dists[i_min] / h
    centros_go = [((r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2) for r in go.itertuples()]
    dgo = [math.dist(puck, c) for c in centros_go]
    j_go = int(np.argmin(dgo))
    v["puck_dist_porteria_px"] = dgo[j_go]
    v["puck_dist_porteria_alturas"] = dgo[j_go] / h
    v["puck_tercio"] = "izq" if puck[0] < W / 3 else ("centro" if puck[0] < 2 * W / 3 else "der")
    v["jugadores_a_menos_de_1_altura_del_puck"] = sum(d < h for d in dists)
    v["jugadores_a_menos_de_3_alturas_del_puck"] = sum(d < 3 * h for d in dists)
    v["porteria_visible"] = int(len(go) > 0)
    v["portero_visible"] = int(v["n_goalie"] > 0)

    pp = prev[prev.class_name == "puck"]
    bp = pp.loc[pp.confidence.idxmax()]
    puck_prev = ((bp.x1 + bp.x2) / 2, (bp.y1 + bp.y2) / 2)
    v["puck_vel_aparente_px_s"] = math.dist(puck, puck_prev) / (ts - ts_prev)
    v["segundo"] = math.floor(ts)  # ts = timestamp_seconds de detecciones.csv (precisión completa)

    geo.update(feet=feet, h=h, hull=hull, vecinos=vecinos, puck=puck, pucks_todos=pk,
               cercano=feet[i_min], porteria=centros_go[j_go], puck_prev=puck_prev,
               centroide=(statistics.fmean(xs), statistics.fmean(ys)))
    return v, geo


def coincide(a, b) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    return abs(float(a) - float(b)) <= 1e-3 + 1e-5 * abs(float(b))


def dibujar(img: np.ndarray, geo: dict, W: int) -> np.ndarray:
    o = img.copy()
    for x in (W / 3, 2 * W / 3):
        for y0 in range(0, img.shape[0], 30):
            cv2.line(o, (int(x), y0), (int(x), y0 + 15), GREY, 2)
    if geo["hull"] is not None:
        cv2.polylines(o, [geo["hull"].astype(np.int32)], True, CYAN, 2, cv2.LINE_AA)
    for i, j, _ in geo["vecinos"]:
        a, b = geo["feet"][i], geo["feet"][j]
        cv2.line(o, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), MAGENTA, 1, cv2.LINE_AA)
    for f in geo["feet"]:
        cv2.circle(o, (int(f[0]), int(f[1])), 7, YELLOW, -1, cv2.LINE_AA)
    cx, cy = map(int, geo["centroide"])
    cv2.drawMarker(o, (cx, cy), YELLOW, cv2.MARKER_CROSS, 26, 3)
    p = tuple(map(int, geo["puck"]))
    for r in (geo["h"], 3 * geo["h"]):
        cv2.circle(o, p, int(r), ORANGE, 2, cv2.LINE_AA)
    pc = tuple(map(int, geo["cercano"]))
    cv2.line(o, p, pc, GREEN, 3, cv2.LINE_AA)
    pg = tuple(map(int, geo["porteria"]))
    cv2.line(o, p, pg, BLUE, 3, cv2.LINE_AA)
    cv2.circle(o, pg, 8, BLUE, -1, cv2.LINE_AA)
    pv = tuple(map(int, geo["puck_prev"]))
    cv2.circle(o, pv, 10, RED, 2, cv2.LINE_AA)
    cv2.arrowedLine(o, pv, p, RED, 2, cv2.LINE_AA, tipLength=min(0.5, 22 / max(math.dist(pv, p), 1)))
    for r in geo["pucks_todos"].itertuples():
        q = (int((r.x1 + r.x2) / 2), int((r.y1 + r.y2) / 2))
        cv2.circle(o, q, 14, WHITE, 1, cv2.LINE_AA)
    cv2.circle(o, p, 9, RED, -1, cv2.LINE_AA)
    return o


def panel(img_bgr, k, fid, ts, caso, filas, geo):
    H = img_bgr.shape[0]
    PW = 900
    lienzo = Image.new("RGB", (img_bgr.shape[1] + PW, H), (24, 28, 34))
    lienzo.paste(Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)), (0, 0))
    d = ImageDraw.Draw(lienzo)
    f_t, f_b, f_s = ImageFont.truetype(FONT_B, 30), ImageFont.truetype(FONT_B, 17), ImageFont.truetype(FONT, 17)
    f_l = ImageFont.truetype(FONT, 22)
    # encabezado sobre la imagen
    d.rectangle([0, 0, img_bgr.shape[1], 76], fill=(0, 0, 0))
    d.text((16, 8), f"Ejemplo {k}  |  frame_id {fid}  |  t = {ts:.4f} s", font=f_t, fill=(255, 255, 255))
    d.text((16, 46), caso, font=f_l, fill=(255, 210, 120))
    # leyenda
    ley = [((255, 230, 0), "patines (centro inferior de la caja) / + centroide"), ((0, 220, 255), "envolvente convexa"),
           ((255, 0, 255), "vecino más cercano"), ((0, 220, 0), "puck → patinador más cercano"),
           ((0, 120, 255), "puck → centro de la portería"), ((255, 150, 0), "radios 1 y 3 alturas de jugador"),
           ((255, 0, 0), "puck usado / flecha desde el puck del fotograma anterior"),
           ((255, 255, 255), "todas las detecciones de puck"), ((170, 170, 170), "tercios de la imagen")]
    y0 = H - 16 - 28 * len(ley)
    d.rectangle([0, y0 - 10, 640, H], fill=(0, 0, 0))
    for i, (c, t) in enumerate(ley):
        d.rectangle([14, y0 + i * 28 + 4, 34, y0 + i * 28 + 20], fill=c)
        d.text((44, y0 + i * 28), t, font=f_s, fill=(255, 255, 255))
    # etiquetas de distancia
    m = lambda a, b: ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    for (a, b), col, val in (((geo["puck"], geo["cercano"]), (0, 220, 0), filas["puck_jugador_mas_cercano_px"]),
                             ((geo["puck"], geo["porteria"]), (0, 120, 255), filas["puck_dist_porteria_px"])):
        x, y = m(a, b)
        t = f"{val:.1f} px"
        bb = d.textbbox((x + 8, y), t, font=f_l)
        d.rectangle([bb[0] - 4, bb[1] - 3, bb[2] + 4, bb[3] + 3], fill=(0, 0, 0))
        d.text((x + 8, y), t, font=f_l, fill=col)
    # tabla
    X = img_bgr.shape[1] + 18
    d.text((X, 14), "Verificación: CSV vs recalculado", font=ImageFont.truetype(FONT_B, 24), fill=(255, 255, 255))
    d.text((X, 46), "desde detecciones.csv (implementación independiente)", font=f_s, fill=(170, 180, 190))
    d.text((X, 76), "feature", font=f_b, fill=(150, 200, 255))
    d.text((X + 470, 76), "CSV", font=f_b, fill=(150, 200, 255))
    d.text((X + 610, 76), "recalc.", font=f_b, fill=(150, 200, 255))
    d.text((X + 790, 76), "ok", font=f_b, fill=(150, 200, 255))
    fmt = lambda x: x if isinstance(x, str) else (f"{x:.0f}" if float(x).is_integer() and abs(x) < 1e6 else f"{x:.4f}")
    y = 102
    for nombre, (csv_v, rec_v, ok) in filas["_tabla"].items():
        d.text((X, y), nombre, font=f_s, fill=(230, 230, 230))
        d.text((X + 470, y), fmt(csv_v), font=f_s, fill=(230, 230, 230))
        d.text((X + 610, y), fmt(rec_v), font=f_s, fill=(230, 230, 230))
        d.text((X + 790, y), "sí" if ok else "NO", font=f_b, fill=(90, 220, 120) if ok else (255, 90, 90))
        y += 25.5
    return cv2.cvtColor(np.array(lienzo), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--segundos", type=float, default=15)
    a = ap.parse_args()
    t0 = time.perf_counter()
    out = a.results / f"demo_{a.segundos:g}s"
    out.mkdir()  # falla si ya existe: no sobrescribir
    (out / "fotogramas").mkdir()
    (out / "verificacion").mkdir()

    feats = pd.read_csv(a.results / "features" / "features_fotograma.csv")
    sel = feats[feats.timestamp_s < a.segundos]
    ids = set(sel.frame_id)
    ejemplos = dict(EJEMPLOS)
    assert set(ejemplos) <= ids and not sel.set_index("frame_id").loc[list(ejemplos)].isna().any().any()

    det = pd.read_csv(a.results / "detecciones.csv")
    det = det[det.frame_id <= sel.frame_id.max()]
    cap = cv2.VideoCapture(str(a.results / "video_anotado.mp4"))
    W, H = int(cap.get(3)), int(cap.get(4))
    fr = feats.set_index("frame_id")

    filas_csv, n, k = [], 0, 0
    fid = 0
    while fid <= sel.frame_id.max():
        ok, img = cap.read()
        if not ok:
            raise RuntimeError(f"No se pudo leer el fotograma {fid}")
        if fid in ids:
            ts = float(fr.at[fid, "timestamp_s"])
            cv2.imwrite(str(out / "fotogramas" / f"frame_{fid:06d}_t{ts:07.3f}s.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            n += 1
            if fid in ejemplos:
                k = [e[0] for e in EJEMPLOS].index(fid) + 1
                g, prev = det[det.frame_id == fid], det[det.frame_id == fid - 1]
                rec, geo = recalcular(g, prev, float(g.timestamp_seconds.iloc[0]), float(prev.timestamp_seconds.iloc[0]), W, H)
                tabla = {}
                for col in [c for c in feats.columns if c not in ("frame_id", "timestamp_s")]:
                    cv_, rv = fr.at[fid, col], rec[col]
                    okc = coincide(rv, cv_)
                    tabla[col] = (cv_, rv, okc)
                    filas_csv.append({"ejemplo": k, "frame_id": fid, "timestamp_s": ts, "caso": ejemplos[fid],
                                      "feature": col, "valor_csv": cv_, "valor_recalculado": rv,
                                      "diferencia": "" if isinstance(rv, str) else float(rv) - float(cv_),
                                      "coincide": int(okc)})
                vals = dict(rec, _tabla=tabla)
                lienzo = panel(dibujar(img, geo, W), k, fid, ts, ejemplos[fid], vals, geo)
                cv2.imwrite(str(out / "verificacion" / f"ejemplo_{k:02d}_frame_{fid:06d}.jpg"), lienzo,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
        fid += 1
    cap.release()
    v = pd.DataFrame(filas_csv)
    v.to_csv(out / "verificacion" / "verificacion_ejemplos.csv", index=False)
    print(f"capturas: {n}  ejemplos: {v.ejemplo.nunique()}  comparaciones: {len(v)}  "
          f"coinciden: {int(v.coincide.sum())}  no coinciden: {int((v.coincide == 0).sum())}  "
          f"tiempo: {time.perf_counter() - t0:.1f} s")
    if (v.coincide == 0).any():
        print(v[v.coincide == 0][["ejemplo", "frame_id", "feature", "valor_csv", "valor_recalculado"]].to_string())


if __name__ == "__main__":
    main()
