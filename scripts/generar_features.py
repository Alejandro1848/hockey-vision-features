"""Genera features tabulares básicas a partir de detecciones.csv y metricas.json de HockeyAI.

Uso:
    python scripts/generar_features.py --results resultados/<carpeta_video>

Salidas en <carpeta>/features/:
    features_fotograma.csv   una fila por fotograma inferido (incluye fotogramas sin detecciones)
    features_segundo.csv     agregados por ventana de 1 segundo
    resumen_video.csv        una fila con el resumen del video
    diccionario_features.csv nombre, unidad, descripción, objetivo y limitación de cada feature
    tiempos_features.json    duración de cada etapa de esta generación

Todas las distancias están en píxeles de la imagen o normalizadas por la altura mediana de los
jugadores del fotograma ("alturas de jugador"). No hay calibración de pista ni seguimiento:
los conteos son objetos visibles por fotograma, no jugadores únicos.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["player", "goalie", "referee", "puck", "goal", "faceoff", "centriod"]
SKATERS = {"player", "goalie"}


def hull_area(points: np.ndarray) -> float:
    """Área de la envolvente convexa (cadena monótona). 0 si hay menos de 3 puntos."""
    if len(points) < 3:
        return 0.0
    pts = sorted(map(tuple, points))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1])
    if len(hull) < 3:
        return 0.0
    x, y = hull[:, 0], hull[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def frame_features(group: pd.DataFrame, width: int, height: int) -> dict:
    row = {f"n_{c}": int((group["class_name"] == c).sum()) for c in CLASSES}
    skaters = group[group["class_name"].isin(SKATERS)]
    players = group[group["class_name"] == "player"]
    pucks = group[group["class_name"] == "puck"]
    goals = group[group["class_name"] == "goal"]

    row["conf_media_player"] = float(players["confidence"].mean()) if len(players) else np.nan
    row["conf_media_puck"] = float(pucks["confidence"].mean()) if len(pucks) else np.nan

    # Escala aparente: altura mediana de los patinadores (proxy de zoom / distancia de cámara).
    h_med = float(skaters["height"].median()) if len(skaters) else np.nan
    row["altura_mediana_jugador_px"] = h_med

    # Distribución espacial de patinadores (jugadores + porteros) en la imagen.
    # Se usa el punto de los patines (centro inferior de la caja), más cercano a la posición en el hielo.
    if len(skaters):
        sx = skaters["center_x"].to_numpy()
        sy = skaters["y2"].to_numpy()
        row["jugadores_centroide_x_norm"] = float(sx.mean() / width)
        row["jugadores_centroide_y_norm"] = float(sy.mean() / height)
        row["jugadores_dispersion_x_px"] = float(sx.std()) if len(sx) > 1 else 0.0
        row["jugadores_dispersion_y_px"] = float(sy.std()) if len(sy) > 1 else 0.0
        pts = np.column_stack([sx, sy])
        row["jugadores_area_envolvente_px2"] = hull_area(pts)
        if len(pts) > 1:
            d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
            np.fill_diagonal(d, np.inf)
            nn = d.min(axis=1)
            row["jugadores_dist_vecino_media_px"] = float(nn.mean())
            row["jugadores_dist_vecino_media_alturas"] = float(nn.mean() / h_med) if h_med else np.nan
        else:
            row["jugadores_dist_vecino_media_px"] = np.nan
            row["jugadores_dist_vecino_media_alturas"] = np.nan
        row["jugadores_tercio_izq"] = int((sx < width / 3).sum())
        row["jugadores_tercio_centro"] = int(((sx >= width / 3) & (sx < 2 * width / 3)).sum())
        row["jugadores_tercio_der"] = int((sx >= 2 * width / 3).sum())
    else:
        for k in ["jugadores_centroide_x_norm", "jugadores_centroide_y_norm", "jugadores_dispersion_x_px",
                  "jugadores_dispersion_y_px", "jugadores_dist_vecino_media_px",
                  "jugadores_dist_vecino_media_alturas"]:
            row[k] = np.nan
        row["jugadores_area_envolvente_px2"] = 0.0
        row["jugadores_tercio_izq"] = row["jugadores_tercio_centro"] = row["jugadores_tercio_der"] = 0

    # Puck: se toma la detección de mayor confianza del fotograma.
    row["puck_detectado"] = int(len(pucks) > 0)
    if len(pucks):
        best = pucks.loc[pucks["confidence"].idxmax()]
        px, py = float(best["center_x"]), float(best["center_y"])
        row["puck_x_px"], row["puck_y_px"], row["puck_conf"] = px, py, float(best["confidence"])
        row["puck_x_norm"], row["puck_y_norm"] = px / width, py / height
        row["puck_tercio"] = "izq" if px < width / 3 else ("centro" if px < 2 * width / 3 else "der")
        if len(skaters):
            dist = np.sqrt((skaters["center_x"].to_numpy() - px) ** 2 + (skaters["y2"].to_numpy() - py) ** 2)
            row["puck_jugador_mas_cercano_px"] = float(dist.min())
            row["puck_jugador_mas_cercano_alturas"] = float(dist.min() / h_med) if h_med else np.nan
            row["jugadores_a_menos_de_1_altura_del_puck"] = int((dist < h_med).sum()) if h_med else 0
            row["jugadores_a_menos_de_3_alturas_del_puck"] = int((dist < 3 * h_med).sum()) if h_med else 0
        else:
            row["puck_jugador_mas_cercano_px"] = row["puck_jugador_mas_cercano_alturas"] = np.nan
            row["jugadores_a_menos_de_1_altura_del_puck"] = row["jugadores_a_menos_de_3_alturas_del_puck"] = 0
        if len(goals):
            gd = np.sqrt((goals["center_x"].to_numpy() - px) ** 2 + (goals["center_y"].to_numpy() - py) ** 2)
            row["puck_dist_porteria_px"] = float(gd.min())
            row["puck_dist_porteria_alturas"] = float(gd.min() / h_med) if h_med else np.nan
        else:
            row["puck_dist_porteria_px"] = row["puck_dist_porteria_alturas"] = np.nan
    else:
        for k in ["puck_x_px", "puck_y_px", "puck_conf", "puck_x_norm", "puck_y_norm",
                  "puck_jugador_mas_cercano_px", "puck_jugador_mas_cercano_alturas",
                  "puck_dist_porteria_px", "puck_dist_porteria_alturas"]:
            row[k] = np.nan
        row["puck_tercio"] = ""
        row["jugadores_a_menos_de_1_altura_del_puck"] = row["jugadores_a_menos_de_3_alturas_del_puck"] = 0

    row["porteria_visible"] = int(len(goals) > 0)
    row["portero_visible"] = int(row["n_goalie"] > 0)
    return row


def build(results: Path) -> dict:
    timings = {}
    t0 = time.perf_counter()
    meta = json.loads((results / "metricas.json").read_text())
    det = pd.read_csv(results / "detecciones.csv")
    width, height = meta["resolution"]
    fps = meta["source_fps"] / meta.get("stride", 1)
    timings["lectura_s"] = time.perf_counter() - t0

    t1 = time.perf_counter()
    # Todos los fotogramas inferidos, aunque no tengan detecciones.
    stride = meta.get("stride", 1)
    frame_ids = np.arange(0, meta["decoded_frames"], stride)[: meta["processed_frames"]]
    ts = det.groupby("frame_id")["timestamp_seconds"].first()
    rows = []
    groups = dict(tuple(det.groupby("frame_id")))
    empty = det.iloc[0:0]
    for fid in frame_ids:
        r = {"frame_id": int(fid), "timestamp_s": float(ts.get(fid, fid / meta["source_fps"]))}
        r.update(frame_features(groups.get(fid, empty), width, height))
        rows.append(r)
    frames = pd.DataFrame(rows)
    timings["features_fotograma_s"] = time.perf_counter() - t1

    t2 = time.perf_counter()
    # Velocidad aparente del puck en la imagen entre fotogramas consecutivos con puck detectado.
    dt = frames["timestamp_s"].diff()
    consecutive = frames["puck_detectado"].eq(1) & frames["puck_detectado"].shift().eq(1)
    disp = np.sqrt(frames["puck_x_px"].diff() ** 2 + frames["puck_y_px"].diff() ** 2)
    frames["puck_vel_aparente_px_s"] = np.where(consecutive & (dt > 0), disp / dt, np.nan)

    frames["segundo"] = np.floor(frames["timestamp_s"]).astype(int)
    agg = frames.groupby("segundo").agg(
        fotogramas=("frame_id", "count"),
        n_player_media=("n_player", "mean"), n_player_max=("n_player", "max"),
        n_goalie_media=("n_goalie", "mean"), n_referee_media=("n_referee", "mean"),
        pct_fotogramas_con_puck=("puck_detectado", "mean"),
        pct_porteria_visible=("porteria_visible", "mean"),
        pct_portero_visible=("portero_visible", "mean"),
        puck_x_norm_media=("puck_x_norm", "mean"), puck_y_norm_media=("puck_y_norm", "mean"),
        puck_vel_aparente_mediana_px_s=("puck_vel_aparente_px_s", "median"),
        puck_jugador_mas_cercano_alturas_mediana=("puck_jugador_mas_cercano_alturas", "median"),
        jugadores_cerca_puck_3alturas_media=("jugadores_a_menos_de_3_alturas_del_puck", "mean"),
        jugadores_dispersion_x_px_media=("jugadores_dispersion_x_px", "mean"),
        jugadores_dist_vecino_alturas_media=("jugadores_dist_vecino_media_alturas", "mean"),
        jugadores_centroide_x_norm_media=("jugadores_centroide_x_norm", "mean"),
        altura_mediana_jugador_px_media=("altura_mediana_jugador_px", "mean"),
        conf_media_player=("conf_media_player", "mean"),
    ).reset_index()
    for col in ["pct_fotogramas_con_puck", "pct_porteria_visible", "pct_portero_visible"]:
        agg[col] = (agg[col] * 100).round(2)
    timings["features_segundo_s"] = time.perf_counter() - t2

    t3 = time.perf_counter()
    n = len(frames)
    summary = {
        "video": meta["video"], "duracion_s": meta["duration_seconds"], "fps_origen": meta["source_fps"],
        "resolucion": f"{width}x{height}", "fotogramas_inferidos": n,
        "fotogramas_sin_detecciones": int((frames[[f"n_{c}" for c in CLASSES]].sum(axis=1) == 0).sum()),
        **{f"detecciones_{c}": int(frames[f"n_{c}"].sum()) for c in CLASSES},
        "player_por_fotograma_media": round(frames["n_player"].mean(), 3),
        "player_por_fotograma_p50": float(frames["n_player"].median()),
        "player_por_fotograma_max": int(frames["n_player"].max()),
        "pct_fotogramas_con_puck": round(frames["puck_detectado"].mean() * 100, 2),
        "pct_fotogramas_con_porteria": round(frames["porteria_visible"].mean() * 100, 2),
        "pct_fotogramas_con_portero": round(frames["portero_visible"].mean() * 100, 2),
        "pct_fotogramas_con_arbitro": round((frames["n_referee"] > 0).mean() * 100, 2),
        "pct_fotogramas_puck_multiple": round((frames["n_puck"] > 1).mean() * 100, 2),
        "pct_puck_tercio_izq": round((frames["puck_tercio"] == "izq").mean() * 100, 2),
        "pct_puck_tercio_centro": round((frames["puck_tercio"] == "centro").mean() * 100, 2),
        "pct_puck_tercio_der": round((frames["puck_tercio"] == "der").mean() * 100, 2),
        "puck_jugador_mas_cercano_alturas_mediana": round(frames["puck_jugador_mas_cercano_alturas"].median(), 3),
        "puck_vel_aparente_mediana_px_s": round(frames["puck_vel_aparente_px_s"].median(), 1),
        "jugadores_dist_vecino_alturas_mediana": round(frames["jugadores_dist_vecino_media_alturas"].median(), 3),
        "altura_mediana_jugador_px": round(frames["altura_mediana_jugador_px"].median(), 1),
        "conf_media_player": round(frames["conf_media_player"].mean(), 4),
        "conf_media_puck": round(frames["conf_media_puck"].mean(), 4),
    }
    timings["resumen_s"] = time.perf_counter() - t3

    t4 = time.perf_counter()
    out = results / "features"
    out.mkdir(exist_ok=True)
    frames.to_csv(out / "features_fotograma.csv", index=False, float_format="%.4f")
    agg.to_csv(out / "features_segundo.csv", index=False, float_format="%.4f")
    pd.DataFrame([summary]).to_csv(out / "resumen_video.csv", index=False)
    pd.DataFrame(DICTIONARY, columns=["feature", "tabla", "unidad", "descripcion", "objetivo", "limitacion"]).to_csv(
        out / "diccionario_features.csv", index=False)
    timings["escritura_s"] = time.perf_counter() - t4
    timings["total_s"] = time.perf_counter() - t0
    timings["filas_detecciones"] = int(len(det))
    timings["filas_features_fotograma"] = n
    timings["filas_features_segundo"] = int(len(agg))
    (out / "tiempos_features.json").write_text(json.dumps(timings, indent=2) + "\n")
    return {"timings": timings, "summary": summary}


L_PX = "En píxeles de imagen; depende del zoom y del movimiento de cámara. Sin calibración de pista."
L_CNT = "Objetos visibles por fotograma, no jugadores únicos; incluye falsos positivos y omisiones."
DICTIONARY = [
    ["frame_id", "fotograma", "índice", "Índice original del fotograma (desde 0)", "Referencia", "Permite ubicar el fotograma en el video anotado"],
    ["timestamp_s", "fotograma", "s", "Tiempo del fotograma en el video", "Referencia", "Estimado si los PTS no son monotónicos"],
    ["n_player / n_goalie / n_referee", "fotograma", "conteo", "Detecciones por clase en el fotograma", "Ganar y entrenar (tracking)", L_CNT],
    ["n_puck", "fotograma", "conteo", "Detecciones de puck; >1 indica pucks extra o falsos positivos (sticks)", "Ganar (posesión, tiros)", L_CNT],
    ["n_goal / n_faceoff / n_centriod", "fotograma", "conteo", "Marcas de pista visibles", "Contexto de zona; base para calibración futura", L_CNT],
    ["conf_media_player / conf_media_puck", "fotograma", "0–1", "Confianza media de las detecciones de la clase", "Calidad de datos", "Confianza no equivale a precisión"],
    ["altura_mediana_jugador_px", "fotograma", "px", "Altura mediana de las cajas de patinadores; proxy de zoom/distancia de cámara", "Normalización y tipo de plano", L_PX],
    ["jugadores_centroide_x_norm / _y_norm", "fotograma", "0–1", "Centro del grupo de patinadores (patines) en la imagen", "Ganar (ubicación del juego)", L_PX],
    ["jugadores_dispersion_x_px / _y_px", "fotograma", "px", "Desviación estándar de posiciones de patinadores", "Ganar (espaciamiento, compacidad)", L_PX],
    ["jugadores_area_envolvente_px2", "fotograma", "px²", "Área de la envolvente convexa de los patinadores", "Ganar (ocupación del espacio)", L_PX],
    ["jugadores_dist_vecino_media_px / _alturas", "fotograma", "px / alturas", "Distancia media al compañero/rival más cercano", "Ganar y entrenar (presión, espaciamiento)", "Mezcla ambos equipos: aún no hay asignación de equipo"],
    ["jugadores_tercio_izq / _centro / _der", "fotograma", "conteo", "Patinadores en cada tercio horizontal de la imagen", "Ganar (distribución)", "Tercios de imagen, no zonas de la pista"],
    ["puck_detectado", "fotograma", "0/1", "Hay al menos una detección de puck", "Ganar (visibilidad del puck)", "El puck puede estar oculto o mal detectado"],
    ["puck_x_px / puck_y_px / puck_x_norm / puck_y_norm / puck_conf", "fotograma", "px / 0–1", "Posición del puck de mayor confianza", "Ganar (posesión, tiros)", L_PX],
    ["puck_tercio", "fotograma", "izq/centro/der", "Tercio horizontal de la imagen donde está el puck", "Ganar (zona aproximada)", "Tercios de imagen, no zonas de la pista"],
    ["puck_jugador_mas_cercano_px / _alturas", "fotograma", "px / alturas", "Distancia del puck al patinador más cercano", "Ganar (proxy de posesión/disputa)", "Sin identidad ni equipo del jugador"],
    ["jugadores_a_menos_de_1_altura_del_puck / _3_alturas", "fotograma", "conteo", "Patinadores cerca del puck", "Ganar y entrenar (presión sobre el portador)", "Radio en alturas de jugador, aproximación a escala"],
    ["puck_dist_porteria_px / _alturas", "fotograma", "px / alturas", "Distancia del puck a la portería visible más cercana", "Ganar (peligro, proxy para xG)", "Solo si la portería es visible"],
    ["porteria_visible / portero_visible", "fotograma", "0/1", "Portería o portero detectados", "Ganar (juego en zona de ataque/defensa)", "Depende del encuadre"],
    ["puck_vel_aparente_px_s", "fotograma", "px/s", "Desplazamiento del puck entre fotogramas consecutivos", "Ganar y entrenar (velocidad de pase/tiro)", "Incluye movimiento de cámara y saltos entre pucks distintos"],
    ["segundo + agregados (media, max, %, mediana)", "segundo", "varias", "Resumen por segundo de las features anteriores", "Series temporales para modelos posteriores", "Hereda las limitaciones de las features de fotograma"],
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Features tabulares básicas desde la inferencia HockeyAI")
    parser.add_argument("--results", required=True, type=Path)
    args = parser.parse_args()
    result = build(args.results)
    print(json.dumps(result["timings"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
