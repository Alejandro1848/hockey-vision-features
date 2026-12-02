"""Seguimiento mínimo sobre detecciones guardadas (sin volver a ejecutar YOLO).

Asociación por IoU con el algoritmo húngaro. Antes de asociar, la caja de cada track se
mueve con el movimiento de cámara estimado (compensación de cámara) y con su velocidad
aparente reciente. Los tracks se reinician en cada corte de toma.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.homografia import proyectar

GRUPO = {"player": "patinador", "goalie": "patinador", "referee": "arbitro"}


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre cajas a (N x 4) y b (M x 4) en formato x1, y1, x2, y2."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda c: (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def nms_patinadores(dets: list[dict], umbral: float = 0.7) -> list[dict]:
    """Elimina duplicados player/goalie sobre la misma persona (se conserva la de mayor confianza)."""
    dets = sorted(dets, key=lambda d: -d["conf"])
    keep = []
    for d in dets:
        if all(GRUPO[d["clase"]] != GRUPO[k["clase"]] or
               iou(np.array([d["caja"]]), np.array([k["caja"]]))[0, 0] < umbral for k in keep):
            keep.append(d)
    return keep


def mover_caja(caja, A: np.ndarray) -> np.ndarray:
    """Transforma una caja con una homografía de imagen (se usan sus cuatro esquinas)."""
    x1, y1, x2, y2 = caja
    p = proyectar(A, [[x1, y1], [x2, y1], [x1, y2], [x2, y2]])
    if not np.isfinite(p).all():
        return np.asarray(caja, float)
    return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])


@dataclass
class Track:
    id: int
    grupo: str
    caja: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    perdidos: int = 0
    votos: dict = field(default_factory=dict)


def seguir(frames: list[int], detecciones: dict[int, list[dict]], movimientos: dict, cortes: set[int],
           iou_min: float = 0.2, max_perdidos: int = 15, conf_nueva: float = 0.35) -> tuple[list[dict], dict]:
    """Devuelve (filas observadas, rol final por track).

    detecciones[t]: lista de dicts con clase, conf y caja (x1, y1, x2, y2) en píxeles originales.
    movimientos[t]: homografía que lleva el fotograma t al t-1 (o None si no se pudo estimar).
    """
    activos: list[Track] = []
    siguiente = 1
    filas, votos = [], {}
    for t in frames:
        if t in cortes:
            activos = []
        M = movimientos.get(t)
        A = np.linalg.inv(M) if M is not None else np.eye(3)  # anterior → actual
        for tr in activos:
            c = mover_caja(tr.caja, A)
            tr.caja = c + np.r_[tr.vel, tr.vel]
        dets = nms_patinadores([d for d in detecciones.get(t, []) if d["clase"] in GRUPO])
        asignado_d, asignado_t = set(), set()
        for grupo in ("patinador", "arbitro"):
            ti = [i for i, tr in enumerate(activos) if tr.grupo == grupo]
            di = [j for j, d in enumerate(dets) if GRUPO[d["clase"]] == grupo]
            if not ti or not di:
                continue
            m = iou(np.array([activos[i].caja for i in ti]), np.array([dets[j]["caja"] for j in di]))
            # Segundo criterio para movimientos rápidos: centros cercanos respecto a la altura de la caja.
            ct = np.array([[(activos[i].caja[0] + activos[i].caja[2]) / 2, activos[i].caja[3]] for i in ti])
            cd = np.array([[(dets[j]["caja"][0] + dets[j]["caja"][2]) / 2, dets[j]["caja"][3]] for j in di])
            alt = np.array([max(1.0, activos[i].caja[3] - activos[i].caja[1]) for i in ti])
            dn = np.linalg.norm(ct[:, None] - cd[None], axis=2) / alt[:, None]
            coste = np.where(m >= iou_min, 1 - m, np.where(dn < 0.35, 1.0 + dn, 9.0))
            r, c = linear_sum_assignment(coste)
            for a, b in zip(r, c):
                if coste[a, b] < 9.0:
                    tr, d = activos[ti[a]], dets[di[b]]
                    nueva = np.asarray(d["caja"], float)
                    centro = lambda k: np.array([(k[0] + k[2]) / 2, (k[1] + k[3]) / 2])
                    tr.vel = 0.5 * tr.vel + 0.5 * (centro(nueva) - centro(tr.caja - np.r_[tr.vel, tr.vel]))
                    tr.caja, tr.perdidos = nueva, 0
                    tr.votos[d["clase"]] = tr.votos.get(d["clase"], 0) + d["conf"]
                    asignado_t.add(ti[a])
                    asignado_d.add(di[b])
                    filas.append({"frame_id": t, "track_id": tr.id, "clase": d["clase"], "conf": d["conf"],
                                  "x1": nueva[0], "y1": nueva[1], "x2": nueva[2], "y2": nueva[3]})
        for i, tr in enumerate(activos):
            if i not in asignado_t:
                tr.perdidos += 1
                tr.vel *= 0.5
        activos = [tr for tr in activos if tr.perdidos <= max_perdidos]
        for j, d in enumerate(dets):
            if j not in asignado_d and d["conf"] >= conf_nueva:
                tr = Track(siguiente, GRUPO[d["clase"]], np.asarray(d["caja"], float), votos={d["clase"]: d["conf"]})
                siguiente += 1
                activos.append(tr)
                filas.append({"frame_id": t, "track_id": tr.id, "clase": d["clase"], "conf": d["conf"],
                              "x1": d["caja"][0], "y1": d["caja"][1], "x2": d["caja"][2], "y2": d["caja"][3]})
        for tr in activos:
            votos[tr.id] = tr.votos
    roles = {}
    for f in filas:
        roles.setdefault(f["track_id"], {})
    for tid in roles:
        v = votos.get(tid, {})
        roles[tid] = max(v, key=v.get) if v else "player"
    return filas, roles
