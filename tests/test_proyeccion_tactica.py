"""Pruebas de la proyección a pista 2D: geometría sintética, calibración guardada y seguimiento."""
import math

import numpy as np
import pytest

from src import ROOT
from src.calibracion_pista import ETIQUETAS_MARCAS, calibrar_fotograma, cargar_calibracion
from src.homografia import distancia_m, encadenar, estimar_homografia, imagen_a_pista, proyectar, verificar_distribucion
from src.pista import PIE, cargar_pista
import pandas as pd

from src.proyeccion_tactica import PUCK_TRACK_ID, camara_sintetica, proyectar_puck, prueba_sintetica
from src.seguimiento import seguir

PISTA = cargar_pista()


def test_distancia_3_4_5():
    assert distancia_m(0, 0, 3, 4) == pytest.approx(5.0)
    assert distancia_m(1.5, -2.0, 4.5, 2.0) == pytest.approx(5.0)


def test_prueba_sintetica_completa():
    r = prueba_sintetica(PISTA)
    assert r["superada"], r
    assert r["distancia_3_4_m"] == pytest.approx(5.0, abs=1e-6)
    assert r["escala_1m_m"] == pytest.approx(1.0, abs=1e-6)


def test_direccion_imagen_a_pista():
    G = camara_sintetica()
    m = PISTA.marcas()
    nombres = ["punto_neutral_izq_lejano", "punto_neutral_der_lejano", "punto_neutral_izq_cercano", "punto_neutral_der_cercano"]
    mundo = np.array([m[n] for n in nombres])
    H = estimar_homografia(proyectar(G, mundo), mundo)["H"]
    # Píxeles → metros: el centro de la pista visto en la imagen vuelve a (0, 0).
    assert np.allclose(imagen_a_pista(H, proyectar(G, [[0, 0]])), [[0, 0]], atol=1e-6)


def test_umbral_ransac_en_metros():
    G = camara_sintetica()
    m = PISTA.marcas()
    nombres = ["punto_neutral_izq_lejano", "punto_neutral_der_lejano", "punto_neutral_izq_cercano", "punto_neutral_der_cercano",
               "linea_central_banda_lejano", "punto_zona_der_lejano", "punto_zona_izq_cercano", "azul_der_banda_lejano"]
    mundo = np.array([m[n] for n in nombres])
    img = proyectar(G, mundo)
    lejos = mundo.copy(); lejos[2] += [1.0, 1.0]     # 1.41 m > 0.5 m → outlier
    assert not estimar_homografia(img, lejos, 0.5)["inliers"][2]
    cerca = mundo.copy(); cerca[2] += [0.2, 0.0]     # 0.2 m < 2.0 m → inlier con umbral amplio
    assert estimar_homografia(img, cerca, 2.0)["inliers"].all()


def test_configuracion_degenerada():
    with pytest.raises(ValueError):
        verificar_distribucion([[0, 0], [5, 0], [10, 0], [15, 0]])
    with pytest.raises(ValueError):
        verificar_distribucion([[0, 0], [1, 0], [0, 1]])


def test_encadenar_paneo_sintetico():
    H = np.eye(3)
    T = np.array([[1, 0, -20.0], [0, 1, 0], [0, 0, 1]])  # cada fotograma la imagen se desplaza 20 px
    movs = {t: np.linalg.inv(T) for t in range(1, 6)}
    Ht = encadenar(H, movs, 0, 5)
    assert np.allclose(proyectar(Ht, [[0, 0]]), [[100, 0]])
    assert np.allclose(encadenar(Ht, movs, 5, 0), H)


def test_dimensiones_pista():
    assert PISTA.largo == pytest.approx(200 * PIE)
    assert PISTA.ancho == pytest.approx(85 * PIE)
    m = PISTA.marcas()
    assert m["punto_zona_der_lejano"] == pytest.approx((69 * PIE, 22 * PIE))
    assert PISTA.estado_marca("azul_izq_banda_lejano") == "supuesta"
    assert PISTA.estado_marca("punto_zona_der_cercano") == "verificada"


def test_etiquetas_de_todas_las_marcas_y_numeros_de_la_guia():
    nombres = sorted(PISTA.marcas())
    assert set(ETIQUETAS_MARCAS) == set(nombres)
    assert len(set(ETIQUETAS_MARCAS.values())) == len(nombres)
    for numero, etiqueta in {
        4: "Right blue line at far boards",
        8: "Near edge of center circle",
        19: "Center line at far boards",
        29: "Far right neutral-zone faceoff spot",
    }.items():
        assert ETIQUETAS_MARCAS[nombres[numero - 1]] == etiqueta


def test_calibracion_guardada_reservas_bajo_un_metro():
    cal = cargar_calibracion(ROOT / "calibraciones" / "videoplayback_0_15s.json")
    for kf in cal["fotogramas_clave"]:
        if kf["rol"] != "calibracion":
            continue
        r = calibrar_fotograma(kf, PISTA, cal["umbral_ransac_m"])
        assert r["rmse_inliers_m"] < 0.2, (kf["frame_id"], r["rmse_inliers_m"])
        assert all(e["error_m"] < 1.0 for e in r["reservas"]), (kf["frame_id"], r["reservas"])


def test_seguimiento_ids_estables_y_corte():
    frames = list(range(10))
    T = np.array([[1, 0, 15.0], [0, 1, 0], [0, 0, 1]])  # paneo: la escena se mueve 15 px/fotograma en la imagen
    movs = {t: np.linalg.inv(T) for t in frames[1:]}
    dets = {}
    for t in frames:
        dets[t] = [{"clase": "player", "conf": 0.9, "caja": [100 + 15 * t, 200, 140 + 15 * t, 300]},
                   {"clase": "goalie", "conf": 0.9, "caja": [600 + 15 * t, 220, 660 + 15 * t, 320]}]
    filas, roles = seguir(frames, dets, movs, cortes=set())
    ids = {f["track_id"] for f in filas}
    assert len(ids) == 2
    assert sorted(roles.values()) == ["goalie", "player"]
    filas2, _ = seguir(frames, dets, movs, cortes={5})
    assert len({f["track_id"] for f in filas2}) == 4  # el corte reinicia los IDs


def test_puck_una_deteccion_por_fotograma_y_centro_de_caja():
    G = camara_sintetica()
    m = PISTA.marcas()
    nombres = ["punto_neutral_izq_lejano", "punto_neutral_der_lejano", "punto_neutral_izq_cercano", "punto_neutral_der_cercano"]
    mundo = np.array([m[n] for n in nombres])
    H = estimar_homografia(proyectar(G, mundo), mundo)["H"]
    u, v = proyectar(G, [[3.0, -2.0]])[0]          # el puck está en (3, -2) m
    det = pd.DataFrame([
        {"frame_id": 0, "class_name": "puck", "confidence": 0.6, "x1": u - 12, "y1": v - 10, "x2": u + 12, "y2": v + 10},
        {"frame_id": 0, "class_name": "puck", "confidence": 0.3, "x1": 10, "y1": 10, "x2": 30, "y2": 30},   # duplicado
        {"frame_id": 1, "class_name": "puck", "confidence": 0.5, "x1": u - 12, "y1": v - 10, "x2": u + 12, "y2": v + 10},
        {"frame_id": 1, "class_name": "player", "confidence": 0.9, "x1": 0, "y1": 0, "x2": 50, "y2": 120},
    ])
    cal = pd.DataFrame({"calibration_valid": [1, 0]}, index=[0, 1])
    puck, descartadas = proyectar_puck(det, {0: H, 1: H}, cal, PISTA, pd.Series([0.0, 1 / 60], index=[0, 1]))
    assert descartadas == 1
    assert list(puck.frame_id) == [0, 1] and (puck.track_id == PUCK_TRACK_ID).all()
    assert puck.loc[0, "confianza"] == pytest.approx(0.6)
    assert (puck.loc[0, "x_m"], puck.loc[0, "y_m"]) == (pytest.approx(3.0, abs=1e-6), pytest.approx(-2.0, abs=1e-6))
    assert puck.loc[1, "calibration_valid"] == 0 and np.isnan(puck.loc[1, "x_m"])   # sin calibración no hay posición
