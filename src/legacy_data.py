"""Read files saved before the English naming change. Writers always use the current schema."""
from pathlib import Path


LEGACY_FILES = {
    "metrics.json": "metricas.json",
    "detections.csv": "detecciones.csv",
    "annotated_video.mp4": "video_anotado.mp4",
    "frame_features.csv": "features_fotograma.csv",
    "frame_calibration.csv": "calibracion_por_fotograma.csv",
    "trajectories.csv": "trayectorias.csv",
    "report.json": "reporte.json",
}

LEGACY_FIELDS = {
    "ajuste": "fit",
    "alineacion": "alignment",
    "alineacion_baja": "low_alignment",
    "alineacion_candidatas": "alignment_candidates",
    "altura_mediana_jugador_px": "median_skater_height_px",
    "ancho": "width",
    "ancho_linea_azul": "blue_line_width",
    "ancho_linea_central": "center_line_width",
    "apice_area_der": "crease_tip_right",
    "apice_area_izq": "crease_tip_left",
    "area_envolvente_m2": "hull_area_m2",
    "azul_der_banda_cercano": "blue_line_right_boards_near",
    "azul_der_banda_lejano": "blue_line_right_boards_far",
    "azul_izq_banda_cercano": "blue_line_left_boards_near",
    "azul_izq_banda_lejano": "blue_line_left_boards_far",
    "calibracion": "calibration",
    "centro": "center",
    "circulo": "circle",
    "circulo_central_linea_central_cercano": "center_circle_edge_near",
    "circulo_central_linea_central_lejano": "center_circle_edge_far",
    "clase": "object_class",
    "conf_media_player": "mean_player_confidence",
    "conf_media_puck": "mean_puck_confidence",
    "confianza": "confidence",
    "corte": "cut",
    "dentro_pista": "inside_rink",
    "der": "right",
    "deriva_entre_claves": "keyframe_drift",
    "descripcion": "description",
    "desde": "start",
    "desplazamiento_camara_px": "camera_displacement_px",
    "dimensiones": "dimensions",
    "distribucion": "distribution",
    "error_medio_m": "mean_error_m",
    "estado": "state",
    "estado_marca": "landmark_status",
    "exacto_4_puntos": "exact_four_point_fit",
    "fotograma_clave": "keyframe",
    "fotogramas": "frames",
    "fotogramas_clave": "keyframes",
    "fotogramas_desde_clave": "frames_from_keyframe",
    "fuente": "source",
    "hash_der_cercano_exterior": "hash_right_near_outer",
    "hash_der_cercano_interior": "hash_right_near_inner",
    "hash_der_lejano_exterior": "hash_right_far_outer",
    "hash_der_lejano_interior": "hash_right_far_inner",
    "hash_izq_cercano_exterior": "hash_left_near_outer",
    "hash_izq_cercano_interior": "hash_left_near_inner",
    "hash_izq_lejano_exterior": "hash_left_far_outer",
    "hash_izq_lejano_interior": "hash_left_far_inner",
    "hasta": "end",
    "inliers_camara": "camera_inliers",
    "izq": "left",
    "jugadores_a_menos_de_1_altura_del_puck": "skaters_within_one_height_of_puck",
    "jugadores_a_menos_de_3_alturas_del_puck": "skaters_within_three_heights_of_puck",
    "jugadores_area_envolvente_px2": "skater_hull_area_px2",
    "jugadores_centroide_x_norm": "skater_centroid_x_norm",
    "jugadores_centroide_y_norm": "skater_centroid_y_norm",
    "jugadores_dispersion_x_px": "skater_spread_x_px",
    "jugadores_dispersion_y_px": "skater_spread_y_px",
    "jugadores_dist_vecino_media_alturas": "mean_nearest_skater_heights",
    "jugadores_dist_vecino_media_px": "mean_nearest_skater_px",
    "jugadores_tercio_centro": "skaters_center_third",
    "jugadores_tercio_der": "skaters_right_third",
    "jugadores_tercio_izq": "skaters_left_third",
    "largo": "length",
    "largo_hash": "hash_length",
    "linea_azul_desde_centro": "blue_line_from_center",
    "linea_central_banda_cercano": "center_line_boards_near",
    "linea_central_banda_lejano": "center_line_boards_far",
    "linea_gol_der_banda_cercano": "goal_line_right_boards_near",
    "linea_gol_der_banda_lejano": "goal_line_right_boards_far",
    "linea_gol_desde_fondo": "goal_line_from_end",
    "linea_gol_izq_banda_cercano": "goal_line_left_boards_near",
    "linea_gol_izq_banda_lejano": "goal_line_left_boards_far",
    "linea_x": "line_x",
    "linea_y": "line_y",
    "marca": "landmark",
    "metodo": "method",
    "metodo_ajuste": "fitting_method",
    "metodo_marcado": "marking_method",
    "motivo": "reason",
    "nombre": "name",
    "nota": "note",
    "origen": "origin",
    "pies": "feet",
    "pista": "rink",
    "porteria_visible": "goal_visible",
    "portero_visible": "goalie_visible",
    "poste_der_cercano": "goalpost_right_near",
    "poste_der_lejano": "goalpost_right_far",
    "poste_desde_eje": "post_from_axis",
    "poste_izq_cercano": "goalpost_left_near",
    "poste_izq_lejano": "goalpost_left_far",
    "propagada_desde": "propagated_from",
    "puck_detectado": "puck_detected",
    "puck_dist_porteria_alturas": "puck_to_goal_heights",
    "puck_dist_porteria_px": "puck_to_goal_px",
    "puck_jugador_mas_cercano_alturas": "puck_to_nearest_skater_heights",
    "puck_jugador_mas_cercano_px": "puck_to_nearest_skater_px",
    "puck_tercio": "puck_third",
    "puck_vel_aparente_px_s": "apparent_puck_speed_px_s",
    "punto": "point",
    "punto_neutral_der_cercano": "neutral_spot_right_near",
    "punto_neutral_der_lejano": "neutral_spot_right_far",
    "punto_neutral_izq_cercano": "neutral_spot_left_near",
    "punto_neutral_izq_lejano": "neutral_spot_left_far",
    "punto_zona_der_cercano": "zone_spot_right_near",
    "punto_zona_der_lejano": "zone_spot_right_far",
    "punto_zona_izq_cercano": "zone_spot_left_near",
    "punto_zona_izq_lejano": "zone_spot_left_far",
    "puntos": "points",
    "puntos_lateral_desde_eje": "faceoff_spot_from_axis",
    "puntos_neutrales_desde_centro": "neutral_spots_from_center",
    "puntos_zona_desde_linea_gol": "zone_spot_from_goal_line",
    "radio_area_porteria": "crease_radius",
    "radio_circulos": "circle_radius",
    "radio_esquinas": "corner_radius",
    "ratio_camara": "camera_inlier_ratio",
    "referencias": "references",
    "regla": "rule",
    "reserva": "check",
    "reservas": "held_out",
    "residuo_camara_px": "camera_residual_px",
    "residuo_m": "residual_m",
    "rmse_ajuste_m": "fit_rmse_m",
    "rol": "role",
    "segundo": "second",
    "separacion_hash": "hash_spacing",
    "sin_fotograma_clave_en_la_toma": "missing_shot_keyframe",
    "sistema_de_ejes": "axes",
    "subconjunto_no_degenerado": "nondegenerate_subset",
    "supuesta": "assumed",
    "tipo": "kind",
    "toma": "shot",
    "triples_colineales": "collinear_triples",
    "umbral_ransac_m": "ransac_threshold_m",
    "unidad_entrada": "input_unit",
    "unidad_salida": "output_unit",
    "uso": "use",
    "validacion": "validation",
    "valor": "value",
    "verificada": "verified",
    "zonas_excluidas_px": "excluded_regions_px"
}


def input_file(directory: Path, name: str) -> Path:
    current = directory / name
    previous = directory / LEGACY_FILES[name]
    return previous if not current.exists() and previous.is_file() else current


def read_table(directory: Path, name: str):
    import pandas as pd

    path = input_file(directory, name)
    table = pd.read_csv(path)
    if path.name != name:
        table.rename(columns=LEGACY_FIELDS, inplace=True)
        for column in ("puck_third", "reason"):
            if column in table:
                table[column] = table[column].replace(LEGACY_FIELDS)
    return table


def translate_record(value):
    """Normalize saved keys and controlled values while preserving user text and paths."""
    if isinstance(value, list):
        return [translate_record(item) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            key = LEGACY_FIELDS.get(key, key)
            if key in {"use", "landmark", "role", "kind", "state", "input_unit", "landmark_status", "name", "method"} and isinstance(item, str):
                item = LEGACY_FIELDS.get(item, item)
            result[key] = translate_record(item)
        return result
    return value
