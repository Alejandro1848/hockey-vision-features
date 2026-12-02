"""Plantilla 2D de la pista en metros: marcas conocidas y líneas para dibujar.

Sistema de ejes (ver config/pista_nhl.json):
    origen en el centro de la pista; x a lo largo (positivo hacia la zona derecha de la cámara
    principal); y a lo ancho (positivo hacia la banda lejana). Unidades: metros.
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PIE = 0.3048
CONFIG_PISTA = Path(__file__).resolve().parents[1] / "config" / "pista_nhl.json"


@dataclass(frozen=True)
class Pista:
    largo: float          # m
    ancho: float          # m
    radio_esquinas: float
    linea_gol: float      # |x| de las líneas de gol
    linea_azul: float     # |x| del centro de las líneas azules
    radio_circulo: float
    punto_zona_x: float
    punto_lateral_y: float
    punto_neutral_x: float
    radio_area: float
    separacion_hash: float
    largo_hash: float
    poste_y: float        # |y| del centro de los postes
    estados: dict         # nombre -> "verificada" | "supuesta"

    @property
    def semilargo(self) -> float:
        return self.largo / 2

    @property
    def semiancho(self) -> float:
        return self.ancho / 2

    def y_banda_en(self, x: float) -> float:
        """|y| de la banda en la abscisa x, considerando las esquinas redondeadas."""
        cx = self.semilargo - self.radio_esquinas
        if abs(x) <= cx:
            return self.semiancho
        dx = abs(x) - cx
        if dx > self.radio_esquinas:
            return float("nan")
        return self.semiancho - self.radio_esquinas + math.sqrt(self.radio_esquinas ** 2 - dx ** 2)

    def marcas(self) -> dict[str, tuple[float, float]]:
        """Puntos identificables en el hielo, en metros."""
        m = {"centro": (0.0, 0.0)}
        b = self.semiancho
        for s_y, lado_y in ((1, "lejano"), (-1, "cercano")):
            m[f"linea_central_banda_{lado_y}"] = (0.0, s_y * b)
            m[f"circulo_central_linea_central_{lado_y}"] = (0.0, s_y * self.radio_circulo)
            for s_x, lado_x in ((-1, "izq"), (1, "der")):
                m[f"azul_{lado_x}_banda_{lado_y}"] = (s_x * self.linea_azul, s_y * b)
                m[f"punto_neutral_{lado_x}_{lado_y}"] = (s_x * self.punto_neutral_x, s_y * self.punto_lateral_y)
                m[f"punto_zona_{lado_x}_{lado_y}"] = (s_x * self.punto_zona_x, s_y * self.punto_lateral_y)
                # Punto medio entre el par de marcas hash, sobre el círculo: exterior (hacia la banda) e interior.
                m[f"hash_{lado_x}_{lado_y}_exterior"] = (s_x * self.punto_zona_x,
                                                         s_y * (self.punto_lateral_y + self.radio_circulo))
                m[f"hash_{lado_x}_{lado_y}_interior"] = (s_x * self.punto_zona_x,
                                                         s_y * (self.punto_lateral_y - self.radio_circulo))
                m[f"linea_gol_{lado_x}_banda_{lado_y}"] = (s_x * self.linea_gol, s_y * self.y_banda_en(self.linea_gol))
        for s_x, lado_x in ((-1, "izq"), (1, "der")):
            m[f"apice_area_{lado_x}"] = (s_x * (self.linea_gol - self.radio_area), 0.0)
            for s_y, lado_y in ((1, "lejano"), (-1, "cercano")):
                m[f"poste_{lado_x}_{lado_y}"] = (s_x * self.linea_gol, s_y * self.poste_y)
        return m

    def estado_marca(self, nombre: str) -> str:
        """'supuesta' si la posición depende de una dimensión no verificada."""
        if nombre.startswith("azul_"):
            return self.estados.get("linea_azul_desde_centro", "supuesta")
        if nombre.startswith("punto_neutral_"):
            return self.estados.get("puntos_neutrales_desde_centro", "supuesta")
        if nombre.startswith("poste_"):
            return self.estados.get("poste_desde_eje", "supuesta")
        return "verificada"

    def polilineas(self, paso: float = 0.25) -> list[tuple[str, np.ndarray]]:
        """Líneas de la plantilla como polilíneas (N x 2, metros) con su color lógico."""
        L, B, R = self.semilargo, self.semiancho, self.radio_esquinas
        out = []
        # Contorno con esquinas redondeadas.
        pts = []
        for cx, cy, a0 in ((L - R, B - R, 0), (-(L - R), B - R, 90), (-(L - R), -(B - R), 180), (L - R, -(B - R), 270)):
            for a in np.arange(a0, a0 + 90 + 1e-9, 5):
                pts.append((cx + R * math.cos(math.radians(a)), cy + R * math.sin(math.radians(a))))
        pts.append(pts[0])
        out.append(("banda", np.array(pts)))
        out.append(("roja", np.array([[0, -B], [0, B]])))
        for s in (-1, 1):
            out.append(("azul", np.array([[s * self.linea_azul, -B], [s * self.linea_azul, B]])))
            yg = self.y_banda_en(self.linea_gol)
            out.append(("roja", np.array([[s * self.linea_gol, -yg], [s * self.linea_gol, yg]])))
            # Área de portería (semicírculo de radio 6 pies hacia el centro de la pista).
            a = np.linspace(-90, 90, 37)
            out.append(("area", np.column_stack([s * (self.linea_gol - self.radio_area * np.cos(np.radians(a))),
                                                 self.radio_area * np.sin(np.radians(a))])))
        a = np.linspace(0, 360, 73)
        circ = lambda cx, cy: np.column_stack([cx + self.radio_circulo * np.cos(np.radians(a)),
                                               cy + self.radio_circulo * np.sin(np.radians(a))])
        out.append(("azul", circ(0, 0)))
        for sx in (-1, 1):
            for sy in (-1, 1):
                cx, cy = sx * self.punto_zona_x, sy * self.punto_lateral_y
                out.append(("roja", circ(cx, cy)))
                h = self.separacion_hash / 2
                for dy in (self.radio_circulo, -self.radio_circulo):
                    for dx in (-h, h):
                        y0 = cy + dy
                        out.append(("roja", np.array([[cx + dx, y0], [cx + dx, y0 + np.sign(dy) * self.largo_hash]])))
        return out

    def puntos_faceoff(self) -> list[tuple[float, float]]:
        p = [(0.0, 0.0)]
        for sx in (-1, 1):
            for sy in (-1, 1):
                p += [(sx * self.punto_zona_x, sy * self.punto_lateral_y), (sx * self.punto_neutral_x, sy * self.punto_lateral_y)]
        return p

    def contiene(self, x: float, y: float, margen: float = 0.0) -> bool:
        if abs(x) > self.semilargo + margen:
            return False
        yb = self.y_banda_en(min(abs(x), self.semilargo))
        return abs(y) <= (yb if not math.isnan(yb) else 0) + margen


def cargar_pista(path: Path = CONFIG_PISTA) -> Pista:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    dim = d["dimensiones"]
    f = PIE if d.get("unidad_entrada", "pies") == "pies" else 1.0
    v = lambda k: float(dim[k]["valor"]) * f
    return Pista(largo=v("largo"), ancho=v("ancho"), radio_esquinas=v("radio_esquinas"),
                 linea_gol=v("largo") / 2 - v("linea_gol_desde_fondo"), linea_azul=v("linea_azul_desde_centro"),
                 radio_circulo=v("radio_circulos"),
                 punto_zona_x=v("largo") / 2 - v("linea_gol_desde_fondo") - v("puntos_zona_desde_linea_gol"),
                 punto_lateral_y=v("puntos_lateral_desde_eje"), punto_neutral_x=v("puntos_neutrales_desde_centro"),
                 radio_area=v("radio_area_porteria"), separacion_hash=v("separacion_hash"), largo_hash=v("largo_hash"),
                 poste_y=v("poste_desde_eje"), estados={k: e["estado"] for k, e in dim.items()})
