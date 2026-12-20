"""Exporta un modelo entrenado a ONNX para la web (web/modelo/dados.onnx) y prepara 4 fotos de ejemplo con lo que
la web debe leer en ellas (web/tests/esperado.json). Los tests de la web comprueban esos resultados.
Uso: python exportar_web.py runs/dados-8/weights/best.pt"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

from lector import leer

RAIZ = Path(__file__).resolve().parent
WEB = RAIZ / "web"
TAM = 640
CONF = 0.25


def letterbox(img):
    """Foto -> cuadrado 640x640 con bordes grises (114). web/lector.js hace lo mismo."""
    h, w = img.shape[:2]
    s = min(TAM / h, TAM / w)
    nh, nw = round(h * s), round(w * s)
    r = img if (nh, nw) == (h, w) else cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (TAM - nh) // 2, (TAM - nw) // 2
    lienzo = np.full((TAM, TAM, 3), 114, np.uint8)
    lienzo[top:top + nh, left:left + nw] = r
    return lienzo, s, left, top


def detectar(sesion, img):
    """Devuelve (clase, confianza, [x1, y1, x2, y2]) en pixeles de la foto original, con confianza 0.25 o mas."""
    lb, s, left, top = letterbox(img)
    x = np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
    salida = sesion.run(None, {sesion.get_inputs()[0].name: x})[0][0]
    return [(c, conf, [(x1 - left) / s, (y1 - top) / s, (x2 - left) / s, (y2 - top) / s])
            for x1, y1, x2, y2, conf, c in salida.tolist() if conf >= CONF]


def main():
    onnx = Path(YOLO(sys.argv[1]).export(format="onnx", imgsz=TAM, simplify=True, half=False, dynamic=False,
                                         device="cpu", end2end=True))
    for carpeta in ("modelo", "ejemplos", "tests"):
        (WEB / carpeta).mkdir(parents=True, exist_ok=True)
    shutil.copy(onnx, WEB / "modelo" / "dados.onnx")
    sesion = ort.InferenceSession(str(WEB / "modelo" / "dados.onnx"), providers=["CPUExecutionProvider"])

    fotos = sorted((RAIZ / "output" / "images").glob("*.png"))
    esperado = []
    for i, foto in enumerate(fotos[:: len(fotos) // 4][:4], 1):
        destino = WEB / "ejemplos" / f"ejemplo-{i}.png"
        shutil.copy(foto, destino)
        filas = detectar(sesion, cv2.imread(str(destino)))
        por_clase, por_puntos = leer(filas)
        esperado.append({"archivo": destino.name, "filas": len(filas),
                         "clase": sorted(por_clase.elements()), "puntos": sorted(por_puntos.elements())})
    (WEB / "tests" / "esperado.json").write_text(json.dumps(esperado, indent=2), encoding="utf-8")
    print("LISTO", (WEB / "modelo" / "dados.onnx").stat().st_size // 1_000_000, "MB", len(esperado), "ejemplos")


if __name__ == "__main__":
    main()
