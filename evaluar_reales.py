"""Nota real: compara los numeros de tus fotos con lo que predice cada modelo.
Por foto se compara el conjunto de numeros (no la posicion), asi que es una nota algo generosa.
Las fotos van en dos grupos: DESARROLLO (las mire mientras cambiaba el generador) y NUEVAS (no las use
para decidir nada). La nota honesta es la de NUEVAS.
Si el modelo tiene la clase "punto" (6), tambien sale la nota contando los puntos dentro de cada caja ([puntos]).
Uso: python evaluar_reales.py runs/dados-5/weights/best.pt [otro.pt ...]"""
import sys
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

CARPETA = Path(__file__).resolve().parent / "reales"
# inicio del nombre de la foto -> numeros reales de sus dados
DESARROLLO = {
    "dados-en-el-fondo-de-madera-de-la-tabla-del-vintage": [4, 5, 5, 6],
    "dados-en-el-vector-de-madera": [5, 3, 1, 4, 4, 3],
    "dados-en-la-mesa-de-madera-fondo-para-los-juegos-casino": [1, 1, 1, 4, 4, 4, 4, 1, 3],
    "game-7634718": [1, 6, 2, 4, 1],
    "game-chance-concept": [5, 5, 6, 4, 4],
    "imag1es": [3, 5],
    "images": [5, 2, 5, 6, 5],
    "white-dice-on-wooden-table": [5, 6, 3, 4, 5],
}
NUEVAS = {
    "image1s": [5, 4, 1, 2, 6],
    "fondo rojo": [5, 2, 2, 6, 1],
    "white-game-dice-black-dots": [4, 6],
    "dices-isolated-on-red-background-260nw-2669020489": [2, 3, 2, 4, 2],
    "los-dados-para-arriba-se-cierran": [5, 6],
    "dados": [2, 3, 2, 3, 5],
    "il_570xN": [3, 4, 5, 6, 6],
}
VERDAD = {**DESARROLLO, **NUEVAS}


def foto_y_verdad():
    for foto in sorted(CARPETA.glob("*.*")):
        claves = [k for k in VERDAD if foto.stem.startswith(k)]
        if not claves:
            print(f"aviso: sin numeros para {foto.name}, se ignora")
            continue
        clave = max(claves, key=len)  # gana el nombre mas largo: "dados" no se confunde con "dados-en-el-..."
        yield foto, Counter(VERDAD[clave]), "desarrollo" if clave in DESARROLLO else "nuevas"


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0


def caras_sin_repetir(cajas):
    """cajas: lista de (conf, caja). Quita las que se pisan, se queda con la de mas confianza."""
    elegidas = []
    for conf, caja in sorted(cajas, reverse=True):
        if all(iou(caja, e) < 0.5 for e in elegidas):
            elegidas.append(caja)
    return elegidas


def main():
    pares = list(foto_y_verdad())
    assert len(pares) == len(VERDAD), f"faltan fotos en reales: {len(pares)} de {len(VERDAD)}"
    for modelo in sys.argv[1:]:
        m = YOLO(modelo)
        tiene_puntos = len(m.names) > 6  # modelos nuevos: clase 6 = punto de la cara de arriba
        g = {t: {k: {"bien": 0, "dados": 0} for k in ("desarrollo", "nuevas")} for t in ("clase", "puntos")}
        falsos = exactas = exactas_p = 0
        for foto, verdad, grupo in pares:
            r = m.predict(str(foto), conf=0.25, verbose=False, device="cpu")[0]
            filas = list(zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()))
            caras = [(c, p, b) for c, p, b in filas if int(c) < 6 and p >= 0.4]
            pred = Counter(int(c) + 1 for c, _, _ in caras)
            ok = sum((pred & verdad).values())
            falsos += sum(pred.values()) - ok
            exactas += pred == verdad
            g["clase"][grupo]["bien"] += ok
            g["clase"][grupo]["dados"] += sum(verdad.values())
            if tiene_puntos:
                puntos = [b for c, _, b in filas if int(c) == 6]
                conteo = Counter()
                for caja in caras_sin_repetir([(p, b) for _, p, b in caras]):
                    n = sum(caja[0] <= (q[0] + q[2]) / 2 <= caja[2] and caja[1] <= (q[1] + q[3]) / 2 <= caja[3] for q in puntos)
                    conteo[min(max(n, 1), 6)] += 1
                g["puntos"][grupo]["bien"] += sum((conteo & verdad).values())
                g["puntos"][grupo]["dados"] += sum(verdad.values())
                exactas_p += conteo == verdad
        for tipo in ("clase", "puntos"):
            if tipo == "puntos" and not tiene_puntos:
                continue
            d, n = g[tipo]["desarrollo"], g[tipo]["nuevas"]
            bien, total = d["bien"] + n["bien"], d["dados"] + n["dados"]
            extra = (f" | sobran {falsos} | fotos exactas {exactas}/{len(pares)}" if tipo == "clase"
                     else f" | fotos exactas {exactas_p}/{len(pares)}")
            print(f"RESULTADO {modelo} [{tipo}]: desarrollo {d['bien']}/{d['dados']} | nuevas {n['bien']}/{n['dados']} | "
                  f"total {bien}/{total} ({100 * bien / total:.0f}%)" + extra)


if __name__ == "__main__":
    main()
