"""De las cajas que da el modelo a los numeros de los dados. Lo usan evaluar_reales.py y exportar_web.py,
y web/lector.js hace lo mismo (los tests comprueban que dan igual)."""
from collections import Counter

UMBRAL_CARA = 0.4  # confianza minima para aceptar una cara (el modelo se llama con 0.25 para ver tambien los puntos)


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


def leer(filas):
    """filas: (clase, confianza, [x1, y1, x2, y2]) con confianza 0.25 o mas; clase 0..5 = cara, 6 = punto.
    Devuelve (por_clase, por_puntos): Counter de numeros 1..6 segun la clase de la cara o los puntos dentro de su caja."""
    caras = [(c, p, b) for c, p, b in filas if int(c) < 6 and p >= UMBRAL_CARA]
    puntos = [b for c, _, b in filas if int(c) == 6]
    por_clase = Counter(int(c) + 1 for c, _, _ in caras)
    por_puntos = Counter()
    for caja in caras_sin_repetir([(p, b) for _, p, b in caras]):
        n = sum(caja[0] <= (q[0] + q[2]) / 2 <= caja[2] and caja[1] <= (q[1] + q[3]) / 2 <= caja[3] for q in puntos)
        por_puntos[min(max(n, 1), 6)] += 1
    return por_clase, por_puntos
