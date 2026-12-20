// Lee los dados de una foto con el modelo ONNX. Sin dependencias: sirve en el navegador y en Node (tests).
// Hace lo mismo que exportar_web.py + lector.py; los tests comprueban que dan el mismo resultado.

export const TAM = 640;
export const CONF = 0.25; // confianza minima de cualquier caja (caras y puntos)
export const UMBRAL_CARA = 0.4; // confianza minima para aceptar una cara

// Redondeo al par mas cercano (como cvRound)
function redondear(v) {
  const f = Math.floor(v);
  const d = v - f;
  return d < 0.5 ? f : d > 0.5 ? f + 1 : f % 2 === 0 ? f : f + 1;
}

/** Cambia el tamano de una foto RGBA igual que cv2.resize(INTER_LINEAR) en 8 bits: coeficientes enteros de 11 bits. */
function redimensionar(rgba, ancho, alto, nw, nh) {
  const escalaX = ancho / nw;
  const escalaY = alto / nh;
  const xofs = new Int32Array(nw);
  const xa0 = new Int32Array(nw);
  const xa1 = new Int32Array(nw);
  for (let dx = 0; dx < nw; dx++) {
    let fx = Math.fround((dx + 0.5) * escalaX - 0.5);
    let sx = Math.floor(fx);
    fx = Math.fround(fx - sx);
    if (sx < 0) { fx = 0; sx = 0; }
    if (sx >= ancho - 1) { fx = 0; sx = ancho - 1; }
    xofs[dx] = sx;
    xa0[dx] = redondear(Math.fround(1 - fx) * 2048);
    xa1[dx] = redondear(fx * 2048);
  }
  const fila = (sy) => {
    // pasada horizontal de una fila de la foto original
    const h = new Int32Array(nw * 3);
    for (let dx = 0; dx < nw; dx++) {
      const p0 = (sy * ancho + xofs[dx]) * 4;
      const p1 = (sy * ancho + Math.min(xofs[dx] + 1, ancho - 1)) * 4;
      for (let c = 0; c < 3; c++) h[dx * 3 + c] = rgba[p0 + c] * xa0[dx] + rgba[p1 + c] * xa1[dx];
    }
    return h;
  };
  const salida = new Uint8ClampedArray(nw * nh * 4);
  const cache = new Map();
  const dame = (sy) => { if (!cache.has(sy)) cache.set(sy, fila(sy)); return cache.get(sy); };
  for (let dy = 0; dy < nh; dy++) {
    let fy = Math.fround((dy + 0.5) * escalaY - 0.5);
    const sy = Math.floor(fy);
    fy = Math.fround(fy - sy);
    const b0 = redondear(Math.fround(1 - fy) * 2048);
    const b1 = redondear(fy * 2048);
    const r0 = dame(Math.min(Math.max(sy, 0), alto - 1));
    const r1 = dame(Math.min(Math.max(sy + 1, 0), alto - 1));
    for (let dx = 0; dx < nw; dx++) {
      for (let c = 0; c < 3; c++) {
        salida[(dy * nw + dx) * 4 + c] = Math.floor((r0[dx * 3 + c] * b0 + r1[dx * 3 + c] * b1 + 2097152) / 4194304);
      }
    }
    for (const k of cache.keys()) if (k < sy - 1) cache.delete(k);
  }
  return salida;
}

/** Foto RGBA (ancho x alto) -> cuadrado 640x640 con bordes grises, en el formato que espera el modelo. */
export function preparar(rgba, ancho, alto) {
  const s = Math.min(TAM / alto, TAM / ancho);
  const nh = Math.round(alto * s);
  const nw = Math.round(ancho * s);
  const top = Math.floor((TAM - nh) / 2);
  const left = Math.floor((TAM - nw) / 2);
  const plano = TAM * TAM;
  const datos = new Float32Array(3 * plano).fill(114 / 255);
  const foto = nh === alto && nw === ancho ? rgba : redimensionar(rgba, ancho, alto, nw, nh);
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const destino = (top + y) * TAM + left + x;
      for (let c = 0; c < 3; c++) datos[c * plano + destino] = foto[(y * nw + x) * 4 + c] / 255;
    }
  }
  return { datos, s, left, top };
}

/** Pasa la foto por el modelo. Tensor es ort.Tensor (de onnxruntime-web o -node). Devuelve cajas en pixeles de la foto. */
export async function inferir(sesion, Tensor, rgba, ancho, alto) {
  const { datos, s, left, top } = preparar(rgba, ancho, alto);
  const entrada = new Tensor("float32", datos, [1, 3, TAM, TAM]);
  const salida = await sesion.run({ [sesion.inputNames[0]]: entrada });
  const sal = salida[sesion.outputNames[0]].data; // [1, 1000, 6]: x1, y1, x2, y2, confianza, clase
  const filas = [];
  for (let i = 0; i + 5 < sal.length; i += 6) {
    const conf = sal[i + 4];
    if (conf >= CONF) {
      filas.push({
        clase: Math.round(sal[i + 5]),
        conf,
        caja: [(sal[i] - left) / s, (sal[i + 1] - top) / s, (sal[i + 2] - left) / s, (sal[i + 3] - top) / s],
      });
    }
  }
  return filas;
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union ? inter / union : 0;
}

function carasSinRepetir(caras) {
  const orden = [...caras].sort((a, b) => {
    if (b.conf !== a.conf) return b.conf - a.conf;
    for (let i = 0; i < 4; i++) if (b.caja[i] !== a.caja[i]) return b.caja[i] - a.caja[i];
    return 0;
  });
  const elegidas = [];
  for (const f of orden) if (elegidas.every((e) => iou(f.caja, e.caja) < 0.5)) elegidas.push(f);
  return elegidas;
}

/** Cajas del modelo -> dados. porClase: numero segun la clase de cada cara; porPuntos: contando puntos dentro de cada caja. */
export function leer(filas) {
  const caras = filas.filter((f) => f.clase < 6 && f.conf >= UMBRAL_CARA);
  const puntos = filas.filter((f) => f.clase === 6).map((f) => f.caja);
  const dados = carasSinRepetir(caras).map((f) => {
    const dentro = puntos.filter((q) => {
      const cx = (q[0] + q[2]) / 2;
      const cy = (q[1] + q[3]) / 2;
      return f.caja[0] <= cx && cx <= f.caja[2] && f.caja[1] <= cy && cy <= f.caja[3];
    });
    return { caja: f.caja, conf: f.conf, clase: f.clase + 1, valor: Math.min(Math.max(dentro.length, 1), 6), puntos: dentro };
  });
  const asc = (a, b) => a - b;
  return {
    porClase: caras.map((f) => f.clase + 1).sort(asc),
    porPuntos: dados.map((d) => d.valor).sort(asc),
    dados,
  };
}
