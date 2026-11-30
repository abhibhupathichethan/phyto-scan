import { PLANT_VILLAGE_CLASSES } from '../../database/plantVillage.ts';

const NUM_CLASSES = PLANT_VILLAGE_CLASSES.length;

// Pre-allocated reusable buffers to eliminate GC overhead across requests
const N224 = 224 * 224;
const GRID56 = 56;
const N56 = GRID56 * GRID56;

const sharedBgMask = new Uint8Array(N224);
const sharedQueue = new Int32Array(N224);
const sharedLeafMask = new Uint8Array(N224);
const sharedGreenMask = new Uint8Array(N224);
const sharedLesion = new Float32Array(N224);

// 56x56 morphological foliage segmentation buffers
const sharedFoliage56 = new Uint8Array(N56);
const sharedClosed56 = new Uint8Array(N56);
const sharedComp56 = new Int32Array(N56);
const sharedCompArea = new Int32Array(N56);
const sharedQueue56 = new Int32Array(N56);
const sharedExt56 = new Uint8Array(N56);
const sharedKeep56 = new Uint8Array(N56);

const sharedDHeadStd = new Float32Array(256);
const sharedDHeadDiff = new Float32Array(256);
const sharedPooledStd = new Float32Array(2048);
const sharedPooledDiff = new Float32Array(2048);
const sharedCam7 = new Float32Array(49);
const sharedCam7Norm = new Float32Array(49);
const sharedConv4Energy = new Float32Array(196);
const sharedLayerCam14 = new Float32Array(196);

export interface GradCamResult {
  gradCamGrid: number[];
  gradCamGridSize: number;
  leafCoverageEstimate: number;
  gradCamMs: number;
  gradCamMethod: string;
}

/**
 * Dual-mode foreground leaf segmentation on 224x224 RGB:
 *   1. Exterior border BFS flood-fill removes studio white/gray/blue and smooth bokeh backdrops.
 *   2. 56x56 morphological foliage-component + hole-fill segmentation isolates the coherent
 *      plant leaf silhouette (including interior white powdery mildew, yellow halos, and dark
 *      necrotic lesions) while excluding outdoor brown soil, mulch, dry twigs, and border weeds.
 *
 * Returns Uint8Array where 1 = exterior background, 0 = leaf foreground.
 */
export function detectExteriorBackgroundMask(
  rgb224: Uint8Array | Buffer
): Uint8Array {
  const bgMask = sharedBgMask;
  bgMask.fill(0);

  const isGreenFoliage = (idx: number): boolean => {
    const p = idx * 3;
    const r = rgb224[p];
    const g = rgb224[p + 1];
    const b = rgb224[p + 2];
    const exG = (2 * g - r - b) / 255;
    return exG > 0.042 && g > b + 4 && g > r - 6;
  };

  const isNonFoliagePixel = (idx: number): boolean => {
    if (isGreenFoliage(idx)) return false;
    const p = idx * 3;
    const r = rgb224[p];
    const g = rgb224[p + 1];
    const b = rgb224[p + 2];
    const exG = (2 * g - r - b) / 255;
    const maxC = r > g ? (r > b ? r : b) : g > b ? g : b;
    const minC = r < g ? (r < b ? r : b) : g < b ? g : b;
    const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
    const luma = (r + g + b) / 3;

    if (b >= g - 3 && r <= g + 4 && luma > 120 && sat < 0.32) return true;
    if (luma > 168 && sat < 0.25 && exG < 0.045 && g - b < 15 && r - b < 16)
      return true;
    if (luma > 115 && exG < 0.025 && r - g < 46 && sat < 0.48) return true;
    if (exG < 0.042 && g - b < 15 && r - b < 18 && sat < 0.24) return true;
    return false;
  };

  // Pass 1: Border-connected studio/bokeh flood fill
  const swatches: Array<[number, number, number]> = [];
  let head = 0;
  let tail = 0;

  const trySeed = (x: number, y: number) => {
    const idx = y * 224 + x;
    if (bgMask[idx] || !isNonFoliagePixel(idx)) return;
    bgMask[idx] = 1;
    sharedQueue[tail++] = idx;
    if (swatches.length < 24 && (x + y) % 14 === 0) {
      const p = idx * 3;
      swatches.push([rgb224[p], rgb224[p + 1], rgb224[p + 2]]);
    }
  };

  for (let x = 0; x < 224; x++) {
    trySeed(x, 0);
    trySeed(x, 223);
  }
  for (let y = 1; y < 223; y++) {
    trySeed(0, y);
    trySeed(223, y);
  }

  const dx4 = [1, -1, 0, 0];
  const dy4 = [0, 0, 1, -1];

  while (head < tail) {
    const cur = sharedQueue[head++];
    const cx = cur % 224;
    const cy = (cur - cx) / 224;
    const cp = cur * 3;
    const cr = rgb224[cp];
    const cg = rgb224[cp + 1];
    const cb = rgb224[cp + 2];

    for (let dir = 0; dir < 4; dir++) {
      const nx = cx + dx4[dir];
      const ny = cy + dy4[dir];
      if (nx < 0 || nx >= 224 || ny < 0 || ny >= 224) continue;
      const nIdx = ny * 224 + nx;
      if (bgMask[nIdx] || !isNonFoliagePixel(nIdx)) continue;

      const np = nIdx * 3;
      const nr = rgb224[np];
      const ng = rgb224[np + 1];
      const nb = rgb224[np + 2];

      const dr = nr - cr;
      const dg = ng - cg;
      const db = nb - cb;
      const stepDistSq = dr * dr + dg * dg + db * db;

      let minSwatchDistSq = 999999;
      for (let s = 0; s < swatches.length; s++) {
        const sw = swatches[s];
        const sr = nr - sw[0];
        const sg = ng - sw[1];
        const sb = nb - sw[2];
        const dSq = sr * sr + sg * sg + sb * sb;
        if (dSq < minSwatchDistSq) minSwatchDistSq = dSq;
      }

      const luma = (nr + ng + nb) / 3;
      const maxC = nr > ng ? (nr > nb ? nr : nb) : ng > nb ? ng : nb;
      const minC = nr < ng ? (nr < nb ? nr : nb) : ng < nb ? ng : nb;
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
      const exG = (2 * ng - nr - nb) / 255;

      const isBrightBackdrop = luma > 172 && sat < 0.24 && exG < 0.03;
      const isSmoothWarmBokeh =
        luma > 115 && exG < 0.025 && stepDistSq < 576 && minSwatchDistSq < 2500;

      if (
        stepDistSq < 625 ||
        minSwatchDistSq < 2116 ||
        isBrightBackdrop ||
        isSmoothWarmBokeh
      ) {
        bgMask[nIdx] = 1;
        sharedQueue[tail++] = nIdx;
      }
    }
  }

  // Pass 2: 56x56 Morphological Green-Foliage Silhouette + Interior Hole-Fill
  // Isolates the leaf (even against textured outdoor brown soil, mulch & stems)
  // while preserving interior white powdery mildew and dark necrotic lesions.
  sharedFoliage56.fill(0);
  let totalFoliageCells = 0;
  for (let gy = 0; gy < GRID56; gy++) {
    for (let gx = 0; gx < GRID56; gx++) {
      let greenHits = 0;
      for (let py = gy * 4; py < (gy + 1) * 4; py++) {
        const rowOff = py * 224;
        for (let px = gx * 4; px < (gx + 1) * 4; px++) {
          const idx = rowOff + px;
          if (bgMask[idx] === 0 && isGreenFoliage(idx)) {
            greenHits++;
          }
        }
      }
      if (greenHits >= 4) {
        sharedFoliage56[gy * GRID56 + gx] = 1;
        totalFoliageCells++;
      }
    }
  }

  // Apply morphological silhouette pruning when leaf has meaningful green area (8%..92%)
  if (totalFoliageCells >= Math.round(N56 * 0.07)) {
    // 2-step dilation (radius ~2 cells = 8px) to bridge veins & interior mildew/spots
    sharedClosed56.fill(0);
    for (let y = 0; y < GRID56; y++) {
      for (let x = 0; x < GRID56; x++) {
        let found = 0;
        for (let dy = -2; dy <= 2 && !found; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= GRID56) continue;
          for (let dx = -2; dx <= 2; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= GRID56) continue;
            if (dx * dx + dy * dy <= 5 && sharedFoliage56[ny * GRID56 + nx]) {
              found = 1;
              break;
            }
          }
        }
        sharedClosed56[y * GRID56 + x] = found;
      }
    }

    // Connected components on dilated 56x56 mask
    sharedComp56.fill(0);
    sharedCompArea.fill(0);
    let numComps = 0;
    let maxCompArea = 0;
    let maxCompId = 0;

    for (let i = 0; i < N56; i++) {
      if (sharedClosed56[i] === 0 || sharedComp56[i] !== 0) continue;
      numComps++;
      const cid = numComps;
      let qh = 0;
      let qt = 0;
      sharedComp56[i] = cid;
      sharedQueue56[qt++] = i;
      let area = 0;
      let touchesCenter = 0;

      while (qh < qt) {
        const cur = sharedQueue56[qh++];
        area++;
        const cx = cur % GRID56;
        const cy = (cur - cx) / GRID56;
        if (cx >= 14 && cx <= 42 && cy >= 14 && cy <= 42) {
          touchesCenter++;
        }
        for (let dir = 0; dir < 4; dir++) {
          const nx = cx + dx4[dir];
          const ny = cy + dy4[dir];
          if (nx < 0 || nx >= GRID56 || ny < 0 || ny >= GRID56) continue;
          const nIdx = ny * GRID56 + nx;
          if (sharedClosed56[nIdx] && sharedComp56[nIdx] === 0) {
            sharedComp56[nIdx] = cid;
            sharedQueue56[qt++] = nIdx;
          }
        }
      }

      // Weight central foliage higher than tiny disconnected edge leaves/weeds
      const score = area + touchesCenter * 2;
      sharedCompArea[cid] = area;
      if (score > maxCompArea) {
        maxCompArea = score;
        maxCompId = cid;
      }
    }

    const dominantArea = sharedCompArea[maxCompId] || 1;
    sharedKeep56.fill(0);
    for (let i = 0; i < N56; i++) {
      const cid = sharedComp56[i];
      if (cid > 0 && (cid === maxCompId || sharedCompArea[cid] >= dominantArea * 0.25)) {
        sharedKeep56[i] = 1;
      }
    }

    // Hole-fill: flood-fill exterior zeros from the 56x56 border; any enclosed zero is interior lesion!
    sharedExt56.fill(0);
    let eh = 0;
    let et = 0;
    const seedExt56 = (x: number, y: number) => {
      const idx = y * GRID56 + x;
      if (sharedKeep56[idx] === 0 && sharedExt56[idx] === 0) {
        sharedExt56[idx] = 1;
        sharedQueue56[et++] = idx;
      }
    };
    for (let x = 0; x < GRID56; x++) {
      seedExt56(x, 0);
      seedExt56(x, GRID56 - 1);
    }
    for (let y = 1; y < GRID56 - 1; y++) {
      seedExt56(0, y);
      seedExt56(GRID56 - 1, y);
    }
    while (eh < et) {
      const cur = sharedQueue56[eh++];
      const cx = cur % GRID56;
      const cy = (cur - cx) / GRID56;
      for (let dir = 0; dir < 4; dir++) {
        const nx = cx + dx4[dir];
        const ny = cy + dy4[dir];
        if (nx < 0 || nx >= GRID56 || ny < 0 || ny >= GRID56) continue;
        const nIdx = ny * GRID56 + nx;
        if (sharedKeep56[nIdx] === 0 && sharedExt56[nIdx] === 0) {
          sharedExt56[nIdx] = 1;
          sharedQueue56[et++] = nIdx;
        }
      }
    }

    // Mark exterior 56x56 cells as background, keeping hole-filled leaf silhouette intact
    // (Also keep a tiny 1-cell border margin eroded off non-green soil pixels)
    for (let gy = 0; gy < GRID56; gy++) {
      for (let gx = 0; gx < GRID56; gx++) {
        const isExt = sharedExt56[gy * GRID56 + gx] === 1;
        if (!isExt) continue;
        for (let py = gy * 4; py < (gy + 1) * 4; py++) {
          const rowOff = py * 224;
          for (let px = gx * 4; px < (gx + 1) * 4; px++) {
            bgMask[rowOff + px] = 1;
          }
        }
      }
    }

    // Trim non-green fringe pixels right on the dilated 8px halo around the leaf
    for (let gy = 0; gy < GRID56; gy++) {
      for (let gx = 0; gx < GRID56; gx++) {
        if (sharedExt56[gy * GRID56 + gx] === 1) continue;
        if (sharedFoliage56[gy * GRID56 + gx] === 1) continue;
        // Check if this cell is on the outer silhouette boundary (adjacent to exterior)
        let adjExt = false;
        for (let dir = 0; dir < 4; dir++) {
          const nx = gx + dx4[dir];
          const ny = gy + dy4[dir];
          if (
            nx < 0 ||
            nx >= GRID56 ||
            ny < 0 ||
            ny >= GRID56 ||
            sharedExt56[ny * GRID56 + nx] === 1
          ) {
            adjExt = true;
            break;
          }
        }
        if (adjExt) {
          for (let py = gy * 4; py < (gy + 1) * 4; py++) {
            const rowOff = py * 224;
            for (let px = gx * 4; px < (gx + 1) * 4; px++) {
              const p = (rowOff + px) * 3;
              const r = rgb224[p];
              const g = rgb224[p + 1];
              const b = rgb224[p + 2];
              const exG = (2 * g - r - b) / 255;
              // Exclude warm brown soil/twigs on the outer 4px fringe
              if (exG < 0.02 && r > g + 4) {
                bgMask[rowOff + px] = 1;
              }
            }
          }
        }
      }
    }
  }

  // Sanity guard: if background consumed >92% of frame, fall back safely
  let bgCount = 0;
  for (let i = 0; i < N224; i++) bgCount += bgMask[i];
  if (bgCount > N224 * 0.92) {
    bgMask.fill(0);
    for (let i = 0; i < N224; i++) {
      const p = i * 3;
      const r = rgb224[p];
      const g = rgb224[p + 1];
      const b = rgb224[p + 2];
      const maxC = r > g ? (r > b ? r : b) : g > b ? g : b;
      const minC = r < g ? (r < b ? r : b) : g < b ? g : b;
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
      const luma = (r + g + b) / 3;
      const exG = (2 * g - r - b) / 255;
      if (luma > 178 && sat < 0.22 && exG < 0.03) {
        bgMask[i] = 1;
      }
    }
  }

  return new Uint8Array(bgMask);
}

/**
 * High-Efficiency Dual-Layer Contrastive Grad-CAM++ & LayerCAM Fusion:
 *   1. Backpropagates pre-softmax contrastive target-vs-healthy gradients to conv5_block3_out (7x7x2048)
 *   2. Applies Grad-CAM++ multi-lesion spatial salience weighting
 *   3. Fuses with conv4_block6_out (14x14x1024) LayerCAM spatial energy
 *   4. Computes leaf-relative pathological deviation (mildew, necrosis, chlorosis, dark spots)
 *      calibrated against that specific leaf's median healthy green lamina
 *   5. Strictly masks to the hole-filled foreground leaf silhouette on a 28x28 grid
 */
export function computeEfficientGradCamPlusPlus(params: {
  conv4Data: Float32Array; // [14, 14, 1024]
  conv5Data: Float32Array; // [7, 7, 2048]
  headPreRelu: Float32Array; // [256]
  predictedIdx: number;
  headDenseKernelArr: Float32Array; // [2048, 256]
  predKernelArr: Float32Array; // [256, NUM_CLASSES]
  rgb224: Buffer;
  isHealthy: boolean;
  cropName: string;
}): GradCamResult {
  const t0 = performance.now();
  const {
    conv4Data,
    conv5Data,
    headPreRelu,
    predictedIdx,
    headDenseKernelArr,
    predKernelArr,
    rgb224,
    isHealthy,
    cropName,
  } = params;

  let healthyContrastIdx = -1;
  if (!isHealthy) {
    healthyContrastIdx = PLANT_VILLAGE_CLASSES.findIndex(
      (c) => c.crop === cropName && c.isHealthy
    );
  }

  // 1. Pre-softmax logit gradient + contrastive healthy-tissue suppression
  for (let i = 0; i < 256; i++) {
    if (headPreRelu[i] > 0) {
      const targetGrad = predKernelArr[i * NUM_CLASSES + predictedIdx];
      sharedDHeadStd[i] = targetGrad;
      if (healthyContrastIdx >= 0 && healthyContrastIdx !== predictedIdx) {
        const healthyGrad = predKernelArr[i * NUM_CLASSES + healthyContrastIdx];
        sharedDHeadDiff[i] = targetGrad - 0.62 * healthyGrad;
      } else {
        sharedDHeadDiff[i] = targetGrad;
      }
    } else {
      sharedDHeadStd[i] = 0;
      sharedDHeadDiff[i] = 0;
    }
  }

  // 2. Backprop through head_dense (2048 -> 256)
  for (let k = 0; k < 2048; k++) {
    let sumStd = 0;
    let sumDiff = 0;
    const rowOff = k * 256;
    for (let i = 0; i < 256; i++) {
      const w = headDenseKernelArr[rowOff + i];
      sumStd += sharedDHeadStd[i] * w;
      sumDiff += sharedDHeadDiff[i] * w;
    }
    sharedPooledStd[k] = sumStd / 49;
    sharedPooledDiff[k] = sumDiff / 49;
  }

  // 3. Grad-CAM++ multi-lesion spatial attention weighting across conv5_block3_out (7x7x2048)
  sharedCam7.fill(0);
  for (let p = 0; p < 49; p++) {
    const featOff = p * 2048;
    let accStd = 0;
    let accDiff = 0;
    let posEnergy = 0;
    for (let k = 0; k < 2048; k++) {
      const f = conv5Data[featOff + k];
      if (f <= 0) continue;
      const gStd = sharedPooledStd[k];
      const gDiff = sharedPooledDiff[k];
      accStd += gStd * f;
      if (gDiff > 0) {
        accDiff += gDiff * f;
        posEnergy += gDiff * gDiff * f;
      }
    }
    const stdPos = accStd > 0 ? accStd : 0;
    const diffPos = accDiff > 0 ? accDiff + 0.18 * Math.sqrt(posEnergy) : 0;
    sharedCam7[p] =
      !isHealthy && healthyContrastIdx >= 0
        ? 0.70 * diffPos + 0.30 * stdPos
        : stdPos;
  }

  // 4. conv4_block6_out (14x14x1024) LayerCAM spatial energy map
  let maxConv4 = 1e-6;
  for (let p4 = 0; p4 < 196; p4++) {
    const off4 = p4 * 1024;
    let e = 0;
    for (let k = 0; k < 1024; k += 4) {
      const v0 = conv4Data[off4 + k];
      const v1 = conv4Data[off4 + k + 1];
      const v2 = conv4Data[off4 + k + 2];
      const v3 = conv4Data[off4 + k + 3];
      if (v0 > 0) e += v0;
      if (v1 > 0) e += v1;
      if (v2 > 0) e += v2;
      if (v3 > 0) e += v3;
    }
    sharedConv4Energy[p4] = e;
    if (e > maxConv4) maxConv4 = e;
  }
  for (let p4 = 0; p4 < 196; p4++) {
    sharedConv4Energy[p4] /= maxConv4;
  }

  // 5. Foreground leaf silhouette + adaptive leaf-baseline green statistics
  const bgMask224 = detectExteriorBackgroundMask(rgb224);
  sharedLeafMask.fill(0);
  sharedGreenMask.fill(0);
  sharedLesion.fill(0);

  let greenCountTotal = 0;
  let greenLumaSum = 0;
  let greenExGSum = 0;
  let greenRSum = 0;
  let greenBSum = 0;

  for (let i = 0; i < N224; i++) {
    if (bgMask224[i] === 0) {
      sharedLeafMask[i] = 1;
      const p = i * 3;
      const r = rgb224[p];
      const g = rgb224[p + 1];
      const b = rgb224[p + 2];
      const exG = (2 * g - r - b) / 255;
      const luma = (r + g + b) / 3;
      if (exG > 0.05 && g > b + 4 && g > r - 5) {
        sharedGreenMask[i] = 1;
        greenCountTotal++;
        greenLumaSum += luma;
        greenExGSum += exG;
        greenRSum += r;
        greenBSum += b;
      }
    }
  }

  const baseLuma = greenCountTotal > 0 ? greenLumaSum / greenCountTotal : 95;
  const baseExG = greenCountTotal > 0 ? greenExGSum / greenCountTotal : 0.14;
  const baseR = greenCountTotal > 0 ? greenRSum / greenCountTotal : 75;
  const baseB = greenCountTotal > 0 ? greenBSum / greenCountTotal : 55;

  if (!isHealthy) {
    for (let i = 0; i < N224; i++) {
      if (sharedLeafMask[i] === 0) continue;
      const p = i * 3;
      const r = rgb224[p];
      const g = rgb224[p + 1];
      const b = rgb224[p + 2];
      const exG = (2 * g - r - b) / 255;
      const luma = (r + g + b) / 3;
      const maxC = r > g ? (r > b ? r : b) : g > b ? g : b;
      const minC = r < g ? (r < b ? r : b) : g < b ? g : b;
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;

      // 1. Necrotic brown/reddish lesions
      const necrosis = r > g + 6 ? Math.max(0, (r - g * 0.88) / 62) : 0;

      // 2. Chlorotic yellowing / halos relative to leaf baseline
      const chlorosis =
        r > baseR + 10 && g > 85 && b < baseB + 25 && exG < baseExG - 0.02
          ? Math.max(0, (r - b) / 130) * 0.90
          : 0;

      // 3. Dark water-soaked / bacterial / scab spots
      const darkSpot =
        exG < Math.max(0.08, baseExG - 0.05) &&
        luma < Math.min(125, baseLuma + 5) &&
        maxC < 145
          ? Math.min(
              1,
              Math.max(0, (baseLuma + 10 - luma) / 55) +
                Math.max(0, baseExG - 0.03 - exG) * 3.0
            )
          : 0;

      // 4. Adaptive powdery mildew / pale gray-white fungal patches (works in shade & sun!)
      const exGDrop = Math.max(0, baseExG - exG);
      const lumaLift = Math.max(0, luma - baseLuma);
      const mildew =
        exGDrop > 0.035 && lumaLift > 14 && sat < 0.28
          ? Math.min(
              1,
              (lumaLift / 58) * 0.72 + (exGDrop / 0.14) * 0.45
            )
          : 0;

      sharedLesion[i] = Math.min(
        1,
        Math.max(necrosis + chlorosis, darkSpot, mildew)
      );
    }

    // Suppress 2px cast-shadow fringe along outer leaf perimeter
    for (let y = 2; y < 222; y++) {
      for (let x = 2; x < 222; x++) {
        const idx = y * 224 + x;
        if (sharedLesion[idx] > 0) {
          const borderCheck =
            sharedLeafMask[(y - 2) * 224 + x] +
            sharedLeafMask[(y + 2) * 224 + x] +
            sharedLeafMask[y * 224 + (x - 2)] +
            sharedLeafMask[y * 224 + (x + 2)];
          if (borderCheck < 4) {
            sharedLesion[idx] *= 0.15;
          }
        }
      }
    }
  }

  // 6. Normalize conv5 7x7 over leaf-covered cells
  let maxLeafCam7 = 0;
  let maxAnyCam7 = 0;
  for (let gy = 0; gy < 7; gy++) {
    for (let gx = 0; gx < 7; gx++) {
      const v = sharedCam7[gy * 7 + gx];
      if (v > maxAnyCam7) maxAnyCam7 = v;
      let leafPx = 0;
      for (let py = gy * 32; py < (gy + 1) * 32; py++) {
        const rowBase = py * 224;
        for (let px = gx * 32; px < (gx + 1) * 32; px++) {
          leafPx += sharedLeafMask[rowBase + px];
        }
      }
      if (leafPx >= 280 && v > maxLeafCam7) {
        maxLeafCam7 = v;
      }
    }
  }

  const denom7 = (maxLeafCam7 > 1e-6 ? maxLeafCam7 : maxAnyCam7) + 1e-8;
  for (let p = 0; p < 49; p++) {
    sharedCam7Norm[p] = Math.min(1, sharedCam7[p] / denom7);
  }

  // 7. Fuse conv5 (7x7 semantic) + conv4 (14x14 spatial LayerCAM) into 14x14 map
  for (let r14 = 0; r14 < 14; r14++) {
    const fy = Math.max(0, Math.min(6, ((r14 + 0.5) / 14) * 7 - 0.5));
    const y0 = Math.floor(fy);
    const y1 = Math.min(6, y0 + 1);
    const wy = fy - y0;
    for (let c14 = 0; c14 < 14; c14++) {
      const fx = Math.max(0, Math.min(6, ((c14 + 0.5) / 14) * 7 - 0.5));
      const x0 = Math.floor(fx);
      const x1 = Math.min(6, x0 + 1);
      const wx = fx - x0;

      const c7 =
        (sharedCam7Norm[y0 * 7 + x0] * (1 - wx) +
          sharedCam7Norm[y0 * 7 + x1] * wx) *
          (1 - wy) +
        (sharedCam7Norm[y1 * 7 + x0] * (1 - wx) +
          sharedCam7Norm[y1 * 7 + x1] * wx) *
          wy;

      const c4 = sharedConv4Energy[r14 * 14 + c14];
      sharedLayerCam14[r14 * 14 + c14] = c7 * (0.62 + 0.55 * c4);
    }
  }

  // 8. Upsample fused 14x14 LayerCAM onto 28x28 grid gated strictly inside leaf tissue
  const gridSize = 28;
  const cellPx = 8;
  const cellArea = 64;
  const rawGrid = new Float32Array(gridSize * gridSize);
  const cellLeafGate = new Float32Array(gridSize * gridSize);
  const cellLesionAvg = new Float32Array(gridSize * gridSize);
  const cellCam14Val = new Float32Array(gridSize * gridSize);

  for (let r = 0; r < gridSize; r++) {
    const fy = Math.max(0, Math.min(13, ((r + 0.5) / gridSize) * 14 - 0.5));
    const y0 = Math.floor(fy);
    const y1 = Math.min(13, y0 + 1);
    const wy = fy - y0;

    for (let c = 0; c < gridSize; c++) {
      const fx = Math.max(0, Math.min(13, ((c + 0.5) / gridSize) * 14 - 0.5));
      const x0 = Math.floor(fx);
      const x1 = Math.min(13, x0 + 1);
      const wx = fx - x0;

      const c14 =
        (sharedLayerCam14[y0 * 14 + x0] * (1 - wx) +
          sharedLayerCam14[y0 * 14 + x1] * wx) *
          (1 - wy) +
        (sharedLayerCam14[y1 * 14 + x0] * (1 - wx) +
          sharedLayerCam14[y1 * 14 + x1] * wx) *
          wy;

      let leafPxCell = 0;
      let lesionSum = 0;
      for (let py = r * cellPx; py < (r + 1) * cellPx; py++) {
        const rowBase = py * 224;
        for (let px = c * cellPx; px < (c + 1) * cellPx; px++) {
          const idx = rowBase + px;
          if (sharedLeafMask[idx]) {
            leafPxCell++;
            lesionSum += sharedLesion[idx];
          }
        }
      }

      const cellIdx = r * gridSize + c;
      const leafFrac = leafPxCell / cellArea;
      cellLesionAvg[cellIdx] = leafPxCell > 0 ? lesionSum / leafPxCell : 0;
      cellCam14Val[cellIdx] = c14;
      cellLeafGate[cellIdx] = leafFrac < 0.20 ? 0 : Math.min(1, leafFrac / 0.45);
    }
  }

  for (let i = 0; i < gridSize * gridSize; i++) {
    const gate = cellLeafGate[i];
    if (gate === 0) {
      rawGrid[i] = 0;
      continue;
    }
    const c14 = cellCam14Val[i];
    const avgLesion = cellLesionAvg[i];
    rawGrid[i] = isHealthy
      ? gate * c14 * 0.24
      : gate *
        (Math.pow(c14, 0.85) * 0.30 +
          avgLesion * 0.48 +
          c14 * avgLesion * 0.78);
  }

  // 9. Leaf-bounded 3x3 Gaussian smoothing
  const smoothed = new Float32Array(gridSize * gridSize);
  let maxSmoothed = 0;
  for (let r = 0; r < gridSize; r++) {
    for (let c = 0; c < gridSize; c++) {
      const centerIdx = r * gridSize + c;
      if (cellLeafGate[centerIdx] === 0) {
        smoothed[centerIdx] = 0;
        continue;
      }
      let acc = 0;
      let wSum = 0;
      for (let dr = -1; dr <= 1; dr++) {
        const nr = r + dr;
        if (nr < 0 || nr >= gridSize) continue;
        for (let dc = -1; dc <= 1; dc++) {
          const nc = c + dc;
          if (nc < 0 || nc >= gridSize) continue;
          const nIdx = nr * gridSize + nc;
          if (cellLeafGate[nIdx] === 0) continue;
          const wt = dr === 0 && dc === 0 ? 4 : dr === 0 || dc === 0 ? 2 : 1;
          acc += rawGrid[nIdx] * wt;
          wSum += wt;
        }
      }
      const v = (wSum > 0 ? acc / wSum : 0) * cellLeafGate[centerIdx];
      smoothed[centerIdx] = v;
      if (v > maxSmoothed) maxSmoothed = v;
    }
  }

  const gradCamGrid: number[] = new Array(gridSize * gridSize);
  const normDenom = isHealthy
    ? Math.max(0.28, maxSmoothed)
    : Math.max(0.18, maxSmoothed) + 1e-8;
  for (let i = 0; i < gradCamGrid.length; i++) {
    if (cellLeafGate[i] === 0) {
      gradCamGrid[i] = 0;
      continue;
    }
    const rawRatio = smoothed[i] / normDenom;
    const scaled = isHealthy
      ? Math.min(0.26, (smoothed[i] / (maxSmoothed + 1e-8)) * 0.25)
      : Math.pow(Math.max(0, Math.min(1, rawRatio)), 1.2);
    gradCamGrid[i] = Number(Math.max(0, Math.min(1, scaled)).toFixed(4));
  }

  // 10. Symptomatic leaf coverage calculation
  let totalLeafPixels = 0;
  let activeLesionPixels = 0;
  if (!isHealthy) {
    for (let y = 0; y < 224; y++) {
      const gy = Math.min(gridSize - 1, Math.floor((y / 224) * gridSize));
      const rowOff = y * 224;
      const gRowOff = gy * gridSize;
      for (let x = 0; x < 224; x++) {
        if (sharedLeafMask[rowOff + x]) {
          totalLeafPixels++;
          const gx = Math.min(gridSize - 1, Math.floor((x / 224) * gridSize));
          if (gradCamGrid[gRowOff + gx] >= 0.40) {
            activeLesionPixels++;
          }
        }
      }
    }
  }

  const leafCoverageEstimate =
    isHealthy || totalLeafPixels === 0
      ? 0
      : Math.max(
          1,
          Math.min(95, Math.round((activeLesionPixels / totalLeafPixels) * 100))
        );

  return {
    gradCamGrid,
    gradCamGridSize: gridSize,
    leafCoverageEstimate,
    gradCamMs: Number((performance.now() - t0).toFixed(2)),
    gradCamMethod: 'Contrastive Grad-CAM++ & LayerCAM (conv4+conv5)',
  };
}
