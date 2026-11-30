import fs from 'fs';
import path from 'path';
import JSZip from 'jszip';
import sharp from 'sharp';
import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-wasm';
import { setWasmPaths } from '@tensorflow/tfjs-backend-wasm';
import {
  PLANT_VILLAGE_CLASSES,
  PLANT_VILLAGE_CLASS_MAP,
} from '../../database/plantVillage.ts';
import {
  computeEfficientGradCamPlusPlus,
  detectExteriorBackgroundMask,
} from './gradcam.ts';

interface NpyMeta {
  shape: number[];
  data: Float32Array;
}

interface ConvWeights {
  kernel: tf.Tensor4D;
  bias: tf.Tensor1D;
}

interface BnWeights {
  scale: tf.Tensor1D;
  offset: tf.Tensor1D;
}

interface BottleneckBlockWeights {
  conv1: ConvWeights;
  bn1: BnWeights;
  conv2: ConvWeights;
  bn2: BnWeights;
  conv3: ConvWeights;
  bn3: BnWeights;
  conv0?: ConvWeights;
  bn0?: BnWeights;
}

export interface ResNet50ModelWeights {
  stemConv: ConvWeights;
  stemBn: BnWeights;
  stages: BottleneckBlockWeights[][];
  headDenseKernel: tf.Tensor2D;
  headDenseBias: tf.Tensor1D;
  predKernel: tf.Tensor2D;
  predBias: tf.Tensor1D;
  headDenseKernelArr: Float32Array;
  headDenseBiasArr: Float32Array;
  predKernelArr: Float32Array;
  predBiasArr: Float32Array;
  baseHeadDenseKernelArr: Float32Array;
  baseHeadDenseBiasArr: Float32Array;
  basePredKernelArr: Float32Array;
  basePredBiasArr: Float32Array;
  basePredKernel38Arr: Float32Array;
  basePredBias38Arr: Float32Array;
  usingFineTunedHead: boolean;
}

export interface ResNetPredictionOutput {
  predictedClass: string;
  readablePrediction: string;
  crop: string;
  conditionName: string;
  pathogen: string;
  isHealthy: boolean;
  confidence: number;
  topPredictions: Array<{ classId: string; probability: number }>;
  gradCamGrid: number[];
  gradCamGridSize: number;
  gradCamMethod: string;
  gradCamMs: number;
  leafCoverageEstimate: number;
  visualObservations: string[];
  agronomicGuidance: string;
  inferenceMs: number;
  ttaViews: number;
  imageWidth: number;
  imageHeight: number;
}

const BN_EPSILON = 1.001e-5;
const BASE_NUM_CLASSES = 38;
const NUM_CLASSES = PLANT_VILLAGE_CLASSES.length;
const WEIGHTS_URL =
  'https://raw.githubusercontent.com/Ishaaq09/Automated_plant_disease_detection_using_Deep_Learning_and_Transfer_Learning/main/resnet_weights.npz';

let cachedWeightsPromise: Promise<ResNet50ModelWeights> | null = null;

function parseNpyFloat32(buffer: Buffer): NpyMeta {
  const major = buffer[6];
  let headerLen: number;
  let dataStart: number;
  if (major === 1) {
    headerLen = buffer.readUInt16LE(8);
    dataStart = 10 + headerLen;
  } else {
    headerLen = buffer.readUInt32LE(8);
    dataStart = 12 + headerLen;
  }

  const headerStr = buffer
    .subarray(major === 1 ? 10 : 12, dataStart)
    .toString('latin1');
  const shapeMatch = headerStr.match(/'shape':\s*\(([^)]*)\)/);
  const shape = shapeMatch
    ? shapeMatch[1]
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
        .map((n) => Number(n))
    : [];

  const rawSlice = buffer.subarray(dataStart);
  const alignedCopy = new Uint8Array(rawSlice.length);
  alignedCopy.set(rawSlice);
  const data = new Float32Array(alignedCopy.buffer);

  return { shape, data };
}

function makeConv(
  arrays: NpyMeta[],
  idx: number
): { conv: ConvWeights; next: number } {
  const k = arrays[idx];
  const b = arrays[idx + 1];
  const kernel = tf.tensor4d(
    k.data,
    k.shape as [number, number, number, number]
  );
  const bias = tf.tensor1d(b.data);
  return { conv: { kernel, bias }, next: idx + 2 };
}

function makeBn(arrays: NpyMeta[], idx: number): { bn: BnWeights; next: number } {
  const gamma = arrays[idx].data;
  const beta = arrays[idx + 1].data;
  const mean = arrays[idx + 2].data;
  const variance = arrays[idx + 3].data;

  const len = gamma.length;
  const scaleArr = new Float32Array(len);
  const offsetArr = new Float32Array(len);

  for (let i = 0; i < len; i++) {
    const s = gamma[i] / Math.sqrt(variance[i] + BN_EPSILON);
    scaleArr[i] = s;
    offsetArr[i] = beta[i] - mean[i] * s;
  }

  return {
    bn: {
      scale: tf.tensor1d(scaleArr),
      offset: tf.tensor1d(offsetArr),
    },
    next: idx + 4,
  };
}

function parseBlock(
  arrays: NpyMeta[],
  startIdx: number,
  hasShortcut: boolean
): { block: BottleneckBlockWeights; next: number } {
  let idx = startIdx;
  const c1 = makeConv(arrays, idx);
  idx = c1.next;
  const b1 = makeBn(arrays, idx);
  idx = b1.next;

  const c2 = makeConv(arrays, idx);
  idx = c2.next;
  const b2 = makeBn(arrays, idx);
  idx = b2.next;

  let conv0: ConvWeights | undefined;
  let bn0: BnWeights | undefined;
  if (hasShortcut) {
    const c0 = makeConv(arrays, idx);
    conv0 = c0.conv;
    idx = c0.next;
  }

  const c3 = makeConv(arrays, idx);
  idx = c3.next;

  if (hasShortcut) {
    const b0 = makeBn(arrays, idx);
    bn0 = b0.bn;
    idx = b0.next;
  }

  const b3 = makeBn(arrays, idx);
  idx = b3.next;

  return {
    block: {
      conv1: c1.conv,
      bn1: b1.bn,
      conv2: c2.conv,
      bn2: b2.bn,
      conv3: c3.conv,
      bn3: b3.bn,
      conv0,
      bn0,
    },
    next: idx,
  };
}

async function initBackend(): Promise<void> {
  try {
    const wasmDir = path.resolve(
      process.cwd(),
      'node_modules/@tensorflow/tfjs-backend-wasm/dist/'
    );
    if (fs.existsSync(wasmDir)) {
      setWasmPaths(`file://${wasmDir}/`);
    }
    await tf.setBackend('wasm');
    await tf.ready();
  } catch {
    await tf.setBackend('cpu');
    await tf.ready();
  }
}

async function ensureWeightsFile(weightsPath: string): Promise<void> {
  if (fs.existsSync(weightsPath) && fs.statSync(weightsPath).size > 50_000_000) {
    return;
  }
  fs.mkdirSync(path.dirname(weightsPath), { recursive: true });
  console.log('[ResNet50] Downloading trained ResNet50 weights (~93 MB)...');
  const res = await fetch(WEIGHTS_URL);
  if (!res.ok) {
    throw new Error(
      `Failed to download ResNet50 weights (${res.status} ${res.statusText}).`
    );
  }
  const buf = Buffer.from(await res.arrayBuffer());
  const tmpPath = `${weightsPath}.tmp`;
  fs.writeFileSync(tmpPath, buf);
  fs.renameSync(tmpPath, weightsPath);
  console.log('[ResNet50] Weights downloaded to', weightsPath);
}

function expandBasePredHead(
  baseKernel38: Float32Array,
  baseBias38: Float32Array
): { kernel: Float32Array; bias: Float32Array } {
  const kernel = new Float32Array(256 * NUM_CLASSES);
  const bias = new Float32Array(NUM_CLASSES);
  for (let r = 0; r < 256; r++) {
    const srcOff = r * BASE_NUM_CLASSES;
    const dstOff = r * NUM_CLASSES;
    for (let c = 0; c < BASE_NUM_CLASSES; c++) {
      kernel[dstOff + c] = baseKernel38[srcOff + c];
    }
  }
  for (let c = 0; c < BASE_NUM_CLASSES; c++) {
    bias[c] = baseBias38[c];
  }
  return { kernel, bias };
}

function readFineTunedHeadFromDisk(): {
  hdKernel: Float32Array;
  hdBias: Float32Array;
  predKernel: Float32Array;
  predBias: Float32Array;
} | null {
  const ftPath = path.resolve(process.cwd(), 'models/resnet_head_finetuned.bin');
  if (!fs.existsSync(ftPath)) return null;
  const ftBuf = fs.readFileSync(ftPath);
  const expectedBytes =
    (2048 * 256 + 256 + 256 * NUM_CLASSES + NUM_CLASSES) * 4;
  if (ftBuf.byteLength !== expectedBytes) return null;

  const aligned = new Uint8Array(ftBuf.byteLength);
  aligned.set(ftBuf);
  const f32 = new Float32Array(aligned.buffer);
  let off = 0;
  const hdKernel = f32.slice(off, off + 2048 * 256);
  off += 2048 * 256;
  const hdBias = f32.slice(off, off + 256);
  off += 256;
  const predKernel = f32.slice(off, off + 256 * NUM_CLASSES);
  off += 256 * NUM_CLASSES;
  const predBias = f32.slice(off, off + NUM_CLASSES);
  return { hdKernel, hdBias, predKernel, predBias };
}

export async function loadResNet50Model(): Promise<ResNet50ModelWeights> {
  if (cachedWeightsPromise) {
    return cachedWeightsPromise;
  }

  cachedWeightsPromise = (async () => {
    try {
      await initBackend();

      const weightsPath = path.resolve(process.cwd(), 'models/resnet_weights.npz');
      await ensureWeightsFile(weightsPath);

      const zipBuffer = fs.readFileSync(weightsPath);
      const zip = await JSZip.loadAsync(zipBuffer);

      const arrays: NpyMeta[] = [];
      for (let i = 0; i < 322; i++) {
        const entry = zip.file(`arr_${i}.npy`);
        if (!entry) {
          throw new Error(`Missing arr_${i}.npy inside resnet_weights.npz`);
        }
        const buf = await entry.async('nodebuffer');
        arrays.push(parseNpyFloat32(buf));
      }

      let idx = 0;
      const stemC = makeConv(arrays, idx);
      idx = stemC.next;
      const stemB = makeBn(arrays, idx);
      idx = stemB.next;

      const stageBlockCounts = [3, 4, 6, 3];
      const stages: BottleneckBlockWeights[][] = [];

      for (const count of stageBlockCounts) {
        const stageBlocks: BottleneckBlockWeights[] = [];
        for (let b = 0; b < count; b++) {
          const parsed = parseBlock(arrays, idx, b === 0);
          stageBlocks.push(parsed.block);
          idx = parsed.next;
        }
        stages.push(stageBlocks);
      }

      const baseHdKernel = arrays[idx++].data;
      const baseHdBias = arrays[idx++].data;
      const basePredKernel38 = arrays[idx++].data;
      const basePredBias38 = arrays[idx++].data;
      const expandedBase = expandBasePredHead(basePredKernel38, basePredBias38);

      let hdKernelData = baseHdKernel;
      let hdBiasData = baseHdBias;
      let predKernelData = expandedBase.kernel;
      let predBiasData = expandedBase.bias;
      let usingFineTunedHead = false;

      const ft = readFineTunedHeadFromDisk();
      if (ft) {
        hdKernelData = ft.hdKernel;
        hdBiasData = ft.hdBias;
        predKernelData = ft.predKernel;
        predBiasData = ft.predBias;
        usingFineTunedHead = true;
        console.log(
          `[ResNet50] Loaded multi-dataset fine-tuned ${NUM_CLASSES}-class classifier head.`
        );
      }

      return {
        stemConv: stemC.conv,
        stemBn: stemB.bn,
        stages,
        headDenseKernel: tf.tensor2d(hdKernelData, [2048, 256]),
        headDenseBias: tf.tensor1d(hdBiasData),
        predKernel: tf.tensor2d(predKernelData, [256, NUM_CLASSES]),
        predBias: tf.tensor1d(predBiasData),
        headDenseKernelArr: hdKernelData,
        headDenseBiasArr: hdBiasData,
        predKernelArr: predKernelData,
        predBiasArr: predBiasData,
        baseHeadDenseKernelArr: baseHdKernel,
        baseHeadDenseBiasArr: baseHdBias,
        basePredKernelArr: expandedBase.kernel,
        basePredBiasArr: expandedBase.bias,
        basePredKernel38Arr: basePredKernel38,
        basePredBias38Arr: basePredBias38,
        usingFineTunedHead,
      };
    } catch (err) {
      cachedWeightsPromise = null;
      throw err;
    }
  })();

  return cachedWeightsPromise;
}

export async function reloadFineTunedHead(): Promise<boolean> {
  const weights = await loadResNet50Model();
  const ft = readFineTunedHeadFromDisk();
  if (!ft) return false;

  weights.headDenseKernel.dispose();
  weights.headDenseBias.dispose();
  weights.predKernel.dispose();
  weights.predBias.dispose();

  weights.headDenseKernel = tf.tensor2d(ft.hdKernel, [2048, 256]);
  weights.headDenseBias = tf.tensor1d(ft.hdBias);
  weights.predKernel = tf.tensor2d(ft.predKernel, [256, NUM_CLASSES]);
  weights.predBias = tf.tensor1d(ft.predBias);
  weights.headDenseKernelArr = ft.hdKernel;
  weights.headDenseBiasArr = ft.hdBias;
  weights.predKernelArr = ft.predKernel;
  weights.predBiasArr = ft.predBias;
  weights.usingFineTunedHead = true;
  return true;
}

function applyConvBn(
  x: tf.Tensor4D,
  conv: ConvWeights,
  bn: BnWeights,
  strides: [number, number] = [1, 1],
  padding: 'valid' | 'same' = 'valid',
  withRelu = true
): tf.Tensor4D {
  return tf.tidy(() => {
    let out = tf.conv2d(x, conv.kernel, strides, padding);
    out = tf.add(out, conv.bias) as tf.Tensor4D;
    out = tf.add(tf.mul(out, bn.scale), bn.offset) as tf.Tensor4D;
    if (withRelu) {
      out = tf.relu(out) as tf.Tensor4D;
    }
    return out;
  });
}

function runBottleneckBlock(
  input: tf.Tensor4D,
  block: BottleneckBlockWeights,
  stride1: number
): tf.Tensor4D {
  return tf.tidy(() => {
    let x = applyConvBn(
      input,
      block.conv1,
      block.bn1,
      [stride1, stride1],
      'valid',
      true
    );
    x = applyConvBn(x, block.conv2, block.bn2, [1, 1], 'same', true);
    x = applyConvBn(x, block.conv3, block.bn3, [1, 1], 'valid', false);

    let shortcut = input;
    if (block.conv0 && block.bn0) {
      shortcut = applyConvBn(
        input,
        block.conv0,
        block.bn0,
        [stride1, stride1],
        'valid',
        false
      );
    }

    return tf.relu(tf.add(shortcut, x)) as tf.Tensor4D;
  });
}

function writeRgbToBgrFloat32(
  rgb224: Uint8Array | Buffer,
  out: Float32Array,
  offset: number
): void {
  const N = 224 * 224;
  for (let i = 0; i < N; i++) {
    const r = rgb224[i * 3];
    const g = rgb224[i * 3 + 1];
    const b = rgb224[i * 3 + 2];
    const o = offset + i * 3;
    out[o] = b - 103.939;
    out[o + 1] = g - 116.779;
    out[o + 2] = r - 123.68;
  }
}

/**
 * Extract 2048-dim GlobalAveragePooled ResNet50 trunk feature vector for a single 224x224 image
 * (used by the multi-dataset fine-tuning trainer).
 */
export async function extractResNet50TrunkEmbedding(
  imageBuffer: Buffer
): Promise<Float32Array> {
  const weights = await loadResNet50Model();
  const rgb224 = await sharp(imageBuffer)
    .rotate()
    .removeAlpha()
    .resize(224, 224, { fit: 'cover', position: 'centre' })
    .raw()
    .toBuffer();

  const bgr = new Float32Array(224 * 224 * 3);
  writeRgbToBgrFloat32(rgb224, bgr, 0);
  const inputTensor = tf.tensor4d(bgr, [1, 224, 224, 3]);

  try {
    const gap = tf.tidy(() => {
      let x = tf.pad(inputTensor, [
        [0, 0],
        [3, 3],
        [3, 3],
        [0, 0],
      ]) as tf.Tensor4D;
      x = applyConvBn(x, weights.stemConv, weights.stemBn, [2, 2], 'valid', true);
      x = tf.pad(x, [
        [0, 0],
        [1, 1],
        [1, 1],
        [0, 0],
      ]) as tf.Tensor4D;
      x = tf.maxPool(x, [3, 3], [2, 2], 'valid') as tf.Tensor4D;

      const stageStrides = [1, 2, 2, 2];
      for (let s = 0; s < weights.stages.length; s++) {
        const blocks = weights.stages[s];
        for (let b = 0; b < blocks.length; b++) {
          x = runBottleneckBlock(x, blocks[b], b === 0 ? stageStrides[s] : 1);
        }
      }

      return tf.mean(x, [1, 2]) as tf.Tensor2D; // [1, 2048]
    });

    const data = gap.dataSync() as Float32Array;
    const out = new Float32Array(data.length);
    out.set(data);
    gap.dispose();
    return out;
  } finally {
    inputTensor.dispose();
  }
}

/**
 * 5-View Multi-Scale Domain-Normalized Test-Time Augmentation (TTA) preprocessing:
 *   View 0: fit='fill' (1:1 aligned with frontend Grad-CAM canvas)
 *   View 1: fit='cover' (aspect-ratio-preserving center crop)
 *   View 2: horizontal flip of View 1 (orientation/mirror invariance)
 *   View 3: foreground leaf bounding-box crop -> fit='contain' + studio-gray (128,128,128) normalization
 *   View 4: photometrically contrast-balanced leaf crop for outdoor field smartphone lighting
 */
async function preprocessFiveViewsToTensor(imageBuffer: Buffer): Promise<{
  tensorBatch: tf.Tensor4D;
  width: number;
  height: number;
  rgb224: Buffer;
  hasHeavyBackground: boolean;
}> {
  const rawMeta = await sharp(imageBuffer).metadata();
  const oriented = await sharp(imageBuffer)
    .rotate()
    .removeAlpha()
    .resize(640, 640, { fit: 'inside', withoutEnlargement: true })
    .png()
    .toBuffer({ resolveWithObject: true });

  const orientedW = oriented.info.width;
  const orientedH = oriented.info.height;
  const base = sharp(oriented.data);

  const [rgbFill, rgbCover, rgbCoverFlip] = await Promise.all([
    base.clone().resize(224, 224, { fit: 'fill' }).raw().toBuffer(),
    base
      .clone()
      .resize(224, 224, { fit: 'cover', position: 'centre' })
      .raw()
      .toBuffer(),
    base
      .clone()
      .resize(224, 224, { fit: 'cover', position: 'centre' })
      .flop()
      .raw()
      .toBuffer(),
  ]);

  const bgMaskFill = detectExteriorBackgroundMask(rgbFill);
  let minX = 224;
  let maxX = -1;
  let minY = 224;
  let maxY = -1;
  let leafPx = 0;
  let bgSumLuma = 0;
  let bgSqLuma = 0;
  let bgTotal = 0;

  for (let y = 0; y < 224; y++) {
    for (let x = 0; x < 224; x++) {
      const idx = y * 224 + x;
      if (bgMaskFill[idx] === 0) {
        leafPx++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      } else {
        const p = idx * 3;
        const l = (rgbFill[p] + rgbFill[p + 1] + rgbFill[p + 2]) / 3;
        bgSumLuma += l;
        bgSqLuma += l * l;
        bgTotal++;
      }
    }
  }

  const bgFracFill = bgTotal / (224 * 224);
  const bgMeanLuma = bgTotal > 0 ? bgSumLuma / bgTotal : 0;
  const bgStdLuma =
    bgTotal > 0
      ? Math.sqrt(Math.max(0, bgSqLuma / bgTotal - bgMeanLuma * bgMeanLuma))
      : 99;
  const isFlatWhiteCutout =
    bgFracFill >= 0.18 && bgMeanLuma > 226 && bgStdLuma < 20;

  const normalizeWhiteCutout = (buf: Buffer): Buffer => {
    const out = Buffer.from(buf);
    if (!isFlatWhiteCutout) return out;
    const mask = detectExteriorBackgroundMask(out);
    for (let i = 0; i < 224 * 224; i++) {
      if (mask[i]) {
        const p = i * 3;
        const luma = (out[p] + out[p + 1] + out[p + 2]) / 3;
        if (luma > 210) {
          out[p] = 182;
          out[p + 1] = 186;
          out[p + 2] = 190;
        }
      }
    }
    return out;
  };

  const rgbCoverNorm = normalizeWhiteCutout(rgbCover);
  const rgbCoverFlipNorm = normalizeWhiteCutout(rgbCoverFlip);

  let viewCropPipe = base.clone();
  const leafAreaFrac = leafPx / (224 * 224);
  if (
    maxX > minX + 16 &&
    maxY > minY + 16 &&
    leafAreaFrac > 0.08 &&
    leafAreaFrac < 0.86
  ) {
    const padX = Math.round(((maxX - minX) / 224) * orientedW * 0.06);
    const padY = Math.round(((maxY - minY) / 224) * orientedH * 0.06);
    const left = Math.max(0, Math.floor((minX / 224) * orientedW) - padX);
    const top = Math.max(0, Math.floor((minY / 224) * orientedH) - padY);
    const right = Math.min(
      orientedW,
      Math.ceil(((maxX + 1) / 224) * orientedW) + padX
    );
    const bottom = Math.min(
      orientedH,
      Math.ceil(((maxY + 1) / 224) * orientedH) + padY
    );
    if (right - left >= 32 && bottom - top >= 32) {
      viewCropPipe = viewCropPipe.extract({
        left,
        top,
        width: right - left,
        height: bottom - top,
      });
    }
  }

  const [rgbContain, rgbBalanced] = await Promise.all([
    viewCropPipe
      .clone()
      .resize(224, 224, {
        fit: 'contain',
        background: { r: 128, g: 128, b: 128 },
      })
      .raw()
      .toBuffer(),
    viewCropPipe
      .clone()
      .normalize()
      .resize(224, 224, {
        fit: 'contain',
        background: { r: 128, g: 128, b: 128 },
      })
      .raw()
      .toBuffer(),
  ]);

  const normalizeStudioGray = (buf: Buffer): Buffer => {
    const mask = detectExteriorBackgroundMask(buf);
    const out = Buffer.from(buf);
    for (let i = 0; i < 224 * 224; i++) {
      if (mask[i]) {
        const p = i * 3;
        out[p] = 128;
        out[p + 1] = 128;
        out[p + 2] = 128;
      }
    }
    return out;
  };

  const rgbContainNorm = normalizeStudioGray(rgbContain);
  const rgbBalancedNorm = normalizeStudioGray(rgbBalanced);

  const stride = 224 * 224 * 3;
  const batchBgr = new Float32Array(5 * stride);
  writeRgbToBgrFloat32(rgbFill, batchBgr, 0);
  writeRgbToBgrFloat32(rgbCoverNorm, batchBgr, stride);
  writeRgbToBgrFloat32(rgbCoverFlipNorm, batchBgr, 2 * stride);
  writeRgbToBgrFloat32(rgbContainNorm, batchBgr, 3 * stride);
  writeRgbToBgrFloat32(rgbBalancedNorm, batchBgr, 4 * stride);

  return {
    tensorBatch: tf.tensor4d(batchBgr, [5, 224, 224, 3]),
    width: rawMeta.width || orientedW,
    height: rawMeta.height || orientedH,
    rgb224: rgbFill,
    hasHeavyBackground: bgFracFill > 0.25,
  };
}

export async function analyzeLeafWithResNet50(
  imageBuffer: Buffer
): Promise<ResNetPredictionOutput> {
  const t0 = Date.now();
  const weights = await loadResNet50Model();
  const { tensorBatch, width, height, rgb224, hasHeavyBackground } =
    await preprocessFiveViewsToTensor(imageBuffer);

  try {
    const { conv4Data, conv5Data, headPreRelu, probsData, logitsData } =
      tf.tidy(() => {
        let x = tf.pad(tensorBatch, [
          [0, 0],
          [3, 3],
          [3, 3],
          [0, 0],
        ]) as tf.Tensor4D;
        x = applyConvBn(x, weights.stemConv, weights.stemBn, [2, 2], 'valid', true);
        x = tf.pad(x, [
          [0, 0],
          [1, 1],
          [1, 1],
          [0, 0],
        ]) as tf.Tensor4D;
        x = tf.maxPool(x, [3, 3], [2, 2], 'valid') as tf.Tensor4D;

        const stageStrides = [1, 2, 2, 2];
        let conv4Out: tf.Tensor4D | null = null;
        for (let s = 0; s < weights.stages.length; s++) {
          const blocks = weights.stages[s];
          for (let b = 0; b < blocks.length; b++) {
            x = runBottleneckBlock(x, blocks[b], b === 0 ? stageStrides[s] : 1);
          }
          if (s === 2) {
            conv4Out = x; // conv4_block6_out: [5, 14, 14, 1024]
          }
        }

        const conv5Out = x; // conv5_block3_out: [5, 7, 7, 2048]
        const gap = tf.mean(conv5Out, [1, 2]) as tf.Tensor2D; // [5, 2048]
        const hdPre = tf.add(
          tf.matMul(gap, weights.headDenseKernel),
          weights.headDenseBias
        ) as tf.Tensor2D; // [5, 256]
        const hdRelu = tf.relu(hdPre) as tf.Tensor2D;
        const logits = tf.add(
          tf.matMul(hdRelu, weights.predKernel),
          weights.predBias
        ) as tf.Tensor2D; // [5, NUM_CLASSES]

        // 5-view weighted TTA ensemble with calibrated temperature scaling (T = 1.05)
        const viewWeights = tf.tensor2d([
          hasHeavyBackground
            ? [0.14, 0.20, 0.14, 0.32, 0.20]
            : [0.20, 0.25, 0.15, 0.25, 0.15],
        ]); // [1, 5]
        const ensembleLogits = tf.div(
          tf.matMul(viewWeights, logits),
          tf.scalar(1.05)
        ) as tf.Tensor2D;
        const probs = tf.softmax(ensembleLogits) as tf.Tensor2D;

        // View 0 conv4 & conv5 preserve 1:1 spatial alignment with the original canvas
        const conv4View0 = tf.slice(conv4Out!, [0, 0, 0, 0], [1, 14, 14, 1024]);
        const conv5View0 = tf.slice(conv5Out, [0, 0, 0, 0], [1, 7, 7, 2048]);
        const hdPreView0 = tf.slice(hdPre, [0, 0], [1, 256]);

        return {
          conv4Data: conv4View0.dataSync() as Float32Array,
          conv5Data: conv5View0.dataSync() as Float32Array,
          headPreRelu: hdPreView0.dataSync() as Float32Array,
          probsData: probs.dataSync() as Float32Array,
          logitsData: logits.dataSync() as Float32Array,
        };
      });

    const indexed = Array.from({ length: NUM_CLASSES }, (_, i) => ({
      index: i,
      classId: PLANT_VILLAGE_CLASSES[i].id,
      probability: Number(probsData[i].toFixed(6)),
    }));
    indexed.sort((a, b) => b.probability - a.probability);

    const best = indexed[0];
    const canonical =
      PLANT_VILLAGE_CLASS_MAP[best.classId] ?? PLANT_VILLAGE_CLASSES[0];

    // Check 5-view TTA consensus across crops + normalized Shannon entropy
    let viewCropMatches = 0;
    for (let v = 0; v < 5; v++) {
      let bestVIdx = 0;
      let bestVLogit = -Infinity;
      const off = v * NUM_CLASSES;
      for (let c = 0; c < NUM_CLASSES; c++) {
        if (logitsData[off + c] > bestVLogit) {
          bestVLogit = logitsData[off + c];
          bestVIdx = c;
        }
      }
      if (PLANT_VILLAGE_CLASSES[bestVIdx]?.crop === canonical.crop) {
        viewCropMatches++;
      }
    }
    let entropy = 0;
    for (let c = 0; c < NUM_CLASSES; c++) {
      const p = probsData[c];
      if (p > 1e-8) entropy -= p * Math.log(p);
    }
    const normEntropy = entropy / Math.log(NUM_CLASSES);
    const hasLowConsensus = viewCropMatches <= 2 || normEntropy > 0.55;

    const {
      gradCamGrid,
      gradCamGridSize,
      leafCoverageEstimate,
      gradCamMs,
      gradCamMethod,
    } = computeEfficientGradCamPlusPlus({
      conv4Data,
      conv5Data,
      headPreRelu,
      predictedIdx: best.index,
      headDenseKernelArr: weights.headDenseKernelArr,
      predKernelArr: weights.predKernelArr,
      rgb224,
      isHealthy: canonical.isHealthy,
      cropName: canonical.crop,
    });

    const second = indexed[1];
    const secondInfo = PLANT_VILLAGE_CLASS_MAP[second.classId];

    const visualObservations: string[] = canonical.isHealthy
      ? [
          canonical.visualSignature,
          `5-view ResNet50 TTA ensemble confirmed healthy lamina at ${(best.probability * 100).toFixed(2)}% confidence (${viewCropMatches}/5 views aligned) with diffuse conv4+conv5 activations.`,
          `Runner-up class (${secondInfo ? `${secondInfo.crop} — ${secondInfo.condition}` : second.classId}) scored ${(second.probability * 100).toFixed(3)}%.`,
        ]
      : [
          canonical.visualSignature,
          `${gradCamMethod} (${gradCamGridSize}×${gradCamGridSize} grid, ${gradCamMs} ms) localized symptomatic lesions across ~${leafCoverageEstimate}% of the leaf surface.`,
          hasLowConsensus
            ? `Moderate cross-species TTA disagreement (${viewCropMatches}/5 views agreed on ${canonical.crop}); runner-up ${secondInfo ? `${secondInfo.crop} — ${secondInfo.condition}` : second.classId} (${(second.probability * 100).toFixed(3)}%) should also be reviewed if this species is outside the 15 supported plants.`
            : `5-view ResNet50 TTA top-1 confidence ${(best.probability * 100).toFixed(2)}% (${viewCropMatches}/5 views aligned) vs runner-up ${secondInfo ? `${secondInfo.crop} — ${secondInfo.condition}` : second.classId} (${(second.probability * 100).toFixed(3)}%).`,
        ];

    return {
      predictedClass: canonical.id,
      readablePrediction: canonical.readableDescription,
      crop: canonical.crop,
      conditionName: canonical.condition,
      pathogen: canonical.pathogen,
      isHealthy: canonical.isHealthy,
      confidence: best.probability,
      topPredictions: indexed.map((item) => ({
        classId: item.classId,
        probability: item.probability,
      })),
      gradCamGrid,
      gradCamGridSize,
      gradCamMethod,
      gradCamMs,
      leafCoverageEstimate,
      visualObservations,
      agronomicGuidance: canonical.agronomicGuidance,
      inferenceMs: Date.now() - t0,
      ttaViews: 5,
      imageWidth: width,
      imageHeight: height,
    };
  } finally {
    tensorBatch.dispose();
  }
}
