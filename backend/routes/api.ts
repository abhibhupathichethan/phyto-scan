import express, { type NextFunction, type Request, type Response } from 'express';
import fs from 'fs';
import path from 'path';
import JSZip from 'jszip';
import {
  analyzeLeafWithResNet50,
  loadResNet50Model,
} from '../ml/resnet50.ts';
import { trainMultiDatasetHead } from '../ml/trainer.ts';
import { DATASET_CORPUS_SUMMARY } from '../../database/datasets.ts';
import { MODEL_BENCHMARKS } from '../../database/plantVillage.ts';
import {
  authenticateUser,
  clearDiagnoses,
  createSession,
  createUser,
  deleteDiagnosisById,
  deleteSessionByToken,
  getDatabaseStats,
  getDiagnosisById,
  getUserBySessionToken,
  insertDiagnosis,
  listDatasetsFromDb,
  listPlantClassesFromDb,
  listTrainingRuns,
  queryDiagnoses,
  updateDiagnosisSnapshots,
} from '../../database/db.ts';
import type {
  LeafAnalysisResult,
  UserProfile,
} from '../../frontend/types/diagnostics.ts';

let trainingInProgress = false;
const SESSION_COOKIE_NAME = 'phytoscan_session';
const SESSION_MAX_AGE_SECONDS = 7 * 24 * 60 * 60;

export interface ModelStatusState {
  weightsLoaded: boolean;
  weightsError: string | null;
}

interface AuthenticatedRequest extends Request {
  authUser?: UserProfile;
  authToken?: string;
}

function parseCookies(headerValue: string | undefined): Record<string, string> {
  const cookies: Record<string, string> = {};
  if (!headerValue) return cookies;
  for (const part of headerValue.split(';')) {
    const idx = part.indexOf('=');
    if (idx <= 0) continue;
    const key = part.slice(0, idx).trim();
    const val = part.slice(idx + 1).trim();
    if (key) {
      try {
        cookies[key] = decodeURIComponent(val);
      } catch {
        cookies[key] = val;
      }
    }
  }
  return cookies;
}

function extractAuthCredentials(req: Request): {
  token: string | null;
  source: 'bearer' | 'cookie' | null;
} {
  const authHeader = req.headers.authorization;
  if (typeof authHeader === 'string' && authHeader.startsWith('Bearer ')) {
    const bearer = authHeader.slice(7).trim();
    if (bearer) {
      return { token: bearer, source: 'bearer' };
    }
  }
  const cookies = parseCookies(req.headers.cookie);
  const cookieToken = cookies[SESSION_COOKIE_NAME];
  if (cookieToken) {
    return { token: cookieToken, source: 'cookie' };
  }
  return { token: null, source: null };
}

function isCookieCsrfSafe(req: Request): boolean {
  const method = req.method.toUpperCase();
  if (method === 'GET' || method === 'HEAD' || method === 'OPTIONS') {
    return true;
  }
  if (req.headers['x-requested-with'] === 'PhytoScan') {
    return true;
  }
  const origin = req.headers.origin;
  const host =
    (typeof req.headers['x-forwarded-host'] === 'string'
      ? req.headers['x-forwarded-host'].split(',')[0].trim()
      : undefined) || req.headers.host;

  if (origin && host) {
    try {
      const originHost = new URL(origin).host;
      return originHost === host;
    } catch {
      return false;
    }
  }
  return false;
}

function isHttpsRequest(req: Request): boolean {
  const proto = req.headers['x-forwarded-proto'];
  if (typeof proto === 'string' && proto.split(',')[0].trim() === 'https') {
    return true;
  }
  return Boolean(req.secure);
}

function setSessionCookie(req: Request, res: Response, token: string): void {
  const attrs = [
    `${SESSION_COOKIE_NAME}=${encodeURIComponent(token)}`,
    'Path=/',
    `Max-Age=${SESSION_MAX_AGE_SECONDS}`,
    'HttpOnly',
  ];
  if (isHttpsRequest(req)) {
    attrs.push('Secure', 'SameSite=None', 'Partitioned');
  } else {
    attrs.push('SameSite=Lax');
  }
  res.setHeader('Set-Cookie', attrs.join('; '));
}

function clearSessionCookie(req: Request, res: Response): void {
  const attrs = [
    `${SESSION_COOKIE_NAME}=`,
    'Path=/',
    'Max-Age=0',
    'HttpOnly',
  ];
  if (isHttpsRequest(req)) {
    attrs.push('Secure', 'SameSite=None', 'Partitioned');
  } else {
    attrs.push('SameSite=Lax');
  }
  res.setHeader('Set-Cookie', attrs.join('; '));
}

function requireAuth(
  req: AuthenticatedRequest,
  res: Response,
  next: NextFunction
): void {
  const { token, source } = extractAuthCredentials(req);
  if (!token) {
    res.status(401).json({ error: 'Authentication required. Please sign in.' });
    return;
  }
  if (source === 'cookie' && !isCookieCsrfSafe(req)) {
    res.status(403).json({ error: 'Cross-site mutation blocked.' });
    return;
  }
  const user = getUserBySessionToken(token);
  if (!user) {
    res
      .status(401)
      .json({ error: 'Session expired or invalid. Please sign in again.' });
    return;
  }
  req.authUser = user;
  req.authToken = token;
  next();
}

function addDirectoryToZip(zip: JSZip, dirPath: string, zipPrefix: string): void {
  if (!fs.existsSync(dirPath)) return;
  for (const entry of fs.readdirSync(dirPath, { withFileTypes: true })) {
    if (
      entry.name === 'node_modules' ||
      entry.name === 'dist' ||
      entry.name === '.git' ||
      entry.name === '.DS_Store' ||
      entry.name === 'phytoscan.db' ||
      entry.name === 'phytoscan.db-wal' ||
      entry.name === 'phytoscan.db-shm'
    ) {
      continue;
    }
    const fullPath = path.join(dirPath, entry.name);
    const relZipPath = zipPrefix ? `${zipPrefix}/${entry.name}` : entry.name;
    if (entry.isDirectory()) {
      addDirectoryToZip(zip, fullPath, relZipPath);
    } else if (entry.isFile()) {
      zip.file(relZipPath, fs.readFileSync(fullPath));
    }
  }
}

export function createApiRouter(modelStatus: ModelStatusState) {
  const router = express.Router();

  router.get('/health', async (_req, res) => {
    let usingFineTunedHead = false;
    if (modelStatus.weightsLoaded) {
      try {
        const w = await loadResNet50Model();
        usingFineTunedHead = w.usingFineTunedHead;
      } catch {
        usingFineTunedHead = false;
      }
    }
    res.json({
      status: 'ok',
      service: 'PhytoScan Plant Pathology Diagnostics',
      usingFineTunedHead,
      weightsLoaded: modelStatus.weightsLoaded,
      database: getDatabaseStats(),
      ...(modelStatus.weightsError ? { weightsError: modelStatus.weightsError } : {}),
    });
  });

  router.post('/auth/register', (req, res) => {
    try {
      const { name, email, password } = req.body ?? {};
      if (
        typeof name !== 'string' ||
        typeof email !== 'string' ||
        typeof password !== 'string'
      ) {
        return res
          .status(400)
          .json({ error: 'Name, email, and password are required.' });
      }
      const user = createUser({ name, email, password });
      const session = createSession(user.id);
      setSessionCookie(req, res, session.token);
      return res.status(201).json({ user, token: session.token });
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : 'Unable to register account.';
      const status = /already exists/i.test(msg) ? 409 : 400;
      return res.status(status).json({ error: msg });
    }
  });

  router.post('/auth/login', (req, res) => {
    try {
      const { email, password } = req.body ?? {};
      if (typeof email !== 'string' || typeof password !== 'string') {
        return res
          .status(400)
          .json({ error: 'Email and password are required.' });
      }
      const user = authenticateUser({ email, password });
      if (!user) {
        return res
          .status(401)
          .json({ error: 'Invalid email or password.' });
      }
      const session = createSession(user.id);
      setSessionCookie(req, res, session.token);
      return res.json({ user, token: session.token });
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : 'Unable to sign in.';
      return res.status(500).json({ error: msg });
    }
  });

  router.post('/auth/logout', (req, res) => {
    const { token } = extractAuthCredentials(req);
    if (token) {
      deleteSessionByToken(token);
    }
    clearSessionCookie(req, res);
    return res.json({ ok: true });
  });

  router.get('/auth/me', (req, res) => {
    const { token } = extractAuthCredentials(req);
    if (!token) {
      return res.status(401).json({ error: 'Not signed in.' });
    }
    const user = getUserBySessionToken(token);
    if (!user) {
      clearSessionCookie(req, res);
      return res.status(401).json({ error: 'Session expired.' });
    }
    return res.json({ user, token });
  });

  router.get('/classes', (_req, res) => {
    try {
      return res.json({ classes: listPlantClassesFromDb() });
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : 'Failed to load plant classes.';
      return res.status(500).json({ error: msg });
    }
  });

  router.get('/datasets', requireAuth, (_req, res) => {
    try {
      const datasets = listDatasetsFromDb();
      const trainingRuns = listTrainingRuns();
      const metricsPath = path.resolve(
        process.cwd(),
        'models/training_metrics.json'
      );
      const trainingMetrics = fs.existsSync(metricsPath)
        ? JSON.parse(fs.readFileSync(metricsPath, 'utf8'))
        : null;

      return res.json({
        datasets,
        summary: DATASET_CORPUS_SUMMARY,
        benchmarks: MODEL_BENCHMARKS,
        trainingRuns,
        trainingMetrics,
      });
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : 'Failed to load dataset catalog.';
      return res.status(500).json({ error: msg });
    }
  });

  router.post('/train-head', requireAuth, async (req, res) => {
    if (trainingInProgress) {
      return res.status(409).json({
        error: 'Multi-dataset head fine-tuning is already running.',
      });
    }

    trainingInProgress = true;
    try {
      const requestedEpochs = Number(req.body?.epochs);
      const epochs =
        Number.isFinite(requestedEpochs) &&
        requestedEpochs >= 5 &&
        requestedEpochs <= 40
          ? Math.round(requestedEpochs)
          : 18;

      const report = await trainMultiDatasetHead(epochs);
      modelStatus.weightsLoaded = true;
      modelStatus.weightsError = null;
      const trainingRuns = listTrainingRuns();

      return res.json({ report, trainingRuns });
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : 'Multi-dataset fine-tuning failed.';
      console.error('[train-head] error:', msg);
      return res.status(500).json({ error: msg });
    } finally {
      trainingInProgress = false;
    }
  });

  router.get('/diagnoses', requireAuth, (req: AuthenticatedRequest, res) => {
    try {
      const userId = req.authUser!.id;
      const q = typeof req.query.q === 'string' ? req.query.q : '';
      const rawStatus =
        typeof req.query.status === 'string' ? req.query.status : 'all';
      const status =
        rawStatus === 'diseased' || rawStatus === 'healthy' ? rawStatus : 'all';
      const limit = Number(req.query.limit) || 50;

      const records = queryDiagnoses({ userId, search: q, status, limit });
      const stats = getDatabaseStats(userId);
      return res.json({ records, stats });
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : 'Failed to read diagnoses.';
      return res.status(500).json({ error: msg });
    }
  });

  router.get('/diagnoses/:id', requireAuth, (req: AuthenticatedRequest, res) => {
    try {
      const userId = req.authUser!.id;
      const record = getDiagnosisById(userId, req.params.id);
      if (!record) {
        return res.status(404).json({ error: 'Diagnosis record not found.' });
      }
      return res.json({ record });
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : 'Failed to read diagnosis.';
      return res.status(500).json({ error: msg });
    }
  });

  router.patch(
    '/diagnoses/:id/snapshots',
    requireAuth,
    (req: AuthenticatedRequest, res) => {
      try {
        const userId = req.authUser!.id;
        const { id } = req.params;
        const { thumbnailDataUrl, gradCamDataUrl } = req.body ?? {};
        const updated = updateDiagnosisSnapshots(
          userId,
          id,
          typeof thumbnailDataUrl === 'string' ? thumbnailDataUrl : null,
          typeof gradCamDataUrl === 'string' ? gradCamDataUrl : null
        );
        if (!updated) {
          return res.status(404).json({ error: 'Diagnosis record not found.' });
        }
        return res.json({ ok: true });
      } catch (err: unknown) {
        const msg =
          err instanceof Error ? err.message : 'Failed to update snapshots.';
        return res.status(500).json({ error: msg });
      }
    }
  );

  router.delete(
    '/diagnoses/:id',
    requireAuth,
    (req: AuthenticatedRequest, res) => {
      try {
        const userId = req.authUser!.id;
        const deleted = deleteDiagnosisById(userId, req.params.id);
        if (!deleted) {
          return res.status(404).json({ error: 'Diagnosis record not found.' });
        }
        return res.json({ ok: true });
      } catch (err: unknown) {
        const msg =
          err instanceof Error ? err.message : 'Failed to delete diagnosis.';
        return res.status(500).json({ error: msg });
      }
    }
  );

  router.delete('/diagnoses', requireAuth, (req: AuthenticatedRequest, res) => {
    try {
      clearDiagnoses(req.authUser!.id);
      return res.json({ ok: true });
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : 'Failed to clear diagnoses.';
      return res.status(500).json({ error: msg });
    }
  });

  router.post(
    '/analyze-leaf',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const userId = req.authUser!.id;
        const {
          imageBase64,
          imageWidth,
          imageHeight,
          specimenLabel,
          thumbnailDataUrl,
        } = req.body ?? {};

        if (!imageBase64 || typeof imageBase64 !== 'string') {
          return res
            .status(400)
            .json({ error: 'Missing base64-encoded leaf image.' });
        }

        const cleanBase64 = imageBase64.replace(
          /^data:image\/[a-z0-9.+-]+;base64,/i,
          ''
        );
        const imageBuffer = Buffer.from(cleanBase64, 'base64');

        if (imageBuffer.length === 0) {
          return res
            .status(400)
            .json({ error: 'Uploaded leaf image payload is empty or invalid.' });
        }

        const result = await analyzeLeafWithResNet50(imageBuffer);
        modelStatus.weightsLoaded = true;

        const recordId = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
        const analyzedAt = new Date().toISOString();

        const fullResult: LeafAnalysisResult = {
          recordId,
          predictedClass: result.predictedClass,
          readablePrediction: result.readablePrediction,
          crop: result.crop,
          conditionName: result.conditionName,
          pathogen: result.pathogen,
          isHealthy: result.isHealthy,
          confidence: result.confidence,
          topPredictions: result.topPredictions,
          gradCamGrid: result.gradCamGrid,
          gradCamGridSize: result.gradCamGridSize,
          gradCamMethod: result.gradCamMethod,
          gradCamMs: result.gradCamMs,
          leafCoverageEstimate: result.leafCoverageEstimate,
          visualObservations: result.visualObservations,
          agronomicGuidance: result.agronomicGuidance,
          inferenceMs: result.inferenceMs,
          ttaViews: result.ttaViews,
          analyzedAt,
          imageWidth: Number(imageWidth) || result.imageWidth,
          imageHeight: Number(imageHeight) || result.imageHeight,
        };

        insertDiagnosis(userId, {
          id: recordId,
          specimenLabel:
            typeof specimenLabel === 'string' && specimenLabel.trim()
              ? specimenLabel.trim()
              : 'Uploaded leaf image',
          thumbnailDataUrl:
            typeof thumbnailDataUrl === 'string' ? thumbnailDataUrl : '',
          gradCamDataUrl: null,
          analysis: fullResult,
        });

        return res.json(fullResult);
      } catch (err: unknown) {
        const message =
          err instanceof Error
            ? err.message
            : 'Unexpected server error during ResNet50 leaf analysis.';
        console.error('[analyze-leaf] error:', message);
        return res.status(500).json({ error: message });
      }
    }
  );

  router.get('/download-source', requireAuth, async (_req, res) => {
    try {
      const rootDir = process.cwd();
      const zip = new JSZip();

      const rootFiles = [
        'package.json',
        'tsconfig.json',
        'vite.config.ts',
        'index.html',
        'metadata.json',
        '.env.example',
        '.gitignore',
        'server.ts',
      ];

      for (const fileName of rootFiles) {
        const fullPath = path.join(rootDir, fileName);
        if (fs.existsSync(fullPath) && fs.statSync(fullPath).isFile()) {
          zip.file(fileName, fs.readFileSync(fullPath));
        }
      }

      addDirectoryToZip(zip, path.join(rootDir, 'backend'), 'backend');
      addDirectoryToZip(zip, path.join(rootDir, 'frontend'), 'frontend');
      addDirectoryToZip(zip, path.join(rootDir, 'database'), 'database');

      for (const modelAsset of [
        'resnet_head_finetuned.bin',
        'training_metrics.json',
      ]) {
        const p = path.join(rootDir, 'models', modelAsset);
        if (fs.existsSync(p)) {
          zip.file(`models/${modelAsset}`, fs.readFileSync(p));
        }
      }

      const zipBuffer = await zip.generateAsync({
        type: 'nodebuffer',
        compression: 'DEFLATE',
        compressionOptions: { level: 6 },
      });

      res.setHeader('Content-Type', 'application/zip');
      res.setHeader(
        'Content-Disposition',
        'attachment; filename="phytoscan-organized.zip"'
      );
      res.setHeader('Content-Length', String(zipBuffer.length));
      return res.send(zipBuffer);
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'Failed to build source archive.';
      console.error('[download-source] error:', message);
      return res.status(500).json({ error: message });
    }
  });

  return router;
}
