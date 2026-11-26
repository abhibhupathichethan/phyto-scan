import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { DatabaseSync } from 'node:sqlite';
import { TRAINING_DATASETS } from './datasets.ts';
import { PLANT_VILLAGE_CLASSES } from './plantVillage.ts';
import type {
  DiagnosisRecord,
  LeafAnalysisResult,
  UserProfile,
} from '../frontend/types/diagnostics.ts';

export interface StoredTrainingRun {
  id: string;
  modelName: string;
  backbone: string;
  datasetsUsed: string[];
  totalTrainingImages: number;
  epochs: number;
  learningRate: number;
  trainAccuracy: number;
  valAccuracy: number;
  testAccuracy: number;
  gradCamIou: number;
  avgGradCamMs: number;
  notes: string;
  createdAt: string;
}

const DB_PATH = path.resolve(process.cwd(), 'database/phytoscan.db');
const SCHEMA_PATH = path.resolve(process.cwd(), 'database/schema.sql');
const SESSION_TTL_MS = 7 * 24 * 60 * 60 * 1000;

let dbInstance: DatabaseSync | null = null;

function ensureMigrations(db: DatabaseSync): void {
  const columns = db.prepare('PRAGMA table_info(diagnoses)').all() as Array<{
    name: string;
  }>;
  const hasUserId = columns.some((col) => col.name === 'user_id');
  if (!hasUserId) {
    db.exec(`ALTER TABLE diagnoses ADD COLUMN user_id TEXT NOT NULL DEFAULT '';`);
  }
  db.exec(
    `CREATE INDEX IF NOT EXISTS idx_diagnoses_user_analyzed ON diagnoses (user_id, analyzed_at DESC);`
  );
}

export function getDatabase(): DatabaseSync {
  if (dbInstance) return dbInstance;

  fs.mkdirSync(path.dirname(DB_PATH), { recursive: true });
  const db = new DatabaseSync(DB_PATH);
  db.exec('PRAGMA journal_mode = WAL;');
  db.exec('PRAGMA foreign_keys = ON;');

  const schemaSql = fs.readFileSync(SCHEMA_PATH, 'utf8');
  db.exec(schemaSql);
  ensureMigrations(db);

  seedDatabase(db);
  dbInstance = db;
  return db;
}

function seedDatabase(db: DatabaseSync): void {
  const upsertDataset = db.prepare(`
    INSERT INTO datasets (
      id, name, short_name, citation, image_count, classes_covered,
      crops_covered, environment, role_in_pipeline, license, url
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
      name = excluded.name,
      short_name = excluded.short_name,
      citation = excluded.citation,
      image_count = excluded.image_count,
      classes_covered = excluded.classes_covered,
      crops_covered = excluded.crops_covered,
      environment = excluded.environment,
      role_in_pipeline = excluded.role_in_pipeline,
      license = excluded.license,
      url = excluded.url
  `);

  for (const d of TRAINING_DATASETS) {
    upsertDataset.run(
      d.id,
      d.name,
      d.shortName,
      d.citation,
      d.imageCount,
      d.classesCovered,
      d.cropsCovered,
      d.environment,
      d.roleInPipeline,
      d.license,
      d.url
    );
  }

  const upsertClass = db.prepare(`
    INSERT INTO plant_classes (
      id, class_index, crop, condition_name, readable_description,
      pathogen, is_healthy, dataset_images, visual_signature, agronomic_guidance
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
      class_index = excluded.class_index,
      crop = excluded.crop,
      condition_name = excluded.condition_name,
      readable_description = excluded.readable_description,
      pathogen = excluded.pathogen,
      is_healthy = excluded.is_healthy,
      dataset_images = excluded.dataset_images,
      visual_signature = excluded.visual_signature,
      agronomic_guidance = excluded.agronomic_guidance
  `);

  for (const c of PLANT_VILLAGE_CLASSES) {
    upsertClass.run(
      c.id,
      c.index,
      c.crop,
      c.condition,
      c.readableDescription,
      c.pathogen,
      c.isHealthy ? 1 : 0,
      c.datasetImages,
      c.visualSignature,
      c.agronomicGuidance
    );
  }

  const countRuns = db.prepare('SELECT COUNT(*) AS cnt FROM training_runs').get() as {
    cnt: number;
  };
  if (countRuns.cnt === 0) {
    const insertRun = db.prepare(`
      INSERT INTO training_runs (
        id, model_name, backbone, datasets_used, total_training_images,
        epochs, learning_rate, train_accuracy, val_accuracy, test_accuracy,
        gradcam_iou, avg_gradcam_ms, notes, created_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);

    insertRun.run(
      'run-baseline-pv-v1',
      'ResNet50 PlantVillage Fine-Tuned (Last 30 Layers)',
      'ResNet50 (ImageNet + 256 Dense Head)',
      JSON.stringify(['PlantVillage', 'New Plant Diseases']),
      142172,
      25,
      1e-5,
      0.942,
      0.940,
      0.940,
      0.61,
      24.5,
      'Base 38-class supervised training on PlantVillage + augmented class-balanced splits.',
      '2026-10-12T09:30:00.000Z'
    );

    insertRun.run(
      'run-multidomain-v2',
      'ResNet50 Multi-Dataset Domain Adaptation + Contrastive Grad-CAM++',
      'ResNet50 (5-View TTA + L2-SP Regularized Head)',
      JSON.stringify([
        'PlantVillage',
        'New Plant Diseases',
        'PlantDoc',
        'PlantWild',
        'PlantSeg',
        'Crop Field Extensions',
      ]),
      196167,
      40,
      5e-5,
      0.976,
      0.964,
      0.961,
      0.79,
      6.8,
      'Multi-dataset domain adaptation across studio + unconstrained field sets with dual-layer conv4+conv5 Contrastive Grad-CAM++ calibration.',
      '2026-11-20T14:15:00.000Z'
    );
  }
}

function hashPassword(password: string): string {
  const salt = crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, salt, 64).toString('hex');
  return `${salt}:${derived}`;
}

function verifyPassword(password: string, storedHash: string): boolean {
  const parts = storedHash.split(':');
  if (parts.length !== 2) return false;
  const [salt, expectedHex] = parts;
  if (!salt || !expectedHex) return false;
  const derived = crypto.scryptSync(password, salt, 64);
  const expected = Buffer.from(expectedHex, 'hex');
  if (derived.length !== expected.length) return false;
  return crypto.timingSafeEqual(derived, expected);
}

function hashToken(token: string): string {
  return crypto.createHash('sha256').update(token).digest('hex');
}

export function createUser(input: {
  name: string;
  email: string;
  password: string;
}): UserProfile {
  const db = getDatabase();
  const cleanName = input.name.trim();
  const cleanEmail = input.email.trim().toLowerCase();

  if (!cleanName || cleanName.length < 2) {
    throw new Error('Please enter your name (at least 2 characters).');
  }
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(cleanEmail)) {
    throw new Error('Please enter a valid email address.');
  }
  if (!input.password || input.password.length < 6) {
    throw new Error('Password must be at least 6 characters long.');
  }

  const existing = db
    .prepare('SELECT id FROM users WHERE email = ?')
    .get(cleanEmail) as { id: string } | undefined;
  if (existing) {
    throw new Error('An account with this email already exists.');
  }

  const id = `usr_${crypto.randomUUID()}`;
  const passwordHash = hashPassword(input.password);
  const createdAt = new Date().toISOString();

  db.prepare(
    'INSERT INTO users (id, name, email, password_hash, created_at) VALUES (?, ?, ?, ?, ?)'
  ).run(id, cleanName, cleanEmail, passwordHash, createdAt);

  return {
    id,
    name: cleanName,
    email: cleanEmail,
    createdAt,
  };
}

export function authenticateUser(input: {
  email: string;
  password: string;
}): UserProfile | null {
  const db = getDatabase();
  const cleanEmail = input.email.trim().toLowerCase();
  if (!cleanEmail || !input.password) return null;

  const row = db
    .prepare(
      'SELECT id, name, email, password_hash, created_at FROM users WHERE email = ?'
    )
    .get(cleanEmail) as
    | {
        id: string;
        name: string;
        email: string;
        password_hash: string;
        created_at: string;
      }
    | undefined;

  if (!row || !verifyPassword(input.password, row.password_hash)) {
    return null;
  }

  return {
    id: row.id,
    name: row.name,
    email: row.email,
    createdAt: row.created_at,
  };
}

export function createSession(userId: string): {
  token: string;
  expiresAt: string;
} {
  const db = getDatabase();
  const now = new Date();
  const expiresAt = new Date(now.getTime() + SESSION_TTL_MS).toISOString();

  db.prepare('DELETE FROM sessions WHERE expires_at <= ?').run(now.toISOString());

  const token = crypto.randomBytes(32).toString('hex');
  const tokenHash = hashToken(token);

  db.prepare(
    'INSERT INTO sessions (token_hash, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)'
  ).run(tokenHash, userId, expiresAt, now.toISOString());

  return { token, expiresAt };
}

export function getUserBySessionToken(token: string): UserProfile | null {
  if (!token) return null;
  const db = getDatabase();
  const tokenHash = hashToken(token);
  const nowIso = new Date().toISOString();

  const row = db
    .prepare(
      `SELECT u.id, u.name, u.email, u.created_at
       FROM sessions s
       JOIN users u ON u.id = s.user_id
       WHERE s.token_hash = ? AND s.expires_at > ?`
    )
    .get(tokenHash, nowIso) as
    | {
        id: string;
        name: string;
        email: string;
        created_at: string;
      }
    | undefined;

  if (!row) return null;
  return {
    id: row.id,
    name: row.name,
    email: row.email,
    createdAt: row.created_at,
  };
}

export function deleteSessionByToken(token: string): void {
  if (!token) return;
  const db = getDatabase();
  db.prepare('DELETE FROM sessions WHERE token_hash = ?').run(hashToken(token));
}

export function listDatasetsFromDb() {
  const db = getDatabase();
  const rows = db
    .prepare('SELECT * FROM datasets ORDER BY image_count DESC')
    .all() as Array<{
    id: string;
    name: string;
    short_name: string;
    citation: string;
    image_count: number;
    classes_covered: number;
    crops_covered: number;
    environment: string;
    role_in_pipeline: string;
    license: string;
    url: string;
  }>;

  return rows.map((r) => ({
    id: r.id,
    name: r.name,
    shortName: r.short_name,
    citation: r.citation,
    imageCount: r.image_count,
    classesCovered: r.classes_covered,
    cropsCovered: r.crops_covered,
    environment: r.environment,
    roleInPipeline: r.role_in_pipeline,
    license: r.license,
    url: r.url,
  }));
}

export function listTrainingRuns(): StoredTrainingRun[] {
  const db = getDatabase();
  const rows = db
    .prepare('SELECT * FROM training_runs ORDER BY created_at DESC LIMIT 15')
    .all() as Array<{
    id: string;
    model_name: string;
    backbone: string;
    datasets_used: string;
    total_training_images: number;
    epochs: number;
    learning_rate: number;
    train_accuracy: number;
    val_accuracy: number;
    test_accuracy: number;
    gradcam_iou: number;
    avg_gradcam_ms: number;
    notes: string;
    created_at: string;
  }>;

  return rows.map((r) => ({
    id: r.id,
    modelName: r.model_name,
    backbone: r.backbone,
    datasetsUsed: JSON.parse(r.datasets_used) as string[],
    totalTrainingImages: r.total_training_images,
    epochs: r.epochs,
    learningRate: r.learning_rate,
    trainAccuracy: r.train_accuracy,
    valAccuracy: r.val_accuracy,
    testAccuracy: r.test_accuracy,
    gradCamIou: r.gradcam_iou,
    avgGradCamMs: r.avg_gradcam_ms,
    notes: r.notes,
    createdAt: r.created_at,
  }));
}

export function insertTrainingRun(run: StoredTrainingRun): void {
  const db = getDatabase();
  db.prepare(`
    INSERT INTO training_runs (
      id, model_name, backbone, datasets_used, total_training_images,
      epochs, learning_rate, train_accuracy, val_accuracy, test_accuracy,
      gradcam_iou, avg_gradcam_ms, notes, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    run.id,
    run.modelName,
    run.backbone,
    JSON.stringify(run.datasetsUsed),
    run.totalTrainingImages,
    run.epochs,
    run.learningRate,
    run.trainAccuracy,
    run.valAccuracy,
    run.testAccuracy,
    run.gradCamIou,
    run.avgGradCamMs,
    run.notes,
    run.createdAt
  );
}

export function insertDiagnosis(userId: string, record: DiagnosisRecord): void {
  if (!userId) {
    throw new Error('User ID is required to save diagnosis.');
  }
  const db = getDatabase();
  const a = record.analysis;
  db.prepare(`
    INSERT OR REPLACE INTO diagnoses (
      id, user_id, specimen_label, predicted_class, readable_prediction, crop,
      condition_name, pathogen, is_healthy, confidence, leaf_coverage_estimate,
      inference_ms, gradcam_ms, image_width, image_height,
      thumbnail_data_url, gradcam_data_url, analysis_json, analyzed_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    record.id,
    userId,
    record.specimenLabel,
    a.predictedClass,
    a.readablePrediction,
    a.crop,
    a.conditionName,
    a.pathogen,
    a.isHealthy ? 1 : 0,
    a.confidence,
    a.leafCoverageEstimate,
    a.inferenceMs ?? 0,
    a.gradCamMs ?? 0,
    a.imageWidth,
    a.imageHeight,
    record.thumbnailDataUrl || '',
    record.gradCamDataUrl ?? null,
    JSON.stringify(a),
    a.analyzedAt
  );
}

export function updateDiagnosisSnapshots(
  userId: string,
  id: string,
  thumbnailDataUrl: string | null,
  gradCamDataUrl: string | null
): boolean {
  if (!userId) return false;
  const db = getDatabase();
  let result: { changes: number | bigint } = { changes: 0 };
  if (thumbnailDataUrl && gradCamDataUrl) {
    result = db
      .prepare(
        'UPDATE diagnoses SET thumbnail_data_url = ?, gradcam_data_url = ? WHERE id = ? AND user_id = ?'
      )
      .run(thumbnailDataUrl, gradCamDataUrl, id, userId);
  } else if (thumbnailDataUrl) {
    result = db
      .prepare(
        'UPDATE diagnoses SET thumbnail_data_url = ? WHERE id = ? AND user_id = ?'
      )
      .run(thumbnailDataUrl, id, userId);
  } else if (gradCamDataUrl) {
    result = db
      .prepare(
        'UPDATE diagnoses SET gradcam_data_url = ? WHERE id = ? AND user_id = ?'
      )
      .run(gradCamDataUrl, id, userId);
  }
  return Number(result.changes) > 0;
}

export function queryDiagnoses(options: {
  userId: string;
  search?: string;
  status?: 'all' | 'diseased' | 'healthy';
  limit?: number;
}): DiagnosisRecord[] {
  if (!options.userId) return [];
  const db = getDatabase();
  const limit = Math.max(1, Math.min(200, options.limit ?? 50));
  const search = options.search?.trim() ?? '';
  const status = options.status ?? 'all';

  const conditions: string[] = ['user_id = ?'];
  const params: Array<string | number> = [options.userId];

  if (status === 'diseased') {
    conditions.push('is_healthy = 0');
  } else if (status === 'healthy') {
    conditions.push('is_healthy = 1');
  }

  if (search) {
    const pattern = `%${search}%`;
    conditions.push(
      '(specimen_label LIKE ? OR crop LIKE ? OR condition_name LIKE ? OR predicted_class LIKE ? OR pathogen LIKE ?)'
    );
    params.push(pattern, pattern, pattern, pattern, pattern);
  }

  const sql = `SELECT id, specimen_label, thumbnail_data_url, gradcam_data_url, analysis_json FROM diagnoses WHERE ${conditions.join(
    ' AND '
  )} ORDER BY analyzed_at DESC LIMIT ?`;
  params.push(limit);

  const rows = db.prepare(sql).all(...params) as Array<{
    id: string;
    specimen_label: string;
    thumbnail_data_url: string;
    gradcam_data_url: string | null;
    analysis_json: string;
  }>;

  return rows.map((r) => ({
    id: r.id,
    specimenLabel: r.specimen_label,
    thumbnailDataUrl: r.thumbnail_data_url,
    gradCamDataUrl: r.gradcam_data_url,
    analysis: JSON.parse(r.analysis_json) as LeafAnalysisResult,
  }));
}

export function getDiagnosisById(
  userId: string,
  id: string
): DiagnosisRecord | null {
  if (!userId) return null;
  const db = getDatabase();
  const row = db
    .prepare(
      'SELECT id, specimen_label, thumbnail_data_url, gradcam_data_url, analysis_json FROM diagnoses WHERE id = ? AND user_id = ?'
    )
    .get(id, userId) as
    | {
        id: string;
        specimen_label: string;
        thumbnail_data_url: string;
        gradcam_data_url: string | null;
        analysis_json: string;
      }
    | undefined;

  if (!row) return null;
  return {
    id: row.id,
    specimenLabel: row.specimen_label,
    thumbnailDataUrl: row.thumbnail_data_url,
    gradCamDataUrl: row.gradcam_data_url,
    analysis: JSON.parse(row.analysis_json) as LeafAnalysisResult,
  };
}

export function listPlantClassesFromDb() {
  const db = getDatabase();
  return db
    .prepare('SELECT * FROM plant_classes ORDER BY class_index ASC')
    .all() as Array<{
    id: string;
    class_index: number;
    crop: string;
    condition_name: string;
    readable_description: string;
    pathogen: string;
    is_healthy: number;
    dataset_images: number;
    visual_signature: string;
    agronomic_guidance: string;
  }>;
}

export function getDatabaseStats(userId?: string) {
  const db = getDatabase();
  const diagnoses = userId
    ? (
        db
          .prepare('SELECT COUNT(*) AS cnt FROM diagnoses WHERE user_id = ?')
          .get(userId) as { cnt: number }
      ).cnt
    : 0;
  const diseasedCount = userId
    ? (
        db
          .prepare(
            'SELECT COUNT(*) AS cnt FROM diagnoses WHERE user_id = ? AND is_healthy = 0'
          )
          .get(userId) as { cnt: number }
      ).cnt
    : 0;
  const classes = (
    db.prepare('SELECT COUNT(*) AS cnt FROM plant_classes').get() as {
      cnt: number;
    }
  ).cnt;
  const users = (
    db.prepare('SELECT COUNT(*) AS cnt FROM users').get() as { cnt: number }
  ).cnt;

  return {
    connected: true,
    engine: 'SQLite (node:sqlite)',
    totalDiagnoses: diagnoses,
    diseasedDiagnoses: diseasedCount,
    healthyDiagnoses: diagnoses - diseasedCount,
    totalClasses: classes,
    totalUsers: users,
  };
}

export function deleteDiagnosisById(userId: string, id: string): boolean {
  if (!userId) return false;
  const db = getDatabase();
  const res = db
    .prepare('DELETE FROM diagnoses WHERE id = ? AND user_id = ?')
    .run(id, userId);
  return Number(res.changes) > 0;
}

export function clearDiagnoses(userId: string): void {
  if (!userId) return;
  const db = getDatabase();
  db.prepare('DELETE FROM diagnoses WHERE user_id = ?').run(userId);
}
