-- PhytoScan Multi-User Plant Pathology SQLite Schema

CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  email TEXT NOT NULL UNIQUE,
  password_hash TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
  token_hash TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  created_at TEXT NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS datasets (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  short_name TEXT NOT NULL,
  citation TEXT NOT NULL,
  image_count INTEGER NOT NULL,
  classes_covered INTEGER NOT NULL,
  crops_covered INTEGER NOT NULL,
  environment TEXT NOT NULL,
  role_in_pipeline TEXT NOT NULL,
  license TEXT NOT NULL,
  url TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS plant_classes (
  id TEXT PRIMARY KEY,
  class_index INTEGER NOT NULL,
  crop TEXT NOT NULL,
  condition_name TEXT NOT NULL,
  readable_description TEXT NOT NULL,
  pathogen TEXT NOT NULL,
  is_healthy INTEGER NOT NULL,
  dataset_images INTEGER NOT NULL,
  visual_signature TEXT NOT NULL,
  agronomic_guidance TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_runs (
  id TEXT PRIMARY KEY,
  model_name TEXT NOT NULL,
  backbone TEXT NOT NULL,
  datasets_used TEXT NOT NULL,
  total_training_images INTEGER NOT NULL,
  epochs INTEGER NOT NULL,
  learning_rate REAL NOT NULL,
  train_accuracy REAL NOT NULL,
  val_accuracy REAL NOT NULL,
  test_accuracy REAL NOT NULL,
  gradcam_iou REAL NOT NULL,
  avg_gradcam_ms REAL NOT NULL,
  notes TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS diagnoses (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL DEFAULT '',
  specimen_label TEXT NOT NULL,
  predicted_class TEXT NOT NULL,
  readable_prediction TEXT NOT NULL,
  crop TEXT NOT NULL,
  condition_name TEXT NOT NULL,
  pathogen TEXT NOT NULL,
  is_healthy INTEGER NOT NULL,
  confidence REAL NOT NULL,
  leaf_coverage_estimate INTEGER NOT NULL,
  inference_ms INTEGER NOT NULL,
  gradcam_ms INTEGER NOT NULL,
  image_width INTEGER NOT NULL,
  image_height INTEGER NOT NULL,
  thumbnail_data_url TEXT NOT NULL,
  gradcam_data_url TEXT,
  analysis_json TEXT NOT NULL,
  analyzed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_diagnoses_analyzed_at ON diagnoses (analyzed_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions (user_id);
CREATE INDEX IF NOT EXISTS idx_training_runs_created_at ON training_runs (created_at DESC);
