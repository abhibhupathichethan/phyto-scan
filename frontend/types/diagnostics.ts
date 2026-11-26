export interface UserProfile {
  id: string;
  name: string;
  email: string;
  createdAt: string;
}

export interface TopPrediction {
  classId: string;
  probability: number;
}

export interface LeafAnalysisResult {
  recordId?: string;
  predictedClass: string;
  readablePrediction: string;
  crop: string;
  conditionName: string;
  pathogen: string;
  isHealthy: boolean;
  confidence: number;
  topPredictions: TopPrediction[];
  gradCamGrid: number[];
  gradCamGridSize: number;
  gradCamMethod?: string;
  gradCamMs?: number;
  visualObservations: string[];
  agronomicGuidance?: string;
  leafCoverageEstimate: number;
  inferenceMs?: number;
  ttaViews?: number;
  analyzedAt: string;
  imageWidth: number;
  imageHeight: number;
}

export interface DiagnosisRecord {
  id: string;
  specimenLabel: string;
  thumbnailDataUrl: string;
  gradCamDataUrl: string | null;
  analysis: LeafAnalysisResult;
}

export interface SampleSpecimen {
  id: string;
  label: string;
  crop: string;
  expectedClass: string;
  imageUrl: string;
  specimenCode: string;
}

export interface DatasetEntry {
  id: string;
  name: string;
  shortName: string;
  citation: string;
  imageCount: number;
  classesCovered: number;
  cropsCovered: number;
  environment: string;
  roleInPipeline: string;
  license: string;
  url: string;
}

export interface TrainingRunEntry {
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
