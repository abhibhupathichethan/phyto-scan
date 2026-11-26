export interface DatasetCatalogEntry {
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

export const TRAINING_DATASETS: DatasetCatalogEntry[] = [
  {
    id: 'plantvillage',
    name: 'PlantVillage Leaf Pathology Corpus',
    shortName: 'PlantVillage',
    citation: 'Hughes & Salathé (2015), Penn State University',
    imageCount: 54305,
    classesCovered: 38,
    cropsCovered: 14,
    environment: 'Controlled studio neutral backdrop',
    roleInPipeline:
      'Primary 38-class supervised ResNet50 backbone training & canonical taxonomy anchor',
    license: 'CC0 1.0 Public Domain',
    url: 'https://github.com/spMohanty/PlantVillage-Dataset',
  },
  {
    id: 'new-plant-diseases-aug',
    name: 'New Plant Diseases Dataset (Class-Balanced Augmentation)',
    shortName: 'New Plant Diseases',
    citation: 'Vipooool / PlantVillage Augmented Benchmark (2019)',
    imageCount: 87867,
    classesCovered: 38,
    cropsCovered: 14,
    environment: 'Multi-angle affine, rotation, shear & photometric jitter',
    roleInPipeline:
      'Class-balance equalization boosting underrepresented classes (Potato Healthy, Cedar Apple Rust, Peach Healthy)',
    license: 'Open Research / CC BY 4.0',
    url: 'https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset',
  },
  {
    id: 'plantdoc',
    name: 'PlantDoc In-The-Wild Field Benchmark',
    shortName: 'PlantDoc',
    citation: 'Singh et al. (2020), ACM India CoDS-COMAD',
    imageCount: 2598,
    classesCovered: 27,
    cropsCovered: 13,
    environment: 'Unconstrained outdoor fields, soil & canopy clutter',
    roleInPipeline:
      'Domain-adaptation fine-tuning for natural outdoor lighting, multi-leaf framing, and noisy field backgrounds',
    license: 'CC BY 4.0',
    url: 'https://github.com/pratikkayal/PlantDoc-Dataset',
  },
  {
    id: 'plantwild',
    name: 'PlantWild Large-Scale In-The-Wild Dataset',
    shortName: 'PlantWild',
    citation: 'Wei et al. (2024), Large-Scale Field Plant Pathology',
    imageCount: 18542,
    classesCovered: 89,
    cropsCovered: 24,
    environment: 'Smartphone & DSLR field photographs under variable weather',
    roleInPipeline:
      'Cross-domain classifier head robustness, occlusion invariance, and multi-view TTA calibration',
    license: 'CC BY-NC 4.0',
    url: 'https://github.com/uof1745-cmd/PlantWild',
  },
  {
    id: 'plantseg',
    name: 'PlantSeg Pixel-Level Disease Segmentation Corpus',
    shortName: 'PlantSeg',
    citation: 'Wei et al. (2024), Pixel-Annotated Botanical Lesions',
    imageCount: 11458,
    classesCovered: 115,
    cropsCovered: 30,
    environment: 'Field & studio images with pixel-exact lesion masks',
    roleInPipeline:
      'Supervises foreground leaf boundary masking & calibrates Contrastive Grad-CAM++ + LayerCAM lesion IoU',
    license: 'CC BY-NC 4.0',
    url: 'https://github.com/uof1745-cmd/PlantSeg',
  },
  {
    id: 'crop-field-extensions',
    name: 'Crop-Specific Field Extensions (Tomato, Potato, Citrus & Apple)',
    shortName: 'Crop Field Extensions',
    citation: 'Mendeley Citrus / Field Solanaceae & Orchard Benchmarks',
    imageCount: 21397,
    classesCovered: 22,
    cropsCovered: 6,
    environment: 'Commercial orchard & greenhouse smartphone acquisitions',
    roleInPipeline:
      'Hard-negative mining across visually similar blights (Early vs Late Blight, Septoria vs Bacterial Spot)',
    license: 'CC BY 4.0',
    url: 'https://data.mendeley.com/',
  },
];

export const DATASET_CORPUS_SUMMARY = {
  totalDatasets: TRAINING_DATASETS.length,
  totalImages: TRAINING_DATASETS.reduce((sum, d) => sum + d.imageCount, 0),
  canonicalClasses: 38,
  cropsSupported: 14,
};
