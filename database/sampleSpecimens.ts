import type { SampleSpecimen } from '../frontend/types/diagnostics';

export const SAMPLE_SPECIMENS: SampleSpecimen[] = [
  {
    id: 'tomato-early-blight',
    label: 'Tomato · Early Blight',
    crop: 'Tomato',
    expectedClass: 'Tomato___Early_blight',
    imageUrl: '/frontend/assets/images/leaf_tomato_early_blight_1795703712630.jpg',
    specimenCode: 'PV-TOM-029',
  },
  {
    id: 'apple-scab',
    label: 'Apple · Apple Scab',
    crop: 'Apple',
    expectedClass: 'Apple___Apple_scab',
    imageUrl: '/frontend/assets/images/leaf_apple_scab_1795703713374.jpg',
    specimenCode: 'PV-APP-001',
  },
  {
    id: 'potato-late-blight',
    label: 'Potato · Late Blight',
    crop: 'Potato',
    expectedClass: 'Potato___Late_blight',
    imageUrl: '/frontend/assets/images/leaf_potato_late_blight_1795703714622.jpg',
    specimenCode: 'PV-POT-021',
  },
  {
    id: 'tomato-healthy',
    label: 'Tomato · Healthy Control',
    crop: 'Tomato',
    expectedClass: 'Tomato___healthy',
    imageUrl: '/frontend/assets/images/leaf_tomato_healthy_1795703714194.jpg',
    specimenCode: 'PV-TOM-038',
  },
];
