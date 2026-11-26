import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import { getDatabase } from '../database/db.ts';
import { loadResNet50Model } from './ml/resnet50.ts';
import { createApiRouter, type ModelStatusState } from './routes/api.ts';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const rootDir = path.resolve(__dirname, '..');

const PORT = 3000;

export async function startBackendServer(): Promise<void> {
  const app = express();
  app.use(express.json({ limit: '15mb' }));

  // Initialize SQLite database & seed multi-dataset catalog
  getDatabase();
  console.log('[Database] SQLite schema & multi-dataset catalog ready.');

  const modelStatus: ModelStatusState = {
    weightsLoaded: false,
    weightsError: null,
  };

  loadResNet50Model()
    .then(() => {
      modelStatus.weightsLoaded = true;
      console.log('[ResNet50] 38-class model loaded and ready.');
    })
    .catch((err: unknown) => {
      modelStatus.weightsError =
        err instanceof Error ? err.message : 'Failed to load ResNet50 weights.';
      console.error('[ResNet50] Weight warmup error:', modelStatus.weightsError);
    });

  app.use('/api', createApiRouter(modelStatus));

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(rootDir, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`PhytoScan server running at http://localhost:${PORT}`);
  });
}
