import { useCallback, useEffect, useRef, useState } from 'react';
import { LogOut } from 'lucide-react';
import { AnalyzeView } from './components/AnalyzeView';
import { AuthView } from './components/AuthView';
import { HistoryView } from './components/HistoryView';
import { ReportView } from './components/ReportView';
import { SAMPLE_SPECIMENS } from '../database/sampleSpecimens';
import type {
  DiagnosisRecord,
  LeafAnalysisResult,
  UserProfile,
} from './types/diagnostics';

type ActiveTab = 'analyze' | 'history' | 'report';

async function imageUrlToBase64(
  src: string
): Promise<{ base64: string; mimeType: string; width: number; height: number }> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    if (/^https?:\/\//i.test(src)) {
      img.crossOrigin = 'anonymous';
    }
    img.onload = () => {
      const maxDim = 768;
      const scale = Math.min(
        1,
        maxDim / Math.max(img.naturalWidth, img.naturalHeight)
      );
      const w = Math.max(1, Math.round(img.naturalWidth * scale));
      const h = Math.max(1, Math.round(img.naturalHeight * scale));
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        reject(new Error('Could not initialize image canvas context.'));
        return;
      }
      ctx.fillStyle = '#808080';
      ctx.fillRect(0, 0, w, h);
      ctx.drawImage(img, 0, 0, w, h);
      const dataUrl = canvas.toDataURL('image/jpeg', 0.9);
      const base64 = dataUrl.split(',')[1] ?? '';
      resolve({
        base64,
        mimeType: 'image/jpeg',
        width: img.naturalWidth,
        height: img.naturalHeight,
      });
    };
    img.onerror = () => reject(new Error('Failed to load selected leaf image.'));
    img.src = src;
  });
}

export default function App() {
  const [user, setUser] = useState<UserProfile | null>(null);
  const [authToken, setAuthToken] = useState<string | null>(null);
  const [authChecking, setAuthChecking] = useState<boolean>(true);

  const [activeTab, setActiveTab] = useState<ActiveTab>('analyze');
  const [history, setHistory] = useState<DiagnosisRecord[]>([]);
  const [activeRecordId, setActiveRecordId] = useState<string | null>(null);

  const [activeImageSrc, setActiveImageSrc] = useState<string | null>(
    SAMPLE_SPECIMENS[0].imageUrl
  );
  const [activeSpecimenLabel, setActiveSpecimenLabel] = useState<string>(
    SAMPLE_SPECIMENS[0].label
  );
  const [analysis, setAnalysis] = useState<LeafAnalysisResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const requestCounterRef = useRef(0);
  const activeLabelRef = useRef(activeSpecimenLabel);
  activeLabelRef.current = activeSpecimenLabel;
  const authTokenRef = useRef<string | null>(authToken);
  authTokenRef.current = authToken;

  const apiFetch = useCallback(
    (input: string, init: RequestInit = {}, tokenOverride?: string | null) => {
      const headers = new Headers(init.headers);
      headers.set('X-Requested-With', 'PhytoScan');
      const token =
        tokenOverride !== undefined ? tokenOverride : authTokenRef.current;
      if (token && !headers.has('Authorization')) {
        headers.set('Authorization', `Bearer ${token}`);
      }
      return fetch(input, {
        ...init,
        headers,
        credentials: 'include',
      });
    },
    []
  );

  const loadUserHistory = useCallback(
    async (tokenOverride?: string | null) => {
      try {
        const res = await apiFetch('/api/diagnoses', {}, tokenOverride);
        if (res.status === 401) {
          setUser(null);
          setAuthToken(null);
          setHistory([]);
          return;
        }
        if (res.ok) {
          const json = (await res.json()) as { records?: DiagnosisRecord[] };
          const saved = json.records ?? [];
          setHistory(saved);
          if (saved.length > 0) {
            const latest = saved[0];
            setActiveRecordId(latest.id);
            if (latest.thumbnailDataUrl) {
              setActiveImageSrc(latest.thumbnailDataUrl);
            }
            setActiveSpecimenLabel(latest.specimenLabel);
            setAnalysis(latest.analysis);
          } else {
            setActiveRecordId(null);
            setActiveImageSrc(SAMPLE_SPECIMENS[0].imageUrl);
            setActiveSpecimenLabel(SAMPLE_SPECIMENS[0].label);
            setAnalysis(null);
          }
        }
      } catch {
        setHistory([]);
      }
    },
    [apiFetch]
  );

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await apiFetch('/api/auth/me');
        if (!cancelled && res.ok) {
          const payload = (await res.json()) as {
            user?: UserProfile;
            token?: string;
          };
          if (payload.user) {
            const token = payload.token ?? null;
            setUser(payload.user);
            setAuthToken(token);
            await loadUserHistory(token);
          }
        }
      } catch {
        // Stay signed out
      } finally {
        if (!cancelled) {
          setAuthChecking(false);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [apiFetch, loadUserHistory]);

  const handleAuthSuccess = useCallback(
    (signedInUser: UserProfile, token: string) => {
      setUser(signedInUser);
      setAuthToken(token);
      setError(null);
      setActiveTab('analyze');
      loadUserHistory(token);
    },
    [loadUserHistory]
  );

  const handleSignOut = useCallback(async () => {
    requestCounterRef.current++;
    try {
      await apiFetch('/api/auth/logout', { method: 'POST' });
    } catch {
      // Clear local state regardless
    }
    setUser(null);
    setAuthToken(null);
    setHistory([]);
    setActiveRecordId(null);
    setAnalysis(null);
    setError(null);
    setActiveImageSrc(SAMPLE_SPECIMENS[0].imageUrl);
    setActiveSpecimenLabel(SAMPLE_SPECIMENS[0].label);
    setActiveTab('analyze');
  }, [apiFetch]);

  const runDiagnosisForImage = useCallback(
    async (src: string, label: string) => {
      const reqId = ++requestCounterRef.current;
      setIsAnalyzing(true);
      setError(null);

      try {
        const { base64, mimeType, width, height } = await imageUrlToBase64(src);
        const requestBody = JSON.stringify({
          imageBase64: base64,
          mimeType,
          imageWidth: width,
          imageHeight: height,
          specimenLabel: label,
          thumbnailDataUrl: src,
        });

        let response: Response | null = null;
        let rawText = '';
        for (let attempt = 0; attempt < 3; attempt++) {
          response = await apiFetch('/api/analyze-leaf', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: requestBody,
          });
          if (reqId !== requestCounterRef.current) return;

          rawText = await response.text();
          const isTransientProxy =
            response.status === 429 ||
            response.status === 502 ||
            response.status === 503 ||
            /rate exceeded/i.test(rawText);

          if (!isTransientProxy || attempt === 2) {
            break;
          }
          await new Promise((r) => setTimeout(r, 900 * (attempt + 1)));
          if (reqId !== requestCounterRef.current) return;
        }

        if (!response) {
          throw new Error('No response received from analysis server.');
        }

        if (response.status === 401) {
          setUser(null);
          setAuthToken(null);
          throw new Error('Your session expired. Please sign in again.');
        }

        let payload: Record<string, unknown> | null = null;
        try {
          payload = rawText
            ? (JSON.parse(rawText) as Record<string, unknown>)
            : null;
        } catch {
          payload = null;
        }

        if (!response.ok || !payload) {
          const errText =
            (payload && typeof payload.error === 'string' && payload.error) ||
            (rawText && rawText.trim().slice(0, 140)) ||
            `Server responded with ${response.status}`;
          throw new Error(errText);
        }

        const result = payload as unknown as LeafAnalysisResult;
        const newRecordId =
          result.recordId ||
          `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;

        setAnalysis(result);
        setActiveRecordId(newRecordId);
        setHistory((prev) => [
          {
            id: newRecordId,
            specimenLabel: label,
            thumbnailDataUrl: src,
            gradCamDataUrl: null,
            analysis: result,
          },
          ...prev.slice(0, 29),
        ]);
      } catch (err: unknown) {
        if (reqId !== requestCounterRef.current) return;
        const msg =
          err instanceof Error
            ? err.message
            : 'Unable to complete leaf diagnosis.';
        setError(msg);
        setAnalysis(null);
      } finally {
        if (reqId === requestCounterRef.current) {
          setIsAnalyzing(false);
        }
      }
    },
    [apiFetch]
  );

  const handleSelectImage = useCallback(
    (imageSrc: string, label: string, autoAnalyze = true) => {
      setActiveImageSrc(imageSrc);
      setActiveSpecimenLabel(label);
      setAnalysis(null);
      setActiveRecordId(null);
      if (autoAnalyze) {
        runDiagnosisForImage(imageSrc, label);
      }
    },
    [runDiagnosisForImage]
  );

  const handleRunCurrentAnalysis = useCallback(() => {
    if (activeImageSrc) {
      runDiagnosisForImage(activeImageSrc, activeLabelRef.current);
    }
  }, [activeImageSrc, runDiagnosisForImage]);

  const handleSnapshotsReady = useCallback(
    (thumbUrl: string | null, gradCamUrl: string | null) => {
      if (!activeRecordId) return;
      setHistory((prev) =>
        prev.map((rec) =>
          rec.id === activeRecordId
            ? {
                ...rec,
                thumbnailDataUrl: thumbUrl || rec.thumbnailDataUrl,
                gradCamDataUrl: gradCamUrl || rec.gradCamDataUrl,
              }
            : rec
        )
      );
      if (thumbUrl || gradCamUrl) {
        apiFetch(
          `/api/diagnoses/${encodeURIComponent(activeRecordId)}/snapshots`,
          {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              thumbnailDataUrl: thumbUrl,
              gradCamDataUrl: gradCamUrl,
            }),
          }
        ).catch(() => {});
      }
    },
    [activeRecordId, apiFetch]
  );

  const handleQueryDiagnoses = useCallback(
    async (
      search: string,
      status: 'all' | 'diseased' | 'healthy'
    ): Promise<DiagnosisRecord[]> => {
      const params = new URLSearchParams();
      if (search) params.set('q', search);
      if (status !== 'all') params.set('status', status);
      const res = await apiFetch(`/api/diagnoses?${params.toString()}`);
      if (res.status === 401) {
        setUser(null);
        setAuthToken(null);
        return [];
      }
      if (!res.ok) {
        throw new Error('Failed to load saved diagnoses.');
      }
      const json = (await res.json()) as { records?: DiagnosisRecord[] };
      return Array.isArray(json.records) ? json.records : [];
    },
    [apiFetch]
  );

  const handleInspectRecord = useCallback((record: DiagnosisRecord) => {
    setActiveRecordId(record.id);
    if (record.thumbnailDataUrl) {
      setActiveImageSrc(record.thumbnailDataUrl);
    }
    setActiveSpecimenLabel(record.specimenLabel);
    setAnalysis(record.analysis);
    setError(null);
    setActiveTab('analyze');
  }, []);

  const handleIncludeInReport = useCallback((record: DiagnosisRecord) => {
    setActiveRecordId(record.id);
    if (record.thumbnailDataUrl) {
      setActiveImageSrc(record.thumbnailDataUrl);
    }
    setActiveSpecimenLabel(record.specimenLabel);
    setAnalysis(record.analysis);
    setActiveTab('report');
  }, []);

  const handleDeleteRecord = useCallback(
    async (id: string) => {
      try {
        await apiFetch(`/api/diagnoses/${encodeURIComponent(id)}`, {
          method: 'DELETE',
        });
      } catch {
        // Ignore network error and update local state
      }
      setHistory((prev) => prev.filter((r) => r.id !== id));
      if (activeRecordId === id) {
        setActiveRecordId(null);
      }
    },
    [activeRecordId, apiFetch]
  );

  const handleClearAll = useCallback(async () => {
    try {
      await apiFetch('/api/diagnoses', { method: 'DELETE' });
    } catch {
      // Ignore network error and update local state
    }
    setHistory([]);
    setActiveRecordId(null);
  }, [apiFetch]);

  if (authChecking) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[#F8FAFC] text-slate-600 text-sm">
        Loading workspace...
      </div>
    );
  }

  if (!user) {
    return <AuthView onAuthSuccess={handleAuthSuccess} />;
  }

  const selectedReportRecord =
    history.find((r) => r.id === activeRecordId) ?? history[0] ?? null;

  const navItems: Array<{ id: ActiveTab; label: string }> = [
    { id: 'analyze', label: 'Analyze' },
    { id: 'history', label: 'Previous Diagnoses' },
    { id: 'report', label: 'Report' },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-slate-900">
      <header className="no-print sticky top-0 z-30 bg-white border-b border-slate-200">
        <div className="max-w-[1440px] mx-auto px-6 h-16 flex items-center justify-between gap-6">
          <button
            type="button"
            onClick={() => setActiveTab('analyze')}
            className="text-lg font-bold tracking-tight text-slate-950 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600 rounded"
          >
            PhytoScan
          </button>

          <nav
            aria-label="Primary sections"
            className="flex items-center gap-6 overflow-x-auto"
          >
            {navItems.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`py-1 text-sm font-medium transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                    isActive
                      ? 'text-teal-800 border-teal-700'
                      : 'text-slate-600 border-transparent hover:text-slate-950 hover:border-slate-300'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-3 shrink-0">
            <span
              className="hidden md:inline text-xs text-slate-600 max-w-[180px] truncate"
              title={user.email}
            >
              {user.name}
            </span>
            <button
              type="button"
              onClick={handleSignOut}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
            >
              <LogOut className="w-3.5 h-3.5" />
              Sign out
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('report')}
              className="hidden sm:inline-flex px-4 py-2 text-xs font-medium text-white bg-teal-700 rounded-md hover:bg-teal-800 transition-colors whitespace-nowrap shrink-0"
            >
              Generate Report
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 pb-10">
        {activeTab === 'analyze' && (
          <AnalyzeView
            activeImageSrc={activeImageSrc}
            activeSpecimenLabel={activeSpecimenLabel}
            analysis={analysis}
            isAnalyzing={isAnalyzing}
            error={error}
            onSelectImage={handleSelectImage}
            onRunAnalysis={handleRunCurrentAnalysis}
            onSnapshotsReady={handleSnapshotsReady}
            onOpenReport={() => setActiveTab('report')}
          />
        )}

        {activeTab === 'history' && (
          <HistoryView
            records={history}
            activeRecordId={activeRecordId}
            onQueryDiagnoses={handleQueryDiagnoses}
            onInspectRecord={handleInspectRecord}
            onIncludeInReport={handleIncludeInReport}
            onDeleteRecord={handleDeleteRecord}
            onClearAll={handleClearAll}
            onGoToAnalyze={() => setActiveTab('analyze')}
          />
        )}

        {activeTab === 'report' && (
          <ReportView
            records={history}
            selectedRecord={selectedReportRecord}
            onSelectRecordId={(id) => setActiveRecordId(id)}
            onGoToAnalyze={() => setActiveTab('analyze')}
          />
        )}
      </main>
    </div>
  );
}
