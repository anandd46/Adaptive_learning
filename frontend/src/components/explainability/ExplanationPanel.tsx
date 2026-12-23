import { Loader2, Info, Lightbulb, Activity, CheckCircle, ShieldAlert } from 'lucide-react';
import { useGapExplanation, useRecommendationExplanation } from '@/hooks/useExplainability';
import FeatureContributionChart from '../ui/FeatureContributionChart';

interface Props {
  targetId: string;
  type: 'gap' | 'recommendation';
  onClose?: () => void;
}

export default function ExplanationPanel({ targetId, type, onClose }: Props) {
  const isGap = type === 'gap';
  const { data: gapData, isLoading: isLoadingGap, error: gapError } = useGapExplanation(isGap ? targetId : '');
  const { data: recData, isLoading: isLoadingRec, error: recError } = useRecommendationExplanation(!isGap ? targetId : '');

  const isLoading = isGap ? isLoadingGap : isLoadingRec;
  const error = isGap ? gapError : recError;
  const data = isGap ? gapData : recData;

  if (isLoading) {
    return (
      <div className="p-6 flex justify-center items-center h-48 bg-surface-900 rounded-xl border border-surface-700">
        <Loader2 className="animate-spin text-primary-500 w-8 h-8" />
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="p-6 bg-surface-900 rounded-xl border border-danger-500/30 flex flex-col items-center justify-center text-center h-48">
        <ShieldAlert className="text-danger-400 mb-2 w-8 h-8" />
        <p className="text-slate-300 text-sm">Unable to load explanation.</p>
        <p className="text-slate-500 text-xs mt-1">Please try again later.</p>
      </div>
    );
  }

  const { summary, method_used, confidence, features, evidence_used, rules } = data;

  return (
    <div className="bg-surface-900 rounded-xl border border-surface-700 overflow-hidden shadow-xl max-w-lg w-full">
      <div className="bg-surface-800 p-4 border-b border-surface-700 flex items-start justify-between">
        <div className="flex items-center gap-2">
          {isGap ? <Activity className="text-warning-400 w-5 h-5" /> : <Lightbulb className="text-accent-400 w-5 h-5" />}
          <h3 className="font-semibold text-slate-100">
            {isGap ? 'Why is this a knowledge gap?' : 'Why was this recommended?'}
          </h3>
        </div>
        {onClose && (
          <button onClick={onClose} className="text-slate-400 hover:text-slate-200 p-1">
            &times;
          </button>
        )}
      </div>

      <div className="p-5 space-y-6">
        <div className="bg-primary-500/10 border border-primary-500/20 p-4 rounded-lg">
          <p className="text-sm text-slate-200 leading-relaxed">{summary}</p>
        </div>

        {method_used === 'SHAP' && features && features.length > 0 && (
          <div>
            <h4 className="text-sm font-medium text-slate-300 mb-3 flex items-center gap-2">
              <BarChartIcon /> Feature Contributions
            </h4>
            <FeatureContributionChart features={features} />
          </div>
        )}

        {rules && rules.length > 0 && (
          <div>
            <h4 className="text-sm font-medium text-slate-300 mb-3 flex items-center gap-2">
              <CheckCircle className="w-4 h-4 text-success-500" /> Applied Rules
            </h4>
            <ul className="space-y-2">
              {rules.map((rule, idx) => (
                <li key={idx} className="text-sm text-slate-400 flex items-start gap-2 bg-surface-800 p-2 rounded">
                  <div className="w-1.5 h-1.5 rounded-full bg-primary-500 mt-1.5 shrink-0" />
                  {rule}
                </li>
              ))}
            </ul>
          </div>
        )}

        {evidence_used && evidence_used.length > 0 && (
          <div>
            <h4 className="text-sm font-medium text-slate-300 mb-2 flex items-center gap-2">
              <Info className="w-4 h-4 text-slate-400" /> Evidence
            </h4>
            <div className="flex flex-wrap gap-2">
              {evidence_used.map((ev, idx) => (
                <span key={idx} className="badge bg-surface-800 border border-surface-600 text-slate-300 text-xs">
                  {ev}
                </span>
              ))}
            </div>
          </div>
        )}

        <div className="flex justify-between items-center pt-4 border-t border-surface-700">
          <div className="text-xs text-slate-500">
            Method: <span className="text-slate-400 uppercase">{method_used}</span>
          </div>
          <div className="text-xs text-slate-500">
            Confidence: <span className="text-accent-400 font-medium">{Math.round(confidence * 100)}%</span>
          </div>
        </div>
      </div>
    </div>
  );
}

function BarChartIcon() {
  return (
    <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="text-primary-400">
      <line x1="12" y1="20" x2="12" y2="10"></line>
      <line x1="18" y1="20" x2="18" y2="4"></line>
      <line x1="6" y1="20" x2="6" y2="16"></line>
    </svg>
  );
}
