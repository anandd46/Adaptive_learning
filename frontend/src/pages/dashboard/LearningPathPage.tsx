/**
 * LearningPathPage — renders the adaptive learning path.
 * 
 * Backend LearningPathResponse shape:
 *   { success, student_id, items: [{order_index, topic_id, topic_title,
 *     action_type, difficulty, priority, recommendation_score, reason,
 *     mastery_score}], total_items, generated_at }
 */
import { useState } from 'react';
import { useLearningPath, useGenerateLearningPath } from '@/hooks/useStudent';
import {
  Loader2, BookOpen, Clock, AlertTriangle, RefreshCw,
  TrendingUp, CheckCircle, ArrowRight
} from 'lucide-react';

function difficultyColor(d: string) {
  switch (d) {
    case 'beginner':     return 'badge-success';
    case 'intermediate': return 'badge-warning';
    case 'advanced':     return 'badge-danger';
    default:             return 'badge-primary';
  }
}

function actionIcon(type: string) {
  switch (type) {
    case 'review_topic':        return <BookOpen className="w-4 h-4" />;
    case 'practice':            return <TrendingUp className="w-4 h-4" />;
    case 'quiz':                return <CheckCircle className="w-4 h-4" />;
    case 'remedial_learning':   return <AlertTriangle className="w-4 h-4" />;
    case 'advanced_learning':   return <ArrowRight className="w-4 h-4" />;
    default:                    return <BookOpen className="w-4 h-4" />;
  }
}

export default function LearningPathPage() {
  const { data: pathData, isLoading, error, refetch } = useLearningPath();
  const generateMutation = useGenerateLearningPath();
  const [expanded, setExpanded] = useState<string | null>(null);

  const handleGenerate = async () => {
    await generateMutation.mutateAsync();
    refetch();
  };

  if (isLoading || generateMutation.isPending) {
    return (
      <div className="p-6 max-w-4xl mx-auto flex flex-col items-center justify-center h-64 gap-4">
        <Loader2 className="animate-spin text-primary-500 w-10 h-10" />
        <p className="text-slate-400 text-sm">
          {generateMutation.isPending ? 'Generating your learning path…' : 'Loading your learning path…'}
        </p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-6 max-w-4xl mx-auto text-center mt-12 card border-danger-500/30">
        <AlertTriangle className="text-danger-400 w-12 h-12 mx-auto mb-4" />
        <h2 className="text-xl font-bold text-slate-100">Unable to load Learning Path</h2>
        <p className="text-slate-400 mt-2">There was an error connecting to the adaptive engine.</p>
        <button onClick={() => refetch()} className="btn-primary mt-4 px-6">
          Retry
        </button>
      </div>
    );
  }

  const items = pathData?.items ?? [];

  return (
    <div className="p-6 max-w-4xl mx-auto space-y-8 animate-fade-in">
      {/* Header */}
      <div className="flex items-start justify-between">
        <div>
          <h1 className="text-2xl font-bold text-slate-100">My Learning Path</h1>
          <p className="text-slate-400 mt-1">Your personalized journey through the curriculum.</p>
          {pathData?.generated_at && (
            <p className="text-xs text-slate-500 mt-1">
              Generated: {new Date(pathData.generated_at).toLocaleString()}
            </p>
          )}
        </div>
        <button
          onClick={handleGenerate}
          disabled={generateMutation.isPending}
          className="btn-primary flex items-center gap-2 text-sm py-2 px-4"
        >
          <RefreshCw size={14} className={generateMutation.isPending ? 'animate-spin' : ''} />
          Regenerate
        </button>
      </div>

      {/* Empty state */}
      {items.length === 0 ? (
        <div className="text-center py-16 card border-dashed border-slate-700">
          <BookOpen className="text-slate-600 w-16 h-16 mx-auto mb-4" />
          <h3 className="text-lg font-semibold text-slate-300 mb-2">No Learning Path Yet</h3>
          <p className="text-slate-500 text-sm mb-6">
            Generate your personalized learning path based on your current mastery and knowledge gaps.
          </p>
          <button onClick={handleGenerate} className="btn-primary px-8 py-2.5">
            Generate My Path
          </button>
        </div>
      ) : (
        <>
          {/* Summary */}
          <div className="grid grid-cols-3 gap-4">
            <div className="card text-center">
              <p className="text-2xl font-bold text-primary-400">{items.length}</p>
              <p className="text-xs text-slate-500 mt-1">Topics</p>
            </div>
            <div className="card text-center">
              <p className="text-2xl font-bold text-accent-400">
                {Math.round(items.reduce((s, i) => s + i.mastery_score, 0) / items.length * 100)}%
              </p>
              <p className="text-xs text-slate-500 mt-1">Avg Mastery</p>
            </div>
            <div className="card text-center">
              <p className="text-2xl font-bold text-warning-400">
                {items.filter(i => i.mastery_score < 0.65).length}
              </p>
              <p className="text-xs text-slate-500 mt-1">Need Focus</p>
            </div>
          </div>

          {/* Path timeline */}
          <div className="relative">
            <div className="absolute left-8 top-0 bottom-0 w-0.5 bg-surface-700" />
            <div className="space-y-4">
              {items.map((item) => {
                const isExpanded = expanded === item.topic_id;
                const masteryPct = Math.round(item.mastery_score * 100);
                const isWeak = item.mastery_score < 0.5;
                const isMedium = item.mastery_score >= 0.5 && item.mastery_score < 0.75;

                return (
                  <div key={`${item.topic_id}-${item.order_index}`} className="relative pl-20">
                    {/* Step circle */}
                    <div className={`absolute left-[1.4rem] -translate-x-1/2 w-8 h-8 rounded-full border-4 border-surface-900
                      flex items-center justify-center text-xs font-bold
                      ${item.order_index === 1 ? 'bg-accent-500 text-white ring-4 ring-accent-500/20' :
                        isWeak ? 'bg-danger-600 text-white' :
                        isMedium ? 'bg-warning-600 text-white' : 'bg-success-600 text-white'}`}>
                      {item.order_index}
                    </div>

                    <div
                      className={`card cursor-pointer hover:border-primary-500/50 transition-all
                        ${item.order_index === 1 ? 'ring-2 ring-accent-500/40 shadow-lg shadow-accent-500/10' : ''}`}
                      onClick={() => setExpanded(isExpanded ? null : item.topic_id)}
                    >
                      <div className="flex items-start justify-between gap-4">
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center gap-2 mb-1 flex-wrap">
                            <span className="text-xs text-slate-500 uppercase tracking-wider">
                              Step {item.order_index}
                            </span>
                            <span className={`badge text-[10px] ${difficultyColor(item.difficulty)}`}>
                              {item.difficulty}
                            </span>
                            <span className="badge badge-primary text-[10px] flex items-center gap-1">
                              {actionIcon(item.action_type)}
                              {item.action_type.replace(/_/g, ' ')}
                            </span>
                          </div>
                          <h3 className="text-base font-bold text-slate-100 truncate">
                            {item.topic_title}
                          </h3>
                        </div>

                        <div className="text-right shrink-0">
                          <p className={`text-lg font-bold ${
                            isWeak ? 'text-danger-400' : isMedium ? 'text-warning-400' : 'text-success-400'
                          }`}>
                            {masteryPct}%
                          </p>
                          <p className="text-xs text-slate-500">Mastery</p>
                        </div>
                      </div>

                      {/* Mastery bar */}
                      <div className="mt-3 progress-bar h-1.5">
                        <div
                          className={`progress-fill h-full ${
                            isWeak ? 'bg-danger-500' : isMedium ? 'bg-warning-500' : 'bg-success-500'
                          }`}
                          style={{ width: `${masteryPct}%` }}
                        />
                      </div>

                      {/* Expanded detail */}
                      {isExpanded && (
                        <div className="mt-4 pt-4 border-t border-surface-700 space-y-3 animate-fade-in">
                          {item.reason && (
                            <div className="p-3 bg-primary-500/10 rounded-xl border border-primary-500/20">
                              <p className="text-xs font-medium text-primary-300 mb-1">Why is this here?</p>
                              <p className="text-xs text-slate-400">{item.reason}</p>
                            </div>
                          )}
                          <div className="grid grid-cols-2 gap-3 text-xs">
                            <div className="p-2 bg-surface-800 rounded-lg">
                              <p className="text-slate-500 mb-0.5">Priority</p>
                              <p className="font-semibold text-slate-200">{item.priority}</p>
                            </div>
                            <div className="p-2 bg-surface-800 rounded-lg">
                              <p className="text-slate-500 mb-0.5">Rec. Score</p>
                              <p className="font-semibold text-slate-200">
                                {Math.round(item.recommendation_score * 100)}%
                              </p>
                            </div>
                          </div>
                          <button className="btn-primary w-full flex items-center justify-center gap-2 text-sm py-2">
                            <Clock size={14} /> Start {item.action_type.replace(/_/g, ' ')}
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {pathData?.disclaimer && (
            <p className="text-xs text-slate-600 text-center italic">{pathData.disclaimer}</p>
          )}
        </>
      )}
    </div>
  );
}
