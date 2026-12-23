/**
 * Student Analytics Page — shows performance summary, mastery breakdown,
 * knowledge gaps, and engagement metrics.
 */
import { useQuery } from '@tanstack/react-query';
import { studentService } from '@/services/studentService';
import { useMastery, useKnowledgeGaps } from '@/hooks/useStudent';
import {
  BarChart3, TrendingUp, AlertTriangle, Target, Zap,
  BookOpen, Award, Flame, Loader2
} from 'lucide-react';

function StatCard({
  icon, label, value, sub, color = 'text-primary-400'
}: {
  icon: React.ReactNode;
  label: string;
  value: string | React.ReactNode;
  sub?: string;
  color?: string;
}) {
  return (
    <div className="card flex items-center gap-4">
      <div className="w-12 h-12 rounded-xl bg-primary-500/10 flex items-center justify-center shrink-0">
        <span className={color}>{icon}</span>
      </div>
      <div>
        <p className="text-xs text-slate-400 mb-0.5">{label}</p>
        <div className={`text-xl font-bold ${color}`}>{value}</div>
        {sub && <p className="text-xs text-slate-500 mt-0.5">{sub}</p>}
      </div>
    </div>
  );
}

function MasteryBar({ score, label }: { score: number; label: string }) {
  const pct = Math.round(score * 100);
  const color = score >= 0.8 ? 'bg-accent-500' : score >= 0.5 ? 'bg-warning-500' : 'bg-danger-500';
  const textColor = score >= 0.8 ? 'text-accent-400' : score >= 0.5 ? 'text-warning-400' : 'text-danger-400';
  return (
    <div className="flex items-center gap-3">
      <span className="text-sm text-slate-300 w-40 truncate shrink-0">{label}</span>
      <div className="flex-1 progress-bar h-2">
        <div className={`progress-fill h-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
      <span className={`text-sm font-semibold ${textColor} w-10 text-right`}>{pct}%</span>
    </div>
  );
}

export default function AnalyticsPage() {
  const { data: mastery, isLoading: loadingMastery } = useMastery();
  const { data: gaps, isLoading: loadingGaps } = useKnowledgeGaps();

  const { data: performance, isLoading: loadingPerf } = useQuery({
    queryKey: ['student-performance'],
    queryFn: () => studentService.getPerformance(),
  });

  const activeGaps = gaps?.filter(g => g.is_active) || [];
  const sortedMastery = [...(mastery || [])].sort((a, b) => b.mastery_score - a.mastery_score);

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6 animate-fade-in">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-slate-100 flex items-center gap-2">
          <BarChart3 className="text-primary-400" /> My Analytics
        </h1>
        <p className="text-slate-400 mt-1">Your learning performance overview.</p>
      </div>

      {/* Performance Summary Cards */}
      {loadingPerf ? (
        <div className="flex justify-center py-8"><Loader2 className="animate-spin text-primary-500 w-8 h-8" /></div>
      ) : (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <StatCard
            icon={<TrendingUp size={22} />}
            label="Overall Mastery"
            value={`${Math.round((performance?.overall_mastery ?? 0) * 100)}%`}
            sub="Across all topics"
            color="text-accent-400"
          />
          <StatCard
            icon={<BookOpen size={22} />}
            label="Topics Started"
            value={performance?.topics_started?.toString() ?? '0'}
            sub={`${performance?.topics_mastered ?? 0} mastered`}
            color="text-primary-400"
          />
          <StatCard
            icon={<Target size={22} />}
            label="Avg Accuracy"
            value={`${Math.round((performance?.average_accuracy_across_topics ?? 0) * 100)}%`}
            sub={`${performance?.total_quiz_attempts ?? 0} quiz attempts`}
            color="text-warning-400"
          />
          <StatCard
            icon={<Flame size={22} />}
            label="Streak"
            value={`${performance?.current_streak_days ?? 0} days`}
            sub={`Engagement: ${Math.round((performance?.engagement_score ?? 0) * 100)}%`}
            color="text-danger-400"
          />
        </div>
      )}

      <div className="grid lg:grid-cols-2 gap-6">
        {/* Topic Mastery Breakdown */}
        <div className="card">
          <div className="flex items-center justify-between mb-5">
            <div>
              <h2 className="section-title">Topic Mastery</h2>
              <p className="section-subtitle">Sorted strongest → weakest</p>
            </div>
            <Award size={20} className="text-slate-500" />
          </div>
          {loadingMastery ? (
            <div className="py-8 flex justify-center"><Loader2 className="animate-spin text-primary-500" /></div>
          ) : !sortedMastery.length ? (
            <p className="text-slate-500 text-sm py-8 text-center">No mastery data yet.</p>
          ) : (
            <div className="space-y-3">
              {sortedMastery.map(t => (
                <MasteryBar
                  key={t.topic_id}
                  score={t.mastery_score}
                  label={t.topic_title || t.topic_name || 'Topic'}
                />
              ))}
            </div>
          )}
        </div>

        {/* Knowledge Gaps */}
        <div className="card">
          <div className="flex items-center justify-between mb-5">
            <div>
              <h2 className="section-title">Knowledge Gaps</h2>
              <p className="section-subtitle">{activeGaps.length} active gap{activeGaps.length !== 1 ? 's' : ''} detected</p>
            </div>
            <AlertTriangle size={20} className="text-slate-500" />
          </div>
          {loadingGaps ? (
            <div className="py-8 flex justify-center"><Loader2 className="animate-spin text-primary-500" /></div>
          ) : !activeGaps.length ? (
            <div className="py-8 text-center text-slate-500 text-sm">
              <Award className="w-12 h-12 mx-auto mb-3 text-accent-500" />
              <p>No active knowledge gaps — great work!</p>
            </div>
          ) : (
            <div className="space-y-3">
              {activeGaps.map(g => {
                const sevColor =
                  g.severity === 'critical' ? 'badge-danger' :
                  g.severity === 'high' ? 'badge-warning' :
                  g.severity === 'medium' ? 'badge-primary' : 'badge-success';
                return (
                  <div key={g.id} className="p-3 bg-surface-800 rounded-xl border border-surface-700 flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <p className="text-sm font-medium text-slate-200 truncate">
                        {g.topic_title || g.topic_name || 'Unknown Topic'}
                      </p>
                      <p className="text-xs text-slate-500 mt-0.5">
                        Gap score: {Math.round(g.gap_score * 100)}% · Priority {g.priority}
                      </p>
                    </div>
                    <span className={`badge ${sevColor} text-xs capitalize shrink-0`}>{g.severity}</span>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Strongest / Weakest */}
      {performance && (
        <div className="grid sm:grid-cols-2 gap-4">
          {performance.strongest_topic && (
            <div className="card border-accent-500/20">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-xl bg-accent-500/10 flex items-center justify-center">
                  <Award className="text-accent-400" size={20} />
                </div>
                <div>
                  <p className="text-xs text-slate-400">Strongest Topic</p>
                  <p className="text-base font-bold text-accent-300">{performance.strongest_topic}</p>
                </div>
              </div>
            </div>
          )}
          {performance.weakest_topic && (
            <div className="card border-danger-500/20">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-xl bg-danger-500/10 flex items-center justify-center">
                  <Zap className="text-danger-400" size={20} />
                </div>
                <div>
                  <p className="text-xs text-slate-400">Needs Most Work</p>
                  <p className="text-base font-bold text-danger-300">{performance.weakest_topic}</p>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      <p className="text-xs text-slate-600 text-center italic">
        Analytics are based on SYNTHETIC DEMO data — not for research conclusions.
      </p>
    </div>
  );
}
