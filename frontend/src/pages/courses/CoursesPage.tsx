/**
 * Courses Page — shows all topics (courses) with mastery status.
 * Uses topic mastery data and knowledge graph concepts.
 */
import { useQuery } from '@tanstack/react-query';
import { useMastery } from '@/hooks/useStudent';
import { knowledgeGraphService } from '@/services/knowledgeGraphService';
import { GraphNode } from '@/types/api';
import {
  BookOpen, Loader2, CheckCircle, AlertTriangle,
  TrendingUp, Lock, Zap
} from 'lucide-react';

function difficultyBadge(diff?: string) {
  switch (diff?.toLowerCase()) {
    case 'beginner':     return 'badge-success';
    case 'intermediate': return 'badge-warning';
    case 'advanced':     return 'badge-danger';
    default:             return 'badge-primary';
  }
}

function MasteryIcon({ score }: { score?: number }) {
  if (score === undefined || score === null) return <Lock className="text-slate-600 w-5 h-5" />;
  if (score >= 0.8) return <CheckCircle className="text-accent-400 w-5 h-5" />;
  if (score >= 0.5) return <TrendingUp className="text-warning-400 w-5 h-5" />;
  return <AlertTriangle className="text-danger-400 w-5 h-5" />;
}

export default function CoursesPage() {
  const { data: masteryData, isLoading: loadingMastery } = useMastery();

  const { data: graphData, isLoading: loadingGraph } = useQuery({
    queryKey: ['knowledge-graph'],
    queryFn: () => knowledgeGraphService.getGraph(),
  });

  const isLoading = loadingMastery || loadingGraph;

  // Build mastery map by topic title for quick lookup
  const masteryByTitle = new Map<string, number>(
    (masteryData || []).map(m => [m.topic_title || m.topic_name || '', m.mastery_score])
  );

  // Group KG nodes by domain
  const nodesByDomain = new Map<string, GraphNode[]>();
  if (graphData?.nodes) {
    for (const node of graphData.nodes) {
      const domain = node.domain || node.subject || 'General';
      if (!nodesByDomain.has(domain)) nodesByDomain.set(domain, []);
      nodesByDomain.get(domain)!.push(node);
    }
  }

  // If no KG data, fall back to mastery records
  const useFallback = !graphData?.nodes?.length && masteryData?.length;

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6 animate-fade-in">
      {/* Header */}
      <div className="flex items-start justify-between">
        <div>
          <h1 className="text-2xl font-bold text-slate-100 flex items-center gap-2">
            <BookOpen className="text-primary-400" /> Courses
          </h1>
          <p className="text-slate-400 mt-1">Browse topics and track your mastery.</p>
        </div>
        <div className="flex items-center gap-4 text-xs text-slate-400">
          <span className="flex items-center gap-1"><CheckCircle className="text-accent-400 w-4 h-4" /> ≥80% mastery</span>
          <span className="flex items-center gap-1"><TrendingUp className="text-warning-400 w-4 h-4" /> In progress</span>
          <span className="flex items-center gap-1"><AlertTriangle className="text-danger-400 w-4 h-4" /> Needs work</span>
        </div>
      </div>

      {isLoading ? (
        <div className="flex justify-center py-16">
          <Loader2 className="animate-spin text-primary-500 w-10 h-10" />
        </div>
      ) : useFallback ? (
        // Fallback: flat list from mastery data
        <div className="card">
          <h2 className="section-title mb-4">All Topics</h2>
          <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {(masteryData || []).map(t => {
              const pct = Math.round(t.mastery_score * 100);
              const color = t.mastery_score >= 0.8 ? 'bg-accent-500' : t.mastery_score >= 0.5 ? 'bg-warning-500' : 'bg-danger-500';
              return (
                <div key={t.topic_id} className="p-4 bg-surface-800 rounded-xl border border-surface-700 hover:border-primary-500/50 transition-colors">
                  <div className="flex items-start justify-between mb-3">
                    <h3 className="font-semibold text-slate-100 text-sm leading-tight pr-2">
                      {t.topic_title || t.topic_name}
                    </h3>
                    <MasteryIcon score={t.mastery_score} />
                  </div>
                  <div className="progress-bar h-1.5 mb-2">
                    <div className={`progress-fill h-full ${color}`} style={{ width: `${pct}%` }} />
                  </div>
                  <div className="flex items-center justify-between text-xs text-slate-400">
                    <span className="capitalize">{t.mastery_level}</span>
                    <span className="font-semibold">{pct}%</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      ) : (
        // Primary: grouped by domain from knowledge graph
        Array.from(nodesByDomain.entries()).map(([domain, nodes]) => (
          <div key={domain} className="card">
            <div className="flex items-center justify-between mb-5">
              <div>
                <h2 className="section-title flex items-center gap-2">
                  <Zap size={18} className="text-primary-400" />
                  {domain}
                </h2>
                <p className="section-subtitle">{nodes.length} topic{nodes.length !== 1 ? 's' : ''}</p>
              </div>
              <span className="text-xs text-slate-500">
                {nodes.filter(n => (masteryByTitle.get(n.label) ?? 0) >= 0.8).length}/{nodes.length} mastered
              </span>
            </div>
            <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
              {nodes.map(node => {
                const mastery = masteryByTitle.get(node.label);
                const pct = mastery !== undefined ? Math.round(mastery * 100) : null;
                const barColor = mastery === undefined ? 'bg-slate-700' :
                  mastery >= 0.8 ? 'bg-accent-500' : mastery >= 0.5 ? 'bg-warning-500' : 'bg-danger-500';

                return (
                  <div
                    key={node.id}
                    className="p-4 bg-surface-800 rounded-xl border border-surface-700 hover:border-primary-500/50 transition-colors cursor-default"
                  >
                    <div className="flex items-start justify-between mb-3">
                      <h3 className="font-semibold text-slate-100 text-sm leading-tight pr-2">
                        {node.label}
                      </h3>
                      <MasteryIcon score={mastery} />
                    </div>

                    <div className="flex gap-2 mb-3 flex-wrap">
                      {node.difficulty_level && (
                        <span className={`badge ${difficultyBadge(node.difficulty_level)} text-[10px] capitalize`}>
                          {node.difficulty_level}
                        </span>
                      )}
                      <span className="badge badge-primary text-[10px] capitalize">
                        {(node.node_type || 'topic').toLowerCase()}
                      </span>
                    </div>

                    {pct !== null ? (
                      <>
                        <div className="progress-bar h-1.5 mb-2">
                          <div className={`progress-fill h-full ${barColor}`} style={{ width: `${pct}%` }} />
                        </div>
                        <p className="text-xs text-slate-400">
                          Mastery: <span className="font-semibold text-slate-200">{pct}%</span>
                        </p>
                      </>
                    ) : (
                      <p className="text-xs text-slate-500 italic">Not started yet</p>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        ))
      )}

      <p className="text-xs text-slate-600 text-center italic">
        Topics sourced from the knowledge graph. Mastery scores are DEMO data.
      </p>
    </div>
  );
}
