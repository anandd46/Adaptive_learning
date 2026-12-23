/**
 * Student Dashboard — main hub showing mastery, today's plan,
 * recommendations, and progress.
 */
import { BarChart3, Target, Brain, Calendar, TrendingUp, Star, AlertTriangle, BookOpen, Loader2 } from 'lucide-react'
import { useAuthStore } from '@/store/authStore'
import { useMastery, useKnowledgeGaps, useStudyPlan, useRecommendations } from '@/hooks/useStudent'

// ─── Utility helpers ──────────────────────────────────────────────────────────
function getMasteryColor(mastery: number): string {
  if (mastery >= 0.8) return 'bg-accent-500'
  if (mastery >= 0.5) return 'bg-warning-500'
  return 'bg-danger-500'
}

function getMasteryTextColor(mastery: number): string {
  if (mastery >= 0.8) return 'mastery-strong'
  if (mastery >= 0.5) return 'mastery-moderate'
  return 'mastery-weak'
}

function getActivityIcon(type: string) {
  switch (type.toLowerCase()) {
    case 'concept': return '📖'
    case 'practice': return '✏️'
    case 'quiz': return '🎯'
    default: return '📚'
  }
}

// ─── Sub-components ───────────────────────────────────────────────────────────
function StatCard({ icon, label, value, sub }: { icon: React.ReactNode; label: string; value: string | React.ReactNode; sub?: string }) {
  return (
    <div className="card flex items-center gap-4">
      <div className="w-12 h-12 rounded-xl bg-primary-500/20 flex items-center justify-center text-primary-400 shrink-0">
        {icon}
      </div>
      <div>
        <p className="text-xs text-slate-400 mb-0.5">{label}</p>
        <div className="text-xl font-bold text-slate-100">{value}</div>
        {sub && <p className="text-xs text-slate-500 mt-0.5">{sub}</p>}
      </div>
    </div>
  )
}

// ─── Main Dashboard ───────────────────────────────────────────────────────────
export default function DashboardPage() {
  useAuthStore()
  
  const { data: masteryData, isLoading: isLoadingMastery } = useMastery()
  const { data: gapsData, isLoading: isLoadingGaps } = useKnowledgeGaps()
  const { data: recommendationsData, isLoading: isLoadingRecs } = useRecommendations()
  const { data: planData, isLoading: isLoadingPlan } = useStudyPlan()

  const overallMastery = masteryData?.length 
    ? masteryData.reduce((sum, t) => sum + t.mastery_score, 0) / masteryData.length 
    : 0

  const activeGaps = gapsData?.filter(g => g.is_active) || []

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6 animate-fade-in">
      {/* ─── Header ─────────────────────────────────────────── */}
      <div className="flex items-start justify-between">
        <div>
          <h1 className="text-2xl font-bold text-slate-100">
            Good {new Date().getHours() < 12 ? 'morning' : 'afternoon'} 👋
          </h1>
          <p className="text-slate-400 mt-1">
            Here's your personalized learning overview.
          </p>
        </div>
        <div className="text-right">
          <p className="text-xs text-slate-500">Today</p>
          <p className="text-sm text-slate-300">{new Date().toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric' })}</p>
        </div>
      </div>

      {/* ─── Stat Cards ─────────────────────────────────────── */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          icon={<BarChart3 size={22} />}
          label="Overall Mastery"
          value={isLoadingMastery ? <Loader2 className="animate-spin w-5 h-5 text-slate-400" /> : `${Math.round(overallMastery * 100)}%`}
          sub={masteryData ? `Across ${masteryData.length} topics` : 'No data'}
        />
        <StatCard
          icon={<AlertTriangle size={22} />}
          label="Active Gaps"
          value={isLoadingGaps ? <Loader2 className="animate-spin w-5 h-5 text-slate-400" /> : activeGaps.length.toString()}
          sub={activeGaps.length > 0 ? "Needs attention" : "All good"}
        />
        <StatCard
          icon={<TrendingUp size={22} />}
          label="Recommendations"
          value={isLoadingRecs ? <Loader2 className="animate-spin w-5 h-5 text-slate-400" /> : (recommendationsData?.length || 0).toString()}
          sub="Ready to learn"
        />
        <StatCard
          icon={<Star size={22} />}
          label="Tasks Today"
          value={isLoadingPlan ? <Loader2 className="animate-spin w-5 h-5 text-slate-400" /> : (planData?.items?.length || 0).toString()}
          sub="In your study plan"
        />
      </div>

      <div className="grid lg:grid-cols-3 gap-6">
        {/* ─── Topic Mastery ──────────────────────────────── */}
        <div className="lg:col-span-2 card">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="section-title">Topic Mastery</h2>
              <p className="section-subtitle">Your current mastery per topic</p>
            </div>
            <BookOpen size={20} className="text-slate-500" />
          </div>
          <div className="space-y-3">
            {isLoadingMastery ? (
              <div className="py-8 flex justify-center"><Loader2 className="animate-spin text-primary-500" /></div>
            ) : !masteryData || masteryData.length === 0 ? (
              <div className="py-8 text-center text-slate-500 text-sm">No learning activity available yet.</div>
            ) : (
              masteryData.map((topic) => (
                <div key={topic.topic_id}>
                  <div className="flex justify-between items-center mb-1">
                    <span className="text-sm text-slate-300">{topic.topic_title || topic.topic_name}</span>
                    <span className={`text-sm font-semibold ${getMasteryTextColor(topic.mastery_score)}`}>
                      {Math.round(topic.mastery_score * 100)}%
                    </span>
                  </div>
                  <div className="progress-bar h-2">
                    <div
                      className={`progress-fill h-full ${getMasteryColor(topic.mastery_score)}`}
                      style={{ width: `${topic.mastery_score * 100}%` }}
                    />
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        {/* ─── Today's Study Plan ─────────────────────────── */}
        <div className="card">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="section-title">Today's Plan</h2>
              <p className="section-subtitle">{planData?.items?.length || 0} activities</p>
            </div>
            <Calendar size={20} className="text-slate-500" />
          </div>
          <div className="space-y-3">
              {isLoadingPlan ? (
                 <div className="py-8 flex justify-center"><Loader2 className="animate-spin text-primary-500" /></div>
            ) : !planData || !planData.items?.length ? (
               <div className="py-8 text-center text-slate-500 text-sm">No study plan generated.</div>
            ) : (
              planData.items.map((item) => (
                <div key={item.id} className="flex items-start gap-3 p-3 bg-surface-800 rounded-xl">
                  <span className="text-xl">{getActivityIcon(item.activity_type)}</span>
                  <div className="min-w-0 flex-1">
                    <p className="text-sm font-medium text-slate-200 truncate">
                      {item.topic_title || item.topic_id?.toString().slice(0,8) || 'Activity'}
                    </p>
                    <p className="text-xs text-slate-500 mt-0.5 capitalize">{item.activity_type} • {item.duration_minutes} min</p>
                  </div>
                </div>
              ))
            )}
          </div>
          {planData && planData.items && planData.items.length > 0 && (
             <button className="btn-primary w-full mt-4 flex items-center justify-center gap-2 text-sm py-2.5">
               <Target size={16} />
               Start Learning
             </button>
          )}
        </div>
      </div>

      {/* ─── Personalized Recommendations ──────────────────── */}
      <div>
        <div className="flex items-center justify-between mb-4">
          <div>
            <h2 className="section-title">What should I learn next?</h2>
            <p className="section-subtitle">Personalized recommendations based on your gaps</p>
          </div>
          <Brain size={20} className="text-slate-500" />
        </div>
        <div className="grid sm:grid-cols-2 gap-4">
          {isLoadingRecs ? (
            <div className="col-span-2 py-12 flex justify-center"><Loader2 className="animate-spin text-primary-500" /></div>
          ) : !recommendationsData || recommendationsData.length === 0 ? (
            <div className="col-span-2 card text-center py-12 text-slate-500 text-sm">No recommendations available yet.</div>
          ) : (
            recommendationsData.map((rec, index) => (
              <div key={rec.id} className="card-hover group">
                <div className="flex items-start justify-between mb-3">
                  <div>
                    <span className="badge badge-danger text-xs mb-2">Priority #{index + 1}</span>
                    <h3 className="font-semibold text-slate-100">
                      {rec.topic_title || rec.context_snapshot?.topic_title || 'Topic'}
                    </h3>
                  </div>
                  <div className="text-right">
                    <p className="text-xs text-slate-500 mb-1">Score</p>
                    <p className="text-lg font-bold text-accent-400">{Math.round((rec.score ?? rec.recommendation_score ?? 0) * 100)}%</p>
                  </div>
                </div>

                {/* WHY recommendation */}
                <div className="p-3 bg-primary-500/10 rounded-xl border border-primary-500/20 mb-3">
                  <p className="text-xs font-medium text-primary-300 mb-1">Why recommended?</p>
                  <p className="text-xs text-slate-400">{rec.context_snapshot?.rationale || `Priority ${rec.priority ?? ''}: Improve your mastery of this topic to unlock advanced concepts.`}</p>
                </div>

                <div className="flex items-center justify-between">
                  <span className="badge badge-warning text-xs capitalize">{rec.recommendation_type?.replace(/_/g, ' ') || 'recommended'}</span>
                  <button className="text-xs text-primary-400 hover:text-primary-300 font-medium transition-colors group-hover:underline">
                    Start → 
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  )
}
