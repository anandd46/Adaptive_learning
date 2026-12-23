/**
 * Teacher Dashboard — class overview with at-risk students,
 * knowledge gaps, and engagement trends.
 *
 * Backend TeacherDashboardResponse fields:
 *   total_students, active_students_7d, average_class_mastery,
 *   at_risk_count, topics_with_most_gaps, class_accuracy_by_topic
 *
 * Backend StudentMasterySummary fields:
 *   student_id, full_name, email, overall_mastery, engagement_score,
 *   topics_started, topics_mastered, current_streak_days, at_risk (bool)
 */
import { Users, AlertTriangle, BarChart3, Loader2, Activity } from 'lucide-react'
import { useClassStudents, useTeacherDashboard } from '@/hooks/useTeacher'
import { StudentListItem } from '@/services/teacherService'
import { Link } from 'react-router-dom'

function MasteryBar({ value }: { value: number }) {
  const pct = Math.round(value * 100);
  const color = value >= 0.7 ? 'bg-success-500' : value >= 0.5 ? 'bg-warning-500' : 'bg-danger-500';
  return (
    <div className="flex items-center gap-2">
      <div className="progress-bar h-1.5 flex-1">
        <div className={`progress-fill h-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs text-slate-400 w-9 text-right">{pct}%</span>
    </div>
  );
}

export default function TeacherDashboardPage() {
  const { data: dashboard, isLoading: isDashLoading } = useTeacherDashboard()
  const { data: students, isLoading: isStudLoading } = useClassStudents()

  const isLoading = isDashLoading || isStudLoading
  // at_risk is a boolean field from backend StudentMasterySummary
  const atRiskCount = students?.filter((s: StudentListItem) => s.at_risk).length ?? 0

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6 animate-fade-in">
      <div>
        <h1 className="text-2xl font-bold text-slate-100">Teacher Dashboard</h1>
        <p className="text-slate-400 mt-1">Class overview and student analytics</p>
      </div>

      {/* Stat Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="card flex items-center gap-4">
          <div className="w-12 h-12 rounded-xl bg-primary-500/20 flex items-center justify-center text-primary-400 shrink-0">
            <Users size={22} />
          </div>
          <div>
            <p className="text-xs text-slate-400">Total Students</p>
            <div className="text-xl font-bold text-slate-100">
              {isLoading ? <Loader2 className="animate-spin w-5 h-5 text-slate-400" /> : (dashboard?.total_students ?? students?.length ?? 0)}
            </div>
          </div>
        </div>

        <div className="card flex items-center gap-4">
          <div className="w-12 h-12 rounded-xl bg-danger-500/20 flex items-center justify-center text-danger-400 shrink-0">
            <AlertTriangle size={22} />
          </div>
          <div>
            <p className="text-xs text-slate-400">At-Risk Students</p>
            <div className="text-xl font-bold text-danger-400">
              {isLoading ? <Loader2 className="animate-spin w-5 h-5 text-danger-400" /> : (dashboard?.at_risk_count ?? atRiskCount)}
            </div>
          </div>
        </div>

        <div className="card flex items-center gap-4">
          <div className="w-12 h-12 rounded-xl bg-accent-500/20 flex items-center justify-center text-accent-400 shrink-0">
            <BarChart3 size={22} />
          </div>
          <div>
            <p className="text-xs text-slate-400">Avg. Mastery</p>
            <div className="text-xl font-bold text-slate-100">
              {isLoading
                ? <Loader2 className="animate-spin w-5 h-5 text-slate-400" />
                : `${Math.round((dashboard?.average_class_mastery ?? 0) * 100)}%`}
            </div>
          </div>
        </div>

        <div className="card flex items-center gap-4">
          <div className="w-12 h-12 rounded-xl bg-success-500/20 flex items-center justify-center text-success-400 shrink-0">
            <Activity size={22} />
          </div>
          <div>
            <p className="text-xs text-slate-400">Active (7d)</p>
            <div className="text-xl font-bold text-slate-100">
              {isLoading ? <Loader2 className="animate-spin w-5 h-5 text-slate-400" /> : (dashboard?.active_students_7d ?? 0)}
            </div>
          </div>
        </div>
      </div>

      <div className="grid lg:grid-cols-2 gap-6">
        {/* Student List */}
        <div className="card">
          <div className="flex items-center justify-between mb-4">
            <h2 className="section-title">Students Overview</h2>
            <Link to="/teacher/students" className="text-xs text-primary-400 hover:text-primary-300">
              View all →
            </Link>
          </div>
          <div className="space-y-3">
            {isStudLoading ? (
              <div className="py-8 flex justify-center"><Loader2 className="animate-spin text-primary-500" /></div>
            ) : !students || students.length === 0 ? (
              <div className="py-8 text-center text-slate-500 text-sm">No students available.</div>
            ) : (
              students.slice(0, 8).map((s: StudentListItem) => (
                <Link
                  key={s.student_id}
                  to={`/teacher/students/${s.student_id}`}
                  className="flex items-center gap-3 p-3 bg-surface-800 rounded-xl cursor-pointer hover:bg-surface-700 transition-colors block"
                >
                  <div className="w-8 h-8 bg-primary-600 rounded-lg flex items-center justify-center text-xs font-bold text-white shrink-0">
                    {(s.full_name || '?')[0].toUpperCase()}
                  </div>
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium text-slate-200 truncate">{s.full_name}</p>
                    <MasteryBar value={s.overall_mastery} />
                  </div>
                  <div className="text-right shrink-0">
                    <span className={`badge text-xs ${s.at_risk ? 'badge-danger' : 'badge-success'}`}>
                      {s.at_risk ? 'At Risk' : 'On Track'}
                    </span>
                    <p className="text-xs text-slate-500 mt-1">
                      {s.topics_mastered}/{s.topics_started} topics
                    </p>
                  </div>
                </Link>
              ))
            )}
          </div>
        </div>

        {/* Topics with Most Gaps */}
        <div className="card">
          <h2 className="section-title mb-4">Topics Needing Attention</h2>
          {isDashLoading ? (
            <div className="py-8 flex justify-center"><Loader2 className="animate-spin text-primary-500" /></div>
          ) : !dashboard?.topics_with_most_gaps?.length ? (
            <div className="py-12 text-center text-slate-500 text-sm border border-dashed border-slate-700 rounded-xl">
              No knowledge gap data available yet.
            </div>
          ) : (
            <div className="space-y-3">
              {dashboard.topics_with_most_gaps.slice(0, 8).map((t, i) => (
                <div key={t.topic_id || i} className="flex items-center justify-between p-2 bg-surface-800 rounded-lg">
                  <span className="text-sm text-slate-300 truncate flex-1">{t.topic_title}</span>
                  <span className="badge badge-danger text-xs ml-2">{t.gap_count} gaps</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Class Accuracy by Topic */}
      {dashboard?.class_accuracy_by_topic?.length ? (
        <div className="card">
          <h2 className="section-title mb-4">Class Accuracy by Topic</h2>
          <div className="space-y-2">
            {dashboard.class_accuracy_by_topic.slice(0, 10).map((t, i) => (
              <div key={t.topic_id || i} className="flex items-center gap-3">
                <span className="text-xs text-slate-400 w-44 truncate">{t.title || t.topic_title || 'Unknown'}</span>
                <div className="flex-1 progress-bar h-2">
                  <div
                    className={`progress-fill h-full ${t.avg_accuracy >= 0.7 ? 'bg-success-500' : t.avg_accuracy >= 0.5 ? 'bg-warning-500' : 'bg-danger-500'}`}
                    style={{ width: `${t.avg_accuracy * 100}%` }}
                  />
                </div>
                <span className="text-xs text-slate-400 w-10 text-right">
                  {Math.round(t.avg_accuracy * 100)}%
                </span>
              </div>
            ))}
          </div>
        </div>
      ) : null}
    </div>
  )
}
