import { useParams, useNavigate } from 'react-router-dom';
import { useStudentMastery, useStudentGaps } from '@/hooks/useTeacher';
import { ArrowLeft, Loader2, ShieldAlert, BarChart3, AlertTriangle, BookOpen } from 'lucide-react';
import ExplanationPanel from '@/components/explainability/ExplanationPanel';

export default function TeacherStudentProfile() {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();

  const { data: mastery, isLoading: isLoadingMastery } = useStudentMastery(id!);
  const { data: gaps, isLoading: isLoadingGaps, error } = useStudentGaps(id!);

  if (!id) return null;

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6 animate-fade-in">
      <div className="flex items-center gap-4">
        <button onClick={() => navigate(-1)} className="p-2 hover:bg-surface-800 rounded-lg text-slate-400 transition-colors">
          <ArrowLeft size={20} />
        </button>
        <div>
          <h1 className="text-2xl font-bold text-slate-100 flex items-center gap-2">
            Student Profile
          </h1>
          <p className="text-slate-400 text-sm">Detailed learning analytics and gaps</p>
        </div>
      </div>

      {(isLoadingMastery || isLoadingGaps) ? (
        <div className="py-12 flex justify-center"><Loader2 className="animate-spin text-primary-500 w-8 h-8" /></div>
      ) : error ? (
        <div className="p-6 bg-surface-900 border border-danger-500/30 rounded-xl flex flex-col items-center justify-center h-48">
          <ShieldAlert className="text-danger-400 mb-2 w-8 h-8" />
          <p className="text-slate-300">Unable to load student profile.</p>
        </div>
      ) : (
        <div className="grid lg:grid-cols-2 gap-6">
          {/* Mastery Section */}
          <div className="card space-y-4">
            <div className="flex items-center gap-2 border-b border-surface-700 pb-3">
              <BarChart3 className="text-accent-400" />
              <h2 className="text-lg font-bold text-slate-100">Topic Mastery</h2>
            </div>
            
            {mastery?.length === 0 ? (
              <p className="text-sm text-slate-500 text-center py-4">No mastery data recorded.</p>
            ) : (
              <div className="space-y-4">
                {mastery?.map(m => (
                  <div key={m.topic_id}>
                    <div className="flex justify-between text-sm mb-1">
                      <span className="text-slate-300">{m.topic_name}</span>
                      <span className="font-medium text-slate-200">{Math.round(m.mastery_score * 100)}%</span>
                    </div>
                    <div className="h-2 bg-surface-800 rounded-full overflow-hidden border border-surface-700">
                      <div 
                        className={`h-full ${m.mastery_score >= 0.7 ? 'bg-success-500' : m.mastery_score >= 0.5 ? 'bg-warning-500' : 'bg-danger-500'}`}
                        style={{ width: `${m.mastery_score * 100}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Gaps Section */}
          <div className="card space-y-4">
            <div className="flex items-center gap-2 border-b border-surface-700 pb-3">
              <AlertTriangle className="text-warning-400" />
              <h2 className="text-lg font-bold text-slate-100">Knowledge Gaps</h2>
            </div>

            {gaps?.length === 0 ? (
               <p className="text-sm text-slate-500 text-center py-4">No active knowledge gaps detected.</p>
            ) : (
              <div className="space-y-6">
                {gaps?.filter(g => g.is_active).map(gap => (
                  <div key={gap.topic_id} className="bg-surface-800 border border-surface-700 p-4 rounded-xl">
                    <div className="flex justify-between items-start mb-2">
                      <div className="flex items-center gap-2">
                        <BookOpen size={16} className="text-slate-400" />
                        <h3 className="font-semibold text-slate-200">{gap.topic_name}</h3>
                      </div>
                      <span className={`badge text-[10px] uppercase ${gap.severity === 'high' ? 'badge-danger' : gap.severity === 'medium' ? 'badge-warning' : 'badge-primary'}`}>
                        {gap.severity}
                      </span>
                    </div>
                    
                    {/* Explainability Panel */}
                    <div className="mt-4">
                      <ExplanationPanel targetId={gap.topic_id} type="gap" />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
