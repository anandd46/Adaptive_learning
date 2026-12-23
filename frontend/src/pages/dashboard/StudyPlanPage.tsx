/**
 * StudyPlanPage — renders the adaptive study plan.
 * 
 * Backend StudyPlanDbResponse shape (GET /students/me/study-plan):
 *   { id, student_id, plan_date, plan_type, total_minutes, status, items: [
 *     {id, order_index, topic_id, activity_type, duration_minutes, reason, completed}
 *   ]}
 * Returns 404 when no active plan — handled as null by studentService.
 */
import { useStudyPlan, useGenerateStudyPlan, useUpdateStudyPlanItem } from '@/hooks/useStudent';
import {
  Loader2, Calendar, CheckCircle, Circle, Play,
  AlertTriangle, RefreshCw, Clock, BookOpen, Tv
} from 'lucide-react';

function activityIcon(type: string) {
  switch (type) {
    case 'practice':     return '✏️';
    case 'quiz':         return '🎯';
    case 'study':        return '📖';
    case 'review':       return '🔄';
    case 'video':        return '📺';
    default:             return '📚';
  }
}

export default function StudyPlanPage() {
  const { data: plan, isLoading, error, refetch } = useStudyPlan();
  const generateMutation = useGenerateStudyPlan();
  const updateItemMutation = useUpdateStudyPlanItem();

  const handleGenerate = async () => {
    await generateMutation.mutateAsync();
  };

  const handleToggleItem = async (itemId: string, currentCompleted: boolean) => {
    await updateItemMutation.mutateAsync({ itemId, completed: !currentCompleted });
  };

  if (isLoading || generateMutation.isPending) {
    return (
      <div className="p-6 max-w-4xl mx-auto flex flex-col items-center justify-center h-64 gap-4">
        <Loader2 className="animate-spin text-primary-500 w-10 h-10" />
        <p className="text-slate-400 text-sm">
          {generateMutation.isPending ? 'Generating your study plan…' : 'Loading your study plan…'}
        </p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-6 max-w-4xl mx-auto text-center mt-12 card border-danger-500/30">
        <AlertTriangle className="text-danger-400 w-12 h-12 mx-auto mb-4" />
        <h2 className="text-xl font-bold text-slate-100">Unable to load Study Plan</h2>
        <p className="text-slate-400 mt-2">There was an error connecting to the adaptive engine.</p>
        <button onClick={() => refetch()} className="btn-primary mt-4 px-6">
          Retry
        </button>
      </div>
    );
  }

  // No active plan (404 → null)
  if (!plan) {
    return (
      <div className="p-6 max-w-4xl mx-auto animate-fade-in">
        <div className="flex items-center justify-between mb-8">
          <div>
            <h1 className="text-2xl font-bold text-slate-100 flex items-center gap-2">
              <Calendar className="text-primary-400" /> My Study Plan
            </h1>
            <p className="text-slate-400 mt-1">Your adaptive schedule for today.</p>
          </div>
        </div>
        <div className="text-center py-16 card border-dashed border-slate-700">
          <BookOpen className="text-slate-600 w-16 h-16 mx-auto mb-4" />
          <h3 className="text-lg font-semibold text-slate-300 mb-2">No Active Study Plan</h3>
          <p className="text-slate-500 text-sm mb-6">
            Generate a personalized study plan based on your current knowledge gaps and recommendations.
          </p>
          <button
            onClick={handleGenerate}
            disabled={generateMutation.isPending}
            className="btn-primary px-8 py-2.5 flex items-center gap-2 mx-auto"
          >
            <RefreshCw size={14} className={generateMutation.isPending ? 'animate-spin' : ''} />
            Generate Study Plan
          </button>
        </div>
      </div>
    );
  }

  const completedCount = plan.items.filter(i => i.completed).length;
  const totalCount = plan.items.length;
  const completionPct = totalCount > 0 ? Math.round(completedCount / totalCount * 100) : 0;

  return (
    <div className="p-6 max-w-4xl mx-auto space-y-8 animate-fade-in">
      {/* Header */}
      <div className="flex items-start justify-between">
        <div>
          <h1 className="text-2xl font-bold text-slate-100 flex items-center gap-2">
            <Calendar className="text-primary-400" /> My Study Plan
          </h1>
          <p className="text-slate-400 mt-1">
            {plan.plan_date} · {plan.plan_type} plan · {plan.total_minutes} min
          </p>
        </div>
        <button
          onClick={handleGenerate}
          disabled={generateMutation.isPending}
          className="btn-secondary flex items-center gap-2 text-sm py-2 px-4"
        >
          <RefreshCw size={14} className={generateMutation.isPending ? 'animate-spin' : ''} />
          Regenerate
        </button>
      </div>

      {/* Progress bar */}
      {totalCount > 0 && (
        <div className="card">
          <div className="flex justify-between items-center mb-2">
            <span className="text-sm font-medium text-slate-300">
              Today's Progress
            </span>
            <span className="text-sm font-bold text-accent-400">
              {completedCount}/{totalCount} tasks · {completionPct}%
            </span>
          </div>
          <div className="progress-bar h-2">
            <div
              className="progress-fill h-full bg-accent-500 transition-all duration-500"
              style={{ width: `${completionPct}%` }}
            />
          </div>
        </div>
      )}

      {/* Task list */}
      <div className="space-y-4">
        {totalCount === 0 ? (
          <div className="text-center py-12 text-slate-500 text-sm border border-dashed border-slate-700 rounded-xl">
            No tasks scheduled. Try regenerating your study plan.
          </div>
        ) : (
          plan.items
            .sort((a, b) => a.order_index - b.order_index)
            .map((item) => {
              const isCompleted = item.completed;
              const isUpdating = updateItemMutation.isPending;

              return (
                <div
                  key={item.id}
                  className={`card transition-all ${
                    isCompleted
                      ? 'opacity-60 bg-surface-900 border-surface-800'
                      : 'hover:border-primary-500/50'
                  }`}
                >
                  <div className="flex items-start gap-4">
                    {/* Complete toggle */}
                    <button
                      onClick={() => handleToggleItem(item.id, isCompleted)}
                      disabled={isUpdating}
                      className="mt-1 shrink-0 transition-colors hover:scale-110"
                    >
                      {isCompleted ? (
                        <CheckCircle className="text-success-500 w-6 h-6" />
                      ) : (
                        <Circle className="text-slate-600 hover:text-primary-400 w-6 h-6" />
                      )}
                    </button>

                    {/* Content */}
                    <div className="flex-1 min-w-0">
                      <div className="flex justify-between items-start gap-4">
                        <div>
                          <div className="flex items-center gap-2 mb-1 flex-wrap">
                            <span className="text-lg">{activityIcon(item.activity_type)}</span>
                            <span className="text-xs text-slate-500 uppercase tracking-wider">
                              {item.activity_type.replace(/_/g, ' ')}
                            </span>
                          </div>
                          <h3 className={`text-base font-bold ${
                            isCompleted ? 'text-slate-400 line-through' : 'text-slate-100'
                          }`}>
                            {item.topic_title || `Topic ${item.topic_id?.slice(0, 8) || 'Unknown'}`}
                          </h3>
                          {item.reason && (
                            <p className="text-xs text-slate-500 mt-1">{item.reason}</p>
                          )}
                        </div>

                        <div className="text-right shrink-0">
                          <div className="flex items-center gap-1.5 text-slate-400 text-sm">
                            <Clock size={13} />
                            <span>{item.duration_minutes} min</span>
                          </div>
                          <div className="mt-2 flex items-center gap-1.5 justify-end">
                            <a
                              href={`https://www.youtube.com/results?search_query=${encodeURIComponent((item.topic_title || 'Computer Science') + ' tutorial course')}`}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="btn-secondary py-1 px-2.5 text-xs flex items-center gap-1 text-slate-300 hover:text-primary-300"
                              title={`Watch video tutorial for ${item.topic_title || 'this topic'}`}
                            >
                              <Tv size={12} /> Video
                            </a>
                            {!isCompleted && (
                              <button className="btn-primary py-1 px-3 text-xs flex items-center gap-1">
                                <Play size={11} /> Start
                              </button>
                            )}
                          </div>
                        </div>
                      </div>

                      {item.completed_at && (
                        <p className="text-xs text-success-500 mt-2">
                          ✓ Completed {new Date(item.completed_at).toLocaleTimeString()}
                        </p>
                      )}
                    </div>
                  </div>
                </div>
              );
            })
        )}
      </div>

      <p className="text-xs text-slate-600 text-center italic">
        Study plan generated by the adaptive engine based on your current knowledge profile.
        Marked as DEMO data — not for research conclusions.
      </p>
    </div>
  );
}
