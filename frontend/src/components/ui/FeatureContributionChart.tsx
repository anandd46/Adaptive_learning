import { FeatureContribution } from '@/types/api';

interface Props {
  features: FeatureContribution[];
}

export default function FeatureContributionChart({ features }: Props) {
  if (!features || features.length === 0) return null;

  const maxAbsValue = Math.max(...features.map(f => Math.abs(f.contribution_value)));

  return (
    <div className="space-y-3">
      {features.map((f, i) => {
        const isPositive = f.contribution_value >= 0;
        const widthPercent = (Math.abs(f.contribution_value) / maxAbsValue) * 100;
        
        return (
          <div key={i} className="flex flex-col text-sm">
            <div className="flex justify-between mb-1">
              <span className="text-slate-300">{f.feature_name}</span>
              <span className={isPositive ? 'text-success-400' : 'text-danger-400'}>
                {isPositive ? '+' : ''}{f.contribution_value.toFixed(3)}
              </span>
            </div>
            <div className="flex items-center h-4 bg-surface-800 rounded-full overflow-hidden">
              <div className="flex-1 border-r border-slate-700/50 flex justify-end h-full">
                {!isPositive && (
                  <div 
                    className="bg-danger-500 h-full rounded-l-full" 
                    style={{ width: `${widthPercent}%` }} 
                  />
                )}
              </div>
              <div className="flex-1 flex justify-start h-full">
                {isPositive && (
                  <div 
                    className="bg-success-500 h-full rounded-r-full" 
                    style={{ width: `${widthPercent}%` }} 
                  />
                )}
              </div>
            </div>
            {f.description && <p className="text-xs text-slate-500 mt-1">{f.description}</p>}
          </div>
        );
      })}
      <div className="flex justify-between text-xs text-slate-500 mt-2 border-t border-slate-800 pt-2">
        <span>Decreased Priority</span>
        <span>Increased Priority</span>
      </div>
    </div>
  );
}
