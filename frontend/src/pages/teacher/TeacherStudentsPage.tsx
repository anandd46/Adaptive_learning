import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useClassStudents } from '@/hooks/useTeacher';
import { Users, Search, Loader2, ShieldAlert } from 'lucide-react';

export default function TeacherStudentsPage() {
  const { data: students, isLoading, error } = useClassStudents();
  const navigate = useNavigate();
  const [search, setSearch] = useState('');

  const filteredStudents = students?.filter(s => 
    (s.full_name || '').toLowerCase().includes(search.toLowerCase()) ||
    (s.email || '').toLowerCase().includes(search.toLowerCase())
  ) || [];

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6 animate-fade-in">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-slate-100 flex items-center gap-2">
            <Users className="text-primary-400" /> Student Directory
          </h1>
          <p className="text-slate-400 mt-1">View detailed analytics for each student in your class.</p>
        </div>
        
        <div className="relative w-64">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500 w-4 h-4" />
          <input 
            type="text" 
            placeholder="Search students..." 
            value={search}
            onChange={e => setSearch(e.target.value)}
            className="w-full bg-surface-900 border border-surface-700 rounded-xl pl-9 pr-4 py-2 text-sm text-slate-200 focus:outline-none focus:border-primary-500 focus:ring-1 focus:ring-primary-500"
          />
        </div>
      </div>

      <div className="card p-0 overflow-hidden">
        {isLoading ? (
          <div className="py-12 flex justify-center"><Loader2 className="animate-spin text-primary-500 w-8 h-8" /></div>
        ) : error ? (
           <div className="p-12 flex flex-col items-center justify-center text-center">
             <ShieldAlert className="text-danger-400 mb-2 w-8 h-8" />
             <p className="text-slate-300">Unable to load students.</p>
           </div>
        ) : filteredStudents.length === 0 ? (
           <div className="p-12 text-center text-slate-500">
             No students found matching your criteria.
           </div>
        ) : (
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="bg-surface-800/50 border-b border-surface-700">
                <th className="p-4 text-xs font-semibold text-slate-400 uppercase">Student</th>
                <th className="p-4 text-xs font-semibold text-slate-400 uppercase">Mastery</th>
                <th className="p-4 text-xs font-semibold text-slate-400 uppercase">Risk Status</th>
                <th className="p-4 text-xs font-semibold text-slate-400 uppercase">Topics</th>
                <th className="p-4 text-xs font-semibold text-slate-400 uppercase text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-surface-700">
              {filteredStudents.map(student => (
                <tr key={student.student_id} className="hover:bg-surface-800/50 transition-colors">
                  <td className="p-4">
                    <div className="flex items-center gap-3">
                      <div className="w-8 h-8 bg-primary-600 rounded-lg flex items-center justify-center text-xs font-bold text-white shrink-0">
                        {(student.full_name || '?')[0].toUpperCase()}
                      </div>
                      <div>
                        <span className="font-medium text-slate-200">{student.full_name}</span>
                        <p className="text-xs text-slate-500">{student.email}</p>
                      </div>
                    </div>
                  </td>
                  <td className="p-4">
                    <div className="flex items-center gap-2 max-w-[120px]">
                      <div className="progress-bar h-1.5 flex-1">
                        <div
                          className={`progress-fill h-full ${student.overall_mastery >= 0.7 ? 'bg-success-500' : student.overall_mastery >= 0.5 ? 'bg-warning-500' : 'bg-danger-500'}`}
                          style={{ width: `${student.overall_mastery * 100}%` }}
                        />
                      </div>
                      <span className="text-xs text-slate-400">{Math.round(student.overall_mastery * 100)}%</span>
                    </div>
                  </td>
                  <td className="p-4">
                    <span className={`badge capitalize text-[10px] ${
                      student.at_risk ? 'badge-danger' : 'badge-success'
                    }`}>
                      {student.at_risk ? 'At Risk' : 'On Track'}
                    </span>
                  </td>
                  <td className="p-4">
                    <div className="flex items-center gap-1.5">
                      <span className="text-sm text-slate-300">
                        {student.topics_mastered}/{student.topics_started} mastered
                      </span>
                    </div>
                  </td>
                  <td className="p-4 text-right">
                    <button 
                      onClick={() => navigate(`/teacher/students/${student.student_id}`)}
                      className="text-sm text-primary-400 hover:text-primary-300 font-medium transition-colors"
                    >
                      View Profile &rarr;
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
