/**
 * Teacher React Query hooks.
 */
import { useQuery } from '@tanstack/react-query';
import { teacherService } from '@/services/teacherService';

export function useTeacherDashboard() {
  return useQuery({
    queryKey: ['teacher-dashboard'],
    queryFn: () => teacherService.getDashboard(),
  });
}

export function useClassStudents() {
  return useQuery({
    queryKey: ['teacher-students'],
    queryFn: () => teacherService.getStudents(),
  });
}

export function useStudentProfile(studentId: string) {
  return useQuery({
    queryKey: ['teacher-student-profile', studentId],
    queryFn: () => teacherService.getStudentProfile(studentId),
    enabled: !!studentId,
  });
}

export function useStudentMastery(studentId: string) {
  return useQuery({
    queryKey: ['teacher-student-mastery', studentId],
    queryFn: () => teacherService.getStudentMastery(studentId),
    enabled: !!studentId,
  });
}

export function useStudentGaps(studentId: string) {
  return useQuery({
    queryKey: ['teacher-student-gaps', studentId],
    queryFn: () => teacherService.getStudentGaps(studentId),
    enabled: !!studentId,
  });
}
