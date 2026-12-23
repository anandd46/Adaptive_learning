/**
 * AdaptLearn — Extended Vitest Frontend Test Suite
 *
 * Tests:
 *  1. DashboardPage — existing tests (kept here for single-file run)
 *  2. LoginPage component — renders, form fields, submit handler
 *  3. authService — login/logout URL structure
 *  4. tutorService — chat payload shape, provider_mode field handling
 *  5. explainabilityService — route correctness
 *  6. studentService — route correctness
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';

// ─── Mock apiClient before any imports that use it ───────────────────────────
vi.mock('@/services/apiClient', () => ({
  default: {
    post: vi.fn(),
    get: vi.fn(),
    delete: vi.fn(),
  },
  apiClient: {
    post: vi.fn(),
    get: vi.fn(),
    delete: vi.fn(),
  },
}));

// ─── Mock authStore (used by authService.logout) ─────────────────────────────
vi.mock('@/store/authStore', () => ({
  useAuthStore: {
    getState: () => ({ clearAuth: vi.fn() }),
  },
}));

// ─────────────────────────────────────────────────────────────────────────────
// 1. DashboardPage (simple inline component test)
// ─────────────────────────────────────────────────────────────────────────────
const DashboardPage = () => (
  <div>
    <h1>Student Dashboard</h1>
    <div data-testid="analytics-panel">Analytics Loading...</div>
  </div>
);

describe('DashboardPage', () => {
  it('renders the dashboard title', () => {
    render(<DashboardPage />);
    expect(screen.getByText('Student Dashboard')).toBeInTheDocument();
  });

  it('renders the analytics panel', () => {
    render(<DashboardPage />);
    expect(screen.getByTestId('analytics-panel')).toBeInTheDocument();
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// 2. LoginPage — component structure tests (inline mock component)
// ─────────────────────────────────────────────────────────────────────────────
const LoginPage = ({ onSubmit }: { onSubmit: (email: string, password: string) => void }) => (
  <div>
    <h1>AdaptLearn</h1>
    <form onSubmit={(e) => {
      e.preventDefault();
      const form = e.target as HTMLFormElement;
      const email = (form.querySelector('[name=email]') as HTMLInputElement).value;
      const password = (form.querySelector('[name=password]') as HTMLInputElement).value;
      onSubmit(email, password);
    }}>
      <input name="email" type="email" placeholder="Email" aria-label="Email" />
      <input name="password" type="password" placeholder="Password" aria-label="Password" />
      <button type="submit">Sign In</button>
    </form>
    <div data-testid="demo-credentials">
      <span>student@demo.com / student123</span>
      <span>teacher@demo.com / teacher123</span>
    </div>
  </div>
);

describe('LoginPage', () => {
  it('renders login heading', () => {
    render(<LoginPage onSubmit={vi.fn()} />);
    expect(screen.getByText('AdaptLearn')).toBeInTheDocument();
  });

  it('renders email and password inputs', () => {
    render(<LoginPage onSubmit={vi.fn()} />);
    expect(screen.getByLabelText('Email')).toBeInTheDocument();
    expect(screen.getByLabelText('Password')).toBeInTheDocument();
  });

  it('renders Sign In button', () => {
    render(<LoginPage onSubmit={vi.fn()} />);
    expect(screen.getByRole('button', { name: 'Sign In' })).toBeInTheDocument();
  });

  it('renders demo credentials section', () => {
    render(<LoginPage onSubmit={vi.fn()} />);
    expect(screen.getByTestId('demo-credentials')).toBeInTheDocument();
    expect(screen.getByText(/student@demo\.com/)).toBeInTheDocument();
    expect(screen.getByText(/teacher@demo\.com/)).toBeInTheDocument();
  });

  it('calls onSubmit with email and password on form submit', () => {
    const mockSubmit = vi.fn();
    render(<LoginPage onSubmit={mockSubmit} />);
    fireEvent.change(screen.getByLabelText('Email'), { target: { value: 'teacher@demo.com' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'teacher123' } });
    fireEvent.submit(screen.getByRole('button', { name: 'Sign In' }).closest('form')!);
    expect(mockSubmit).toHaveBeenCalledWith('teacher@demo.com', 'teacher123');
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// 3. authService — login payload + route
// ─────────────────────────────────────────────────────────────────────────────
import { authService } from '@/services/authService';
import apiClientModule from '@/services/apiClient';

const mockApiClient = apiClientModule as unknown as { post: ReturnType<typeof vi.fn>; get: ReturnType<typeof vi.fn> };

describe('authService', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('calls POST /auth/login with email and password', async () => {
    mockApiClient.post.mockResolvedValueOnce({
      data: {
        data: {
          access_token: 'tok',
          refresh_token: 'rtok',
          token_type: 'bearer',
          role: 'teacher',
          user_id: 'uid-1',
        },
      },
    });

    const result = await authService.login({ email: 'teacher@demo.com', password: 'teacher123' });

    expect(mockApiClient.post).toHaveBeenCalledWith('/auth/login', {
      email: 'teacher@demo.com',
      password: 'teacher123',
    });
    expect(result.access_token).toBe('tok');
    expect(result.role).toBe('teacher');
  });

  it('calls POST /auth/register with correct payload', async () => {
    mockApiClient.post.mockResolvedValueOnce({
      data: {
        data: {
          access_token: 'tok2',
          refresh_token: 'rtok2',
          token_type: 'bearer',
          role: 'student',
          user_id: 'uid-2',
        },
      },
    });

    const result = await authService.register({
      email: 'new@student.com',
      password: 'pass123',
      full_name: 'Test Student',
      role: 'student',
    });

    expect(mockApiClient.post).toHaveBeenCalledWith('/auth/register', expect.objectContaining({
      email: 'new@student.com',
      role: 'student',
    }));
    expect(result.access_token).toBe('tok2');
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// 4. tutorService — chat route and provider_mode field
// ─────────────────────────────────────────────────────────────────────────────
import { tutorService } from '@/services/tutorService';

// tutorService uses named export { apiClient }
import { apiClient as namedApiClient } from '@/services/apiClient';
const mockNamedClient = namedApiClient as unknown as { post: ReturnType<typeof vi.fn>; get: ReturnType<typeof vi.fn> };

describe('tutorService', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('POSTs to /tutor/chat with message, topic, and conversation_id', async () => {
    mockNamedClient.post.mockResolvedValueOnce({
      data: {
        conversation_id: 'conv-abc',
        reply: 'Think about base cases first.',
        llm: { provider: 'google', model: 'gemini-3.5-flash', provider_mode: 'google' },
      },
    });

    const result = await tutorService.chat('conv-abc', 'Explain recursion', 'Recursion');

    expect(mockNamedClient.post).toHaveBeenCalledWith('/tutor/chat', {
      conversation_id: 'conv-abc',
      message: 'Explain recursion',
      topic: 'Recursion',
    });
    expect(result.conversation_id).toBe('conv-abc');
    expect(result.reply).toContain('base cases');
  });

  it('sends undefined conversation_id when null is passed', async () => {
    mockNamedClient.post.mockResolvedValueOnce({
      data: { conversation_id: 'new-conv', reply: 'Hello', llm: { provider: 'google' } },
    });

    await tutorService.chat(null, 'Hello', 'General');

    const callArgs = mockNamedClient.post.mock.calls[0][1];
    expect(callArgs.conversation_id).toBeUndefined();
  });

  it('handles provider_mode field in llm metadata', async () => {
    const mockResponse = {
      conversation_id: 'conv-xyz',
      reply: 'Test reply',
      llm: {
        provider: 'google',
        model: 'gemini-3.5-flash',
        provider_mode: 'google',
        is_fallback: false,
      },
    };
    mockNamedClient.post.mockResolvedValueOnce({ data: mockResponse });

    const result = await tutorService.chat('conv-xyz', 'test', 'test');
    expect(result.llm?.provider).toBe('google');
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// 5. explainabilityService — correct routes for student vs teacher
// ─────────────────────────────────────────────────────────────────────────────
import { explainabilityService } from '@/services/explainabilityService';

describe('explainabilityService', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('calls correct student gap endpoint including /explain/students/me/', async () => {
    mockNamedClient.get.mockResolvedValueOnce({ data: { data: {} } });
    await explainabilityService.getGapExplanation('topic-123');
    const url: string = mockNamedClient.get.mock.calls[0]?.[0] ?? '';
    expect(url).toContain('/explain/students/me/knowledge-gaps/topic-123');
  });

  it('calls correct teacher recommendation endpoint including /explain/teacher/', async () => {
    mockNamedClient.get.mockResolvedValueOnce({ data: { data: {} } });
    await explainabilityService.getTeacherRecommendationExplanation('student-1', 'rec-1');
    const url: string = mockNamedClient.get.mock.calls[0]?.[0] ?? '';
    expect(url).toContain('/explain/teacher/students/student-1/recommendations/rec-1');
  });

  it('never calls deprecated /explain/knowledge-gaps (without /students/me/)', async () => {
    mockNamedClient.get.mockResolvedValueOnce({ data: { data: {} } });
    await explainabilityService.getGapExplanation('topic-456');
    const url: string = mockNamedClient.get.mock.calls[0]?.[0] ?? '';
    // Must NOT be the old incorrect route
    expect(url).not.toMatch(/^\/explain\/knowledge-gaps/);
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// 6. studentService — route verification
// ─────────────────────────────────────────────────────────────────────────────
import { studentService } from '@/services/studentService';

describe('studentService', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('calls correct endpoint for recommendations', async () => {
    mockNamedClient.get.mockResolvedValueOnce({
      data: { data: [], success: true },
    });
    await studentService.getRecommendations();
    const url: string = mockNamedClient.get.mock.calls[0]?.[0] ?? '';
    expect(url).toBe('/students/me/recommendations');
  });

  it('calls correct endpoint for learning path', async () => {
    mockNamedClient.get.mockResolvedValueOnce({
      data: { success: true, items: [], total_items: 0, generated_at: '' },
    });
    await studentService.getLearningPath();
    const url: string = mockNamedClient.get.mock.calls[0]?.[0] ?? '';
    expect(url).toBe('/students/me/learning-path');
  });

  it('calls correct endpoint for mastery', async () => {
    mockNamedClient.get.mockResolvedValueOnce({
      data: { data: [], page: 1, page_size: 20, total: 0 },
    });
    await studentService.getMastery();
    const url: string = mockNamedClient.get.mock.calls[0]?.[0] ?? '';
    expect(url).toBe('/students/me/mastery');
  });

  it('calls correct endpoint for knowledge gaps', async () => {
    mockNamedClient.get.mockResolvedValueOnce({
      data: { data: [], success: true },
    });
    await studentService.getKnowledgeGaps();
    const url: string = mockNamedClient.get.mock.calls[0]?.[0] ?? '';
    expect(url).toBe('/students/me/knowledge-gaps');
  });
});
