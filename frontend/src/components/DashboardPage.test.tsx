import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';

// A mock dashboard page for testing
const DashboardPage = () => {
    return (
        <div>
            <h1>Student Dashboard</h1>
            <div data-testid="analytics-panel">Analytics Loading...</div>
        </div>
    );
};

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
