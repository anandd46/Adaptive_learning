import React from 'react';

// Protected Research Admin Dashboard Component
// Designed strictly for users with the 'admin' or 'research_admin' role.

export const ResearchAdminDashboard: React.FC = () => {
    return (
        <div className="p-8">
            <h1 className="text-2xl font-bold mb-4">Research Operations Dashboard</h1>
            <p className="text-gray-600 mb-8">
                Welcome to the Phase 14 Research Operations layer. This interface manages studies, participants, consent, and datasets.
            </p>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
                
                {/* Study Management */}
                <div className="border p-4 rounded shadow-sm bg-white">
                    <h2 className="text-lg font-semibold mb-2">Study Management</h2>
                    <ul className="list-disc pl-5 text-sm text-gray-700">
                        <li>Status: Pilot Ready</li>
                        <li>Active Studies: 0</li>
                        <li>Pending Approval: 1</li>
                    </ul>
                </div>

                {/* Participant Management */}
                <div className="border p-4 rounded shadow-sm bg-white">
                    <h2 className="text-lg font-semibold mb-2">Participants</h2>
                    <ul className="list-disc pl-5 text-sm text-gray-700">
                        <li>Consented: 0</li>
                        <li>Withdrawn: 0</li>
                        <li>Completed: 0</li>
                    </ul>
                    <p className="text-xs text-blue-600 mt-2">Displaying pseudonymous IDs only.</p>
                </div>

                {/* Data Quality & Export */}
                <div className="border p-4 rounded shadow-sm bg-white">
                    <h2 className="text-lg font-semibold mb-2">Data Export & Quality</h2>
                    <ul className="list-disc pl-5 text-sm text-gray-700">
                        <li>Dataset Version: SYNTHETIC</li>
                        <li>Validation Status: Passing</li>
                        <li>Orphan Records: 0</li>
                    </ul>
                </div>

                {/* UAT & Incident Log */}
                <div className="border p-4 rounded shadow-sm bg-white">
                    <h2 className="text-lg font-semibold mb-2">UAT & Incident Log</h2>
                    <ul className="list-disc pl-5 text-sm text-gray-700">
                        <li>Open UAT Defects: 0</li>
                        <li>System Incidents: 0</li>
                        <li>Data Anomalies: 0</li>
                    </ul>
                </div>

            </div>

            <div className="mt-8 p-4 bg-yellow-50 border border-yellow-200 rounded">
                <h3 className="text-yellow-800 font-bold">Research Integrity Notice</h3>
                <p className="text-yellow-700 text-sm">
                    No real-world pilot data is currently available. All displayed metrics reflect an empty or synthetic state. Do not export data for publication until an approved pilot has commenced.
                </p>
            </div>
        </div>
    );
};
