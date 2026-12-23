import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { knowledgeGraphService } from '@/services/knowledgeGraphService';
import GraphViewer from '@/components/knowledge_graph/GraphViewer';
import { Loader2, ShieldAlert, GitBranch } from 'lucide-react';

export default function KnowledgeGraphPage() {
  const { data: graphData, isLoading, error } = useQuery({
    queryKey: ['knowledge-graph'],
    queryFn: () => knowledgeGraphService.getGraph(),
  });

  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);

  // Backend uses 'label' field for node display name
  const selectedNode = graphData?.nodes.find(n => n.id === selectedNodeId);
  const nodeLabel = selectedNode ? (selectedNode.label || selectedNode.name || 'Unknown') : '';

  const connectedEdges = graphData?.edges.filter(e =>
    (e.source_node_id || e.source_id) === selectedNodeId ||
    (e.target_node_id || e.target_id) === selectedNodeId
  ) || [];

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6 animate-fade-in flex flex-col h-[calc(100vh-80px)]">
      <div>
        <h1 className="text-2xl font-bold text-slate-100">Knowledge Graph</h1>
        <p className="text-slate-400 mt-1">
          Explore concepts and their relationships.
          {graphData && (
            <span className="ml-2 text-slate-500 text-sm">
              ({graphData.total_nodes ?? graphData.nodes?.length ?? 0} nodes,{' '}
              {graphData.total_edges ?? graphData.edges?.length ?? 0} edges)
            </span>
          )}
        </p>
      </div>

      <div className="flex-1 flex gap-6 min-h-0">
        {/* Graph Viewer */}
        <div className="flex-1 card p-0 overflow-hidden flex flex-col relative">
          {isLoading ? (
            <div className="absolute inset-0 flex items-center justify-center bg-surface-800/50 z-10">
              <Loader2 className="animate-spin text-primary-500 w-8 h-8" />
            </div>
          ) : error || !graphData ? (
            <div className="absolute inset-0 flex flex-col items-center justify-center text-center p-6">
              <ShieldAlert className="text-danger-400 mb-2 w-12 h-12" />
              <p className="text-slate-300 text-lg">Unable to load graph.</p>
              <p className="text-slate-500 text-sm mt-2">Make sure the Knowledge Graph is seeded.</p>
            </div>
          ) : graphData.nodes?.length === 0 ? (
            <div className="absolute inset-0 flex flex-col items-center justify-center text-center p-6">
              <GitBranch className="text-slate-500 mb-2 w-12 h-12" />
              <p className="text-slate-300 text-lg">No concepts in the graph yet.</p>
              <p className="text-slate-500 text-sm mt-2">Add topics or run the seed script to populate the graph.</p>
            </div>
          ) : (
            <GraphViewer
              graphData={graphData}
              onNodeClick={(id) => setSelectedNodeId(id)}
            />
          )}
        </div>

        {/* Detail Panel */}
        <div className="w-80 card overflow-y-auto flex-shrink-0">
          <h2 className="section-title mb-4">Concept Details</h2>
          {!selectedNodeId ? (
            <div className="text-center py-12 text-slate-500 text-sm border border-dashed border-slate-700 rounded-xl">
              Select a node in the graph to view details.
            </div>
          ) : selectedNode ? (
            <div className="space-y-4">
              <div>
                <h3 className="font-bold text-slate-100 text-lg">{nodeLabel}</h3>
                <div className="flex gap-2 mt-2 flex-wrap">
                  <span className="badge badge-primary text-xs capitalize">{selectedNode.node_type}</span>
                  {selectedNode.difficulty_level && (
                    <span className="badge badge-warning text-xs capitalize">{selectedNode.difficulty_level}</span>
                  )}
                </div>
              </div>

              {selectedNode.description && (
                <div className="text-sm text-slate-300 leading-relaxed bg-surface-800 p-3 rounded-lg border border-surface-700">
                  {selectedNode.description}
                </div>
              )}

              {selectedNode.subject && (
                <div className="flex justify-between text-sm py-1">
                  <span className="text-slate-400">Subject</span>
                  <span className="text-slate-200">{selectedNode.subject}</span>
                </div>
              )}

              {connectedEdges.length > 0 && (
                <div className="border-t border-surface-700 pt-4">
                  <p className="text-xs text-slate-500 font-medium uppercase mb-2">
                    Relationships ({connectedEdges.length})
                  </p>
                  <div className="space-y-2">
                    {connectedEdges.map(e => {
                      const srcId = e.source_node_id || e.source_id;
                      const tgtId = e.target_node_id || e.target_id;
                      const isSource = srcId === selectedNodeId;
                      const otherNodeId = isSource ? tgtId : srcId;
                      const otherNode = graphData?.nodes.find(n => n.id === otherNodeId);
                      const otherLabel = otherNode ? (otherNode.label || otherNode.name || 'Unknown') : 'Unknown';
                      return (
                        <div key={e.id} className="text-xs p-2 bg-surface-800 rounded border border-surface-700 flex flex-col gap-1">
                          <span className={`font-semibold ${isSource ? 'text-accent-400' : 'text-primary-400'}`}>
                            {isSource ? '→' : '←'} {(e.relationship_type || '').replace(/_/g, ' ')}
                          </span>
                          <span className="text-slate-300 truncate">{otherLabel}</span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
