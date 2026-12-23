import { useMemo } from 'react';
import {
  ReactFlow,
  Controls,
  Background,
  useNodesState,
  useEdgesState,
  Node,
  Edge,
  MarkerType,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { GraphVisualizationResponse, GraphNode } from '@/types/api';

interface Props {
  graphData: GraphVisualizationResponse;
  onNodeClick?: (nodeId: string) => void;
}

/** Choose node color based on difficulty level */
function nodeColor(node: GraphNode): string {
  switch (node.difficulty_level) {
    case 'beginner':     return '#166534'; // green-800
    case 'intermediate': return '#1d4ed8'; // blue-700
    case 'advanced':     return '#7c3aed'; // violet-700
    default:             return '#334155'; // slate-700
  }
}

export default function GraphViewer({ graphData, onNodeClick }: Props) {
  const initialNodes: Node[] = useMemo(() => {
    if (!graphData.nodes?.length) return [];

    // Simple left-to-right grid layout
    const cols = Math.ceil(Math.sqrt(graphData.nodes.length));
    return graphData.nodes.map((n, i) => {
      const row = Math.floor(i / cols);
      const col = i % cols;
      const label = n.label || n.name || 'Unknown'; // backend sends 'label'
      return {
        id: n.id,
        position: { x: col * 260, y: row * 160 },
        data: {
          label,
          nodeType: n.node_type,
          difficulty: n.difficulty_level,
        },
        style: {
          background: nodeColor(n),
          color: '#f8fafc',
          border: '1px solid rgba(255,255,255,0.15)',
          borderRadius: '10px',
          padding: '10px 14px',
          width: 200,
          textAlign: 'center' as const,
          fontSize: '13px',
          fontWeight: 600,
          boxShadow: '0 2px 8px rgba(0,0,0,0.3)',
        },
      };
    });
  }, [graphData]);

  const initialEdges: Edge[] = useMemo(() => {
    if (!graphData.edges?.length) return [];

    return graphData.edges.map(e => ({
      id: e.id,
      // Backend sends source_node_id / target_node_id — NOT source_id / target_id
      source: e.source_node_id || e.source_id || '',
      target: e.target_node_id || e.target_id || '',
      label: (e.relationship_type || '').replace(/_/g, ' ').toLowerCase(),
      animated: e.relationship_type === 'prerequisite',
      markerEnd: {
        type: MarkerType.ArrowClosed,
        color: '#64748b',
      },
      style: {
        stroke: e.relationship_type === 'prerequisite' ? '#6366f1' : '#64748b',
        strokeWidth: 2,
      },
      labelStyle: { fill: '#94a3b8', fontWeight: 500, fontSize: 10 },
      labelBgStyle: { fill: '#0f172a', fillOpacity: 0.8 },
      labelBgPadding: [4, 2] as [number, number],
      labelBgBorderRadius: 4,
    }));
  }, [graphData]);

  const [nodes, , onNodesChange] = useNodesState(initialNodes);
  const [edges, , onEdgesChange] = useEdgesState(initialEdges);

  return (
    <div className="w-full h-[600px] border border-surface-700 rounded-xl overflow-hidden bg-surface-900">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onNodeClick={(_, node) => onNodeClick?.(node.id)}
        fitView
        fitViewOptions={{ padding: 0.2 }}
        attributionPosition="bottom-right"
        minZoom={0.3}
        maxZoom={2}
      >
        <Background color="#334155" gap={20} size={1} />
        <Controls className="bg-surface-800 border-surface-700 fill-slate-300" />
      </ReactFlow>
    </div>
  );
}
