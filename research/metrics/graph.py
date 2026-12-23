def count_cycles(edges):
    """
    Check for cycles in a directed graph.
    Returns the number of cyclic paths found (or a boolean representation).
    For educational prerequisite graphs, this MUST be 0.
    """
    adj_list = {}
    for edge in edges:
        src, dst = edge['source_id'], edge['target_id']
        if src not in adj_list:
            adj_list[src] = []
        adj_list[src].append(dst)

    visited = set()
    rec_stack = set()
    cycles_found = 0

    def dfs(node):
        nonlocal cycles_found
        visited.add(node)
        rec_stack.add(node)

        for neighbor in adj_list.get(node, []):
            if neighbor not in visited:
                dfs(neighbor)
            elif neighbor in rec_stack:
                cycles_found += 1

        rec_stack.remove(node)

    for node in adj_list:
        if node not in visited:
            dfs(node)

    return cycles_found

def count_self_loops(edges):
    """Count edges where source == target."""
    return sum(1 for edge in edges if edge['source_id'] == edge['target_id'])

def count_orphan_nodes(nodes, edges):
    """Count nodes with 0 in-degree and 0 out-degree."""
    connected_nodes = set()
    for edge in edges:
        connected_nodes.add(edge['source_id'])
        connected_nodes.add(edge['target_id'])
        
    return sum(1 for node in nodes if node['id'] not in connected_nodes)

def evaluate_graph_structure(graph_data):
    """
    Evaluates basic structural constraints of the knowledge graph.
    graph_data format: {'nodes': [...], 'edges': [...]}
    """
    nodes = graph_data.get('nodes', [])
    edges = graph_data.get('edges', [])
    
    return {
        "node_count": len(nodes),
        "edge_count": len(edges),
        "cycles": count_cycles(edges),
        "self_loops": count_self_loops(edges),
        "orphan_nodes": count_orphan_nodes(nodes, edges)
    }

def evaluate_sequence_validity(sequence, edges):
    """
    Evaluates whether a generated learning sequence respects all prerequisites.
    sequence: list of node IDs in order.
    edges: list of prerequisite edges.
    """
    completed = set()
    violations = 0
    
    # Pre-build dependencies
    prerequisites = {}
    for edge in edges:
        if edge.get('relationship_type') == 'PREREQUISITE_OF':
            src, dst = edge['source_id'], edge['target_id']
            if dst not in prerequisites:
                prerequisites[dst] = []
            prerequisites[dst].append(src)
            
    for node in sequence:
        reqs = prerequisites.get(node, [])
        for req in reqs:
            if req not in completed and req in sequence:
                # Violation: prerequisite appears later or not at all before the node
                violations += 1
        completed.add(node)
        
    return {
        "sequence_length": len(sequence),
        "violations": violations,
        "validity_rate": 1.0 if len(sequence) == 0 else max(0.0, 1.0 - (violations / len(sequence)))
    }
