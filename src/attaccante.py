import networkx as nx
import heapq as hq

class attaccante:
    def __init__(self, start_node, start_heuristic, max_patience=100):
        self.start_node = start_node
        self.current_node = start_node
        self.previous_node = None
        self.current_heuristic = start_heuristic
        
        self.max_patience = max_patience
        self.patience = float(max_patience)
        
        # Frontiera A* ed esplorazione locale
        self.frontier = []
        self.explored_nodes = {start_node}
        self.failed_nodes = set()
        self.g_scores = {start_node: 0.0}
        
        self.local_graph = nx.DiGraph()
        self.local_graph.add_node(start_node, heuristic=start_heuristic)
        
        self.stagnation_steps = 0

    def step(self, env):
        if env.checkTarget(self.current_node):
            return ('Target Reached', self.current_node, None)
        
        if self.patience <= 0:
            return ('GaveUp', self.current_node, None)
        
        g_curr = self.g_scores[self.current_node]
        neighbors = env.get_neighbors(self.current_node)
        
        # Penale per vicolo cieco
        if not neighbors:
            self.patience -= 15.0
            self.failed_nodes.add(self.current_node)
        
        for neighbor, h_neighbor in neighbors:
            if neighbor in self.explored_nodes or neighbor in self.failed_nodes:
                continue
                
            if neighbor not in self.local_graph:
                self.local_graph.add_node(neighbor, heuristic=h_neighbor)
                self.local_graph.add_edge(self.current_node, neighbor)
                
            g_new = g_curr + 1
            if g_new < self.g_scores.get(neighbor, float('inf')):
                self.g_scores[neighbor] = g_new
                f_neighbor = g_new + h_neighbor
                hq.heappush(self.frontier, (f_neighbor, g_new, neighbor, self.current_node))
                
        # Estrazione del nodo migliore dalla frontiera
        next_node = None
        parent_node = None
        while self.frontier:
            f_score, g_next, cand_node, cand_parent = hq.heappop(self.frontier)
            if cand_node not in self.explored_nodes and cand_node not in self.failed_nodes:
                next_node = cand_node
                parent_node = cand_parent
                break
        
        if next_node is None:
            return ('Stuck', self.current_node, None)
            
        self.explored_nodes.add(next_node)
        h_next = self.local_graph.nodes[next_node]['heuristic']
        is_jump = (parent_node != self.current_node)
        
        # Consumo pazienza e penali per stasi o salti
        self.patience -= 1.0
        
        if is_jump:
            self.patience -= 3.0
            
        if h_next >= self.current_heuristic - 0.1:
            self.stagnation_steps += 1
            self.patience -= 4.0 * self.stagnation_steps
        else:
            self.stagnation_steps = 0

        self.previous_node = self.current_node
        self.current_node = next_node
        self.current_heuristic = h_next
        
        if self.patience <= 0:
            return ('GaveUp', self.current_node, None)

        status = 'Jumped' if is_jump else 'Normal Step'
        return (status, self.current_node, self.previous_node, parent_node)

    def get_node_name(self, env, node):
        return env.G.get_node_name(node) if hasattr(env, 'G') else f"Node_{node}"
