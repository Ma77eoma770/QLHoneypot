import networkx as nx

class graph:
    def __init__(self, pathlength, edge_density=0.35, extra_nodes_per_layer=1):
        self.pathlength = pathlength
        self.edge_density = edge_density
        self.extra_nodes_per_layer = extra_nodes_per_layer
        self.reset()

    def reset(self, seed=None):
        import random as rd
        if seed is not None:
            rd.seed(seed)
        self.G = nx.DiGraph()
        self.node_counter = 0 
        
        layer_nodes = {}
        
        # Creazione nodi e rami per layer
        self.start_node = self.node_counter
        self.node_counter += 1
        self.G.add_node(self.start_node, name="Start", layer=0, is_bait=False)
        layer_nodes[0] = [self.start_node]
        
        for l in range(1, self.pathlength - 1):
            layer_nodes[l] = []
            main_id = self.node_counter
            self.node_counter += 1
            self.G.add_node(main_id, name=f"Page_{l}", layer=l, is_bait=False)
            layer_nodes[l].append(main_id)
            
            for b in range(self.extra_nodes_per_layer):
                if rd.random() < 0.65:
                    branch_id = self.node_counter
                    self.node_counter += 1
                    self.G.add_node(branch_id, name=f"Page_{l}_b{b}", layer=l, is_bait=False)
                    layer_nodes[l].append(branch_id)
                    
        self.target_node = self.node_counter
        self.node_counter += 1
        self.G.add_node(self.target_node, name="Target", layer=self.pathlength - 1, is_bait=False)
        layer_nodes[self.pathlength - 1] = [self.target_node]
        
        # Collegamenti dorsale principale
        for l in range(self.pathlength - 1):
            u = layer_nodes[l][0]
            v = layer_nodes[l + 1][0]
            self.G.add_edge(u, v)
            
        # Archi aggiuntivi (avanti, laterali e back-links)
        for l in range(self.pathlength - 1):
            for u in layer_nodes[l]:
                for v in layer_nodes[l + 1]:
                    if (u, v) in self.G.edges:
                        continue
                    if rd.random() < self.edge_density:
                        self.G.add_edge(u, v)
                        
        for l in range(1, self.pathlength - 1):
            nodes_in_l = layer_nodes[l]
            if len(nodes_in_l) > 1:
                for u in nodes_in_l:
                    for v in nodes_in_l:
                        if u != v and rd.random() < (self.edge_density * 0.4):
                            self.G.add_edge(u, v)
                            
        for l in range(1, self.pathlength):
            for u in layer_nodes[l]:
                for prev_l in range(max(0, l - 3), l):
                    for v in layer_nodes[prev_l]:
                        if rd.random() < (self.edge_density * 0.25):
                            self.G.add_edge(u, v)
                        
        # Calcolo euristica basata sul cammino minimo verso Target
        for node in self.G.nodes:
            try:
                h_val = nx.shortest_path_length(self.G, source=node, target=self.target_node)
            except nx.NetworkXNoPath:
                h_val = self.pathlength * 2
            self.G.nodes[node]['heuristic'] = float(h_val)
    
    def add_bait(self, start_node):
        newid = self.node_counter
        self.node_counter += 1

        newname= self.G.nodes[start_node]['name'] + "_bait"

        old_heuristic = self.G.nodes[start_node]['heuristic']
        self.G.add_node(newid, name=newname, heuristic = max(0.5, old_heuristic - 1.5), is_bait=True)
        self.G.add_edge(start_node, newid)
        return newid
    
    def add_loop(self, start_node, loop_length=3):
        for i in range(loop_length):
            newid = self.node_counter
            self.node_counter += 1

            newname= self.G.nodes[start_node]['name'] + f"_loop_{i}"
            if i == 0:
                old_heuristic = self.G.nodes[start_node]['heuristic']
            else:
                old_heuristic = self.G.nodes[newid-1]['heuristic']

            self.G.add_node(newid, name=newname, heuristic=max(0.5, old_heuristic - 1.5), is_bait=True, is_loop=True)
            
            if i == 0:
                self.G.add_edge(start_node,newid)
            else:
                self.G.add_edge(newid-1,newid)
        self.G.add_edge(newid,start_node)

    def add_deathend(self, start_node, deathend_length=3):
        for i in range(deathend_length):
            newid = self.node_counter
            self.node_counter += 1

            newname= self.G.nodes[start_node]['name'] + f"_deathend_{i}"
            
            if i == 0:
                old_heuristic = self.G.nodes[start_node]['heuristic']
            else:
                old_heuristic = self.G.nodes[newid-1]['heuristic']

            self.G.add_node(newid, name=newname, heuristic=max(0.5, old_heuristic - 1.5), is_bait=True, is_deadend=True)
            
            if i == 0:
                self.G.add_edge(start_node,newid)
            else:
                self.G.add_edge(newid-1,newid)

    def save_graph_png(self, filename="grafo_progetto.png", attacker_node=None, attacker_patience=None):
        import matplotlib.pyplot as plt
        import numpy as np

        layer_map = {}
        for n, data in self.G.nodes(data=True):
            if 'layer' in data:
                layer_map[n] = float(data['layer'])
            else:
                layer_map[n] = None

        start_node = getattr(self, "start_node", 0)
        layer_map[start_node] = 0.0

        base_nodes = [n for n in self.G.nodes() if not self.G.nodes[n].get('is_bait', False)]
        
        layer_buckets = {}
        for n in base_nodes:
            l_val = layer_map.get(n, 0.0)
            if l_val is None:
                l_val = 0.0
            l_key = round(l_val, 2)
            layer_buckets.setdefault(l_key, []).append(n)

        pos = {}
        for l_key, nodes in sorted(layer_buckets.items()):
            x = l_key * 3.5
            n_count = len(nodes)
            nodes.sort(key=lambda item: (self.G.nodes[item]['name'], item))
            
            for index, node in enumerate(nodes):
                if n_count == 1:
                    y = 0.0
                else:
                    y = (index - (n_count - 1) / 2.0) * 2.2
                pos[node] = (x, y)

        parent_traps = {}
        trap_nodes = [n for n in self.G.nodes() if self.G.nodes[n].get('is_bait', False)]
        
        for t in trap_nodes:
            preds = list(self.G.predecessors(t))
            parent = preds[0] if preds else start_node
            while self.G.nodes[parent].get('is_bait', False):
                parent_preds = list(self.G.predecessors(parent))
                if parent_preds:
                    parent = parent_preds[0]
                else:
                    break
            parent_traps.setdefault(parent, []).append(t)

        for parent, t_list in parent_traps.items():
            px, py = pos.get(parent, (0.0, 0.0))
            t_list.sort()
            for idx, t_node in enumerate(t_list):
                direction = 1.0 if (idx % 2 == 0) else -1.0
                step_idx = (idx // 2) + 1
                pos[t_node] = (px + 1.1 * step_idx, py + direction * (1.6 + 0.5 * (step_idx - 1)))

        for n in self.G.nodes():
            if n not in pos:
                pos[n] = (0.0, 0.0)

        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        max_x, min_x = max(xs, default=10), min(xs, default=0)
        max_y, min_y = max(ys, default=2), min(ys, default=-2)

        fig_width = max(16, int((max_x - min_x + 6) * 0.75))
        fig_height = max(10, int((max_y - min_y + 6) * 1.1))

        fig, ax = plt.subplots(figsize=(fig_width, fig_height), facecolor='#0f172a')
        ax.set_facecolor('#0f172a')

        node_colors = []
        node_sizes = []
        edge_colors_nodes = []
        labels = {}

        for node, data in self.G.nodes(data=True):
            name = data.get('name', f"N_{node}")
            h_val = data.get('heuristic', 0.0)
            is_bait = data.get('is_bait', False)

            labels[node] = f"{name}\n[h:{h_val:.1f}]"

            if name == "Start":
                node_colors.append('#10b981')
                edge_colors_nodes.append('#059669')
                node_sizes.append(1500)
            elif name == "Target":
                node_colors.append('#f59e0b')
                edge_colors_nodes.append('#d97706')
                node_sizes.append(1500)
            elif is_bait:
                node_colors.append('#f43f5e')
                edge_colors_nodes.append('#be123c')
                node_sizes.append(1200)
            else:
                node_colors.append('#0284c7')
                edge_colors_nodes.append('#0369a1')
                node_sizes.append(1000)

        forward_edges = []
        back_edges = []
        trap_edges = []

        for u, v in self.G.edges():
            u_is_bait = self.G.nodes[u].get('is_bait', False)
            v_is_bait = self.G.nodes[v].get('is_bait', False)

            if u_is_bait or v_is_bait:
                trap_edges.append((u, v))
            elif pos[v][0] <= pos[u][0]:
                back_edges.append((u, v))
            else:
                forward_edges.append((u, v))

        if forward_edges:
            nx.draw_networkx_edges(
                self.G, pos, edgelist=forward_edges,
                ax=ax, arrowstyle='-|>', arrowsize=20,
                edge_color='#38bdf8', width=2.0, alpha=0.8,
                min_source_margin=22, min_target_margin=30
            )

        if trap_edges:
            nx.draw_networkx_edges(
                self.G, pos, edgelist=trap_edges,
                ax=ax, arrowstyle='-|>', arrowsize=20,
                edge_color='#fb923c', width=2.4, style='dashed', alpha=0.95,
                min_source_margin=22, min_target_margin=30
            )

        if back_edges:
            nx.draw_networkx_edges(
                self.G, pos, edgelist=back_edges,
                ax=ax, arrowstyle='-|>', arrowsize=20,
                edge_color='#c084fc', width=2.2, connectionstyle='arc3,rad=0.35', alpha=0.9,
                min_source_margin=22, min_target_margin=30
            )

        nx.draw_networkx_nodes(
            self.G, pos, ax=ax,
            node_color=node_colors,
            node_size=node_sizes,
            linewidths=2.2,
            edgecolors=edge_colors_nodes
        )

        nx.draw_networkx_labels(
            self.G, pos, labels=labels, ax=ax,
            font_size=7, font_family='sans-serif', font_weight='bold', font_color='white',
            bbox=dict(boxstyle='round,pad=0.35', facecolor='#1e293b', edgecolor='#475569', alpha=0.92, linewidth=1.0)
        )

        if attacker_node is not None and attacker_node in pos:
            ax.scatter(
                [pos[attacker_node][0]], [pos[attacker_node][1]],
                s=2600, facecolors='none', edgecolors='#ef4444', linewidths=3.8, zorder=8
            )

            x, y = pos[attacker_node]
            pat_str = f"Pazienza: {attacker_patience:.1f}" if attacker_patience is not None else "Pazienza: N/A"

            if attacker_patience is not None:
                if attacker_patience > 60:
                    badge_ec = '#10b981'
                elif attacker_patience > 25:
                    badge_ec = '#f59e0b'
                else:
                    badge_ec = '#ef4444'
            else:
                badge_ec = '#ef4444'

            ax.annotate(
                pat_str,
                xy=(x, y + 0.3),
                xytext=(x, y + 0.65),
                arrowprops=dict(facecolor=badge_ec, edgecolor='#ffffff', shrink=0.05, width=2.0, headwidth=7),
                fontsize=8.5, fontweight='bold', color='white', ha='center', va='bottom',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#0f172a', edgecolor=badge_ec, linewidth=1.8, alpha=0.95),
                zorder=10
            )

        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', label='Start Node', markerfacecolor='#10b981', markersize=10),
            plt.Line2D([0], [0], marker='o', color='w', label='Target Node', markerfacecolor='#f59e0b', markersize=10),
            plt.Line2D([0], [0], marker='o', color='w', label='Pagina Base', markerfacecolor='#0284c7', markersize=10),
            plt.Line2D([0], [0], marker='o', color='w', label='Trappola Difensiva', markerfacecolor='#f43f5e', markersize=10),
            plt.Line2D([0], [0], color='#38bdf8', lw=2, label='Arco Avanti'),
            plt.Line2D([0], [0], color='#fb923c', lw=2, linestyle='--', label='Arco Trappola'),
            plt.Line2D([0], [0], color='#c084fc', lw=2, label='Arco Ritorno (Back)'),
        ]

        ax.legend(handles=legend_elements, loc='upper left', facecolor='#1e293b', edgecolor='#475569', labelcolor='white', fontsize=8, framealpha=0.9)
        ax.set_title("Mappa Topologica Dinamica del Grafo Tarpit (Active Defense)", fontsize=13, fontweight='bold', color='white', pad=15)
        ax.axis("off")
        plt.tight_layout()

        plt.savefig(filename, format="PNG", dpi=300, bbox_inches='tight', facecolor='#0f172a')
        plt.close(fig)
        print(f"🖼️  Grafo salvato in '{filename}'")
    
    def get_neighbors(self, node):
        return list((n, self.G.nodes[n]['heuristic']) for n in self.G.successors(node))
    
    def get_neighbors_names(self, node):
        return [self.G.nodes[n]['name'] for n in self.G.successors(node)]
    
    def get_node_name(self, node):
        return self.G.nodes[node]['name']
