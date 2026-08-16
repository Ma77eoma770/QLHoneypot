import sys
import os
import networkx as nx

try:
    from src.grafo import graph
    from src.attaccante import attaccante
    from src.difensore import difensore
except ModuleNotFoundError:
    from grafo import graph
    from attaccante import attaccante
    from difensore import difensore

class environment:
    def __init__(self, pathlength, gamma=0.95, weight_shaping=0.05, dif=None):
        self.pathlength = pathlength
        self.gamma = gamma
        self.weight_shaping = weight_shaping
        self.G = graph(pathlength)
        self.dif = dif
        self.reset()

    def reset(self, seed=None):
        self.G.reset(seed=seed)
        self.sim_on = True
        self.att = attaccante(self.G.start_node, self.G.G.nodes[self.G.start_node]['heuristic'])
        if not hasattr(self, 'dif') or self.dif is None:
            self.dif = difensore(gamma=self.gamma)
        
        self.last_main_node = self.G.start_node
        self.distanceToEnd = self.G.pathlength - 1
        self.stepped_traps = 0
        self.step_counter = 0
        self.trap_step_counter = 0
        
        self.last_action = None
        self.consecutive_same_action_count = 0
        
        self.est_patience = 100.0
        self.est_stagnation_steps = 0
        self.prev_att_node = self.G.start_node
        self.prev_att_h = float(self.G.G.nodes[self.G.start_node]['heuristic'])
        
        self.update_distance()
        self.prev_explored_count = float(len(self.att.explored_nodes))
        return self.getCurrentState()

    def update_distance(self):
        # Ricalcola la distanza al target dal percorso principale
        curr = self.att.current_node
        target = self.G.target_node
        
        if self.G.G.has_node(curr) and not (self.G.G.nodes[curr].get('is_bait', False) or
                                            self.G.G.nodes[curr].get('is_loop', False) or
                                            self.G.G.nodes[curr].get('is_deadend', False)):
            self.last_main_node = curr
            
        main_ref_node = getattr(self, 'last_main_node', curr)
        
        try:
            if self.G.G.has_node(main_ref_node) and nx.has_path(self.G.G, main_ref_node, target):
                self.distanceToEnd = nx.shortest_path_length(self.G.G, source=main_ref_node, target=target)
            elif self.G.G.has_node(curr) and nx.has_path(self.G.G, curr, target):
                self.distanceToEnd = nx.shortest_path_length(self.G.G, source=curr, target=target)
            else:
                self.distanceToEnd = self.G.pathlength - 1
        except Exception:
            self.distanceToEnd = self.G.pathlength - 1

    def get_estimated_patience(self):
        return max(0.0, self.est_patience)

    def compute_potential(self, state_tuple, dist):
        # Potential-based reward shaping
        est_patience = self.get_estimated_patience()
        pat_waste = max(0.0, 100.0 - est_patience)
        
        max_d = float(max(1, self.G.pathlength - 1))
        penetration_ratio = max(0.0, min(1.0, (max_d - float(dist)) / max_d))
        urgency = penetration_ratio ** 2
        
        w_pen = 5.0
        w_pat = 0.2
        
        phi_pen = w_pen * penetration_ratio
        phi_pat = w_pat * urgency * pat_waste
        
        return self.weight_shaping * (phi_pen + phi_pat)

    def step(self, training=True):
        curr_node = self.att.current_node
        prev_state = self.getCurrentState()
        prev_dist = self.distanceToEnd
        
        prev_att_node = curr_node
        prev_att_h = self.prev_att_h
        prev_neighbors = self.get_neighbors(prev_att_node)
        
        dif_action = self.dif.step(prev_state, training=training)
        
        action_costs = {0: 0.4, 1: 1.3, 2: 1.2, 3: 0.0}
        c_a = action_costs.get(dif_action, 0.0)

        # Penale per azioni difensive ripetute consecutivamente
        if dif_action in (0, 1, 2):
            if dif_action == getattr(self, 'last_trap_action', None):
                self.consecutive_same_action_count += 1
            else:
                self.consecutive_same_action_count = 0
            self.last_trap_action = dif_action
        else:
            self.consecutive_same_action_count = max(0, getattr(self, 'consecutive_same_action_count', 0) - 1)

        action_cost_final = c_a * (1.0 + 0.30 * self.consecutive_same_action_count)
        
        is_on_trap = self.G.G.nodes[curr_node].get('is_bait', False)
        has_trap_attached = any(self.G.G.nodes[nbr].get('is_bait', False) for nbr in self.G.G.successors(curr_node))

        # Aggiunta trappole sul grafo (max 2 per nodo)
        if dif_action in (0, 1, 2):
            target_attach_node = getattr(self, 'last_main_node', curr_node)
            existing_traps = sum(1 for nbr in self.G.G.successors(target_attach_node) if self.G.G.nodes[nbr].get('is_bait', False))
            
            if existing_traps < 2:
                if dif_action == 0:
                    self.G.add_bait(target_attach_node)
                elif dif_action == 1:
                    self.G.add_loop(target_attach_node)
                elif dif_action == 2:
                    self.G.add_deathend(target_attach_node)

        # Mossa dell'attaccante
        att_status = self.att.step(self)
        self.step_counter += 1
        
        if att_status[0] not in ('Target Reached', 'GaveUp') and len(att_status) >= 2:
            if not prev_neighbors:
                self.est_patience -= 15.0
            
            if att_status[0] != 'Stuck':
                self.est_patience -= 1.0
                
                if att_status[0] == 'Jumped':
                    self.est_patience -= 3.0
                
                new_att_node = self.att.current_node
                curr_att_h = float(self.G.G.nodes[new_att_node]['heuristic'])
                if curr_att_h >= prev_att_h - 0.1:
                    self.est_stagnation_steps += 1
                    self.est_patience -= 4.0 * self.est_stagnation_steps
                else:
                    self.est_stagnation_steps = 0
                
                self.prev_att_h = curr_att_h
                self.prev_att_node = new_att_node

        self.est_patience = max(0.0, self.est_patience)
        
        new_att_node = self.att.current_node
        if (self.G.G.nodes[new_att_node].get('is_bait', False) or
            self.G.G.nodes[new_att_node].get('is_loop', False) or
            self.G.G.nodes[new_att_node].get('is_deadend', False)):
            self.trap_step_counter += 1

        if att_status[0] == 'Stuck':
            self.sim_on = False

        self.update_distance()

        next_state = self.getCurrentState()
        next_dist = self.distanceToEnd
        
        done = False
        self.last_outcome = att_status[0]
        if att_status[0] in ('Target Reached', 'GaveUp', 'Stuck'):
            done = True
            self.sim_on = False

        # Calcolo del reward totale con shaping
        curr_explored_count = float(len(self.att.explored_nodes))
        prev_explored_count = getattr(self, 'prev_explored_count', 1.0)
        delta_explored = max(0.0, curr_explored_count - prev_explored_count)

        max_d = float(max(1, self.G.pathlength - 1))
        penetration_ratio = max(0.0, min(1.0, (max_d - float(self.distanceToEnd)) / max_d))

        w3 = 25.0
        p = 2.0
        
        if delta_explored > 0:
            depth_factor = 0.30 + 0.70 * (penetration_ratio ** p)
            base_step_reward = w3 * delta_explored * depth_factor
        else:
            base_step_reward = 0.0
        
        self.prev_explored_count = curr_explored_count

        action_cost = action_cost_final
        base_reward = base_step_reward - action_cost

        phi_s = self.compute_potential(prev_state, prev_dist)
        phi_s_next = self.compute_potential(next_state, next_dist)

        shaping_reward = self.gamma * phi_s_next - phi_s
        total_reward = base_reward + shaping_reward

        self.last_reward_breakdown = {
            'base_step_reward': base_step_reward,
            'action_cost': action_cost,
            'phi_prev': phi_s,
            'phi_next': phi_s_next,
            'shaping_reward': shaping_reward,
            'total_reward': total_reward
        }

        return prev_state, dif_action, total_reward, next_state, done

    def getCurrentState(self):
        # Stato MDP: (pazienza_bucket, distanza_bucket, near_trap)
        curr_node = self.att.current_node
        
        est_patience = self.get_estimated_patience()
        pat_ratio = max(0.0, min(1.0, est_patience / 100.0))
        patience_bucket = min(4, max(0, int(pat_ratio * 5)))
        
        max_d = float(max(1, self.G.pathlength - 1))
        dist_ratio = max(0.0, min(1.0, float(self.distanceToEnd) / max_d))
        distance_bucket = min(4, max(0, int(dist_ratio * 5)))
        
        near_trap = 0
        for neighbor in self.G.G.successors(curr_node):
            if (self.G.G.nodes[neighbor].get('is_bait', False) or
                self.G.G.nodes[neighbor].get('is_loop', False) or
                self.G.G.nodes[neighbor].get('is_deadend', False)):
                near_trap = 1
                break

        return (patience_bucket, distance_bucket, near_trap)
    
    def get_neighbors(self, current_node):
        return self.G.get_neighbors(current_node)
    
    def checkTarget(self, node):
        return node == self.G.target_node
