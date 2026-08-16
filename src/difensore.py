from random import random
import numpy as np

class difensore:
    def __init__(self, action_dimension=4, learning_rate=0.10, epsilon=0.9, gamma=0.95, epsilon_decay=0.9998, alpha_decay=0.9998, min_epsilon=0.01, min_alpha=0.02, initial_q_value=150.0):
        # Azioni: 0=esca, 1=loop, 2=deadend, 3=wait
        self.action_dimension = action_dimension
        self.learning_rate = learning_rate
        self.alpha_decay = alpha_decay
        self.min_alpha = min_alpha
        self.epsilon = epsilon
        self.gamma = gamma
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.initial_q_value = initial_q_value

        self.q_table = {}
        self.state_visit_counts = {}

    def _get_q_values(self, state_tuple):
        # Inizializzazione ottimistica se lo stato non esiste
        if state_tuple not in self.q_table:
            self.q_table[state_tuple] = np.full(self.action_dimension, self.initial_q_value, dtype=float)
        return self.q_table[state_tuple]

    def step(self, state, training=True):
        state_tuple = tuple(state)

        # Scelta azione (epsilon-greedy)
        if training and random() < self.epsilon:
            return np.random.randint(0, self.action_dimension)
        else:
            q_values = self._get_q_values(state_tuple)
            max_val = np.max(q_values)
            actions_with_max = np.where(q_values == max_val)[0]
            return np.random.choice(actions_with_max)
    
    def learn(self, state, action, reward, next_state, done):
        state_tuple = tuple(state)
        next_state_tuple = tuple(next_state)

        current_q = self._get_q_values(state_tuple)[action]
        max_future_q = 0.0 if done else np.max(self._get_q_values(next_state_tuple))
            
        # Aggiornamento Q-value
        new_q = current_q + self.learning_rate * (reward + self.gamma * max_future_q - current_q)
        self.q_table[state_tuple][action] = new_q

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def decay_learning_rate(self):
        self.learning_rate = max(self.min_alpha, self.learning_rate * self.alpha_decay)

    def reset_epsilon(self, new_epsilon):
        self.epsilon = max(self.min_epsilon, new_epsilon)

    def reset_learning_rate(self, new_alpha):
        self.learning_rate = max(self.min_alpha, new_alpha)
