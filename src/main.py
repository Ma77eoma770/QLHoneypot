from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import sys
import argparse
import random as rd
import os

try:
    from src.attaccante import attaccante
    from src.difensore import difensore
    from src.environment import environment
except ModuleNotFoundError:
    from attaccante import attaccante
    from difensore import difensore
    from environment import environment

# Generazione grafico di convergenza
def save_comparative_convergence_plot(curriculum_res, direct_res=None, timestamp=None):
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    logs_dir = os.path.join("logs", "convergence")
    os.makedirs(logs_dir, exist_ok=True)

    timestamp_filename = os.path.join(logs_dir, f"convergence_{timestamp}.png")
    latest_filename = "convergence_latest.png"

    num_episodes = len(curriculum_res['rewards'])
    window = min(1000, max(50, num_episodes // 100))

    def get_ma_std(data_list):
        arr = np.array(data_list, dtype=float)
        ma = np.convolve(arr, np.ones(window)/window, mode='valid')
        ma_full = np.pad(ma, (window-1, 0), mode='edge')
        rolling_std = np.array([np.std(arr[max(0, i-window+1):i+1]) for i in range(len(arr))])
        return ma_full, rolling_std

    curr_rew_ma, curr_rew_std = get_ma_std(curriculum_res['rewards'])
    curr_wasted_ma, curr_wasted_std = get_ma_std(curriculum_res['wasted_steps'])
    curr_eff_ma, curr_eff_std = get_ma_std(curriculum_res['efficiency_ratios'])

    if direct_res is not None:
        dir_rew_ma, dir_rew_std = get_ma_std(direct_res['rewards'])
        dir_wasted_ma, dir_wasted_std = get_ma_std(direct_res['wasted_steps'])
        dir_eff_ma, dir_eff_std = get_ma_std(direct_res['efficiency_ratios'])

    episodes_x = np.arange(1, num_episodes + 1)

    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, (ax1, ax2, ax3, ax4, ax5) = plt.subplots(
        5, 1, figsize=(13, 17), sharex=True,
        gridspec_kw={'height_ratios': [3.0, 2.5, 2.5, 2.2, 2.2]}
    )

    ax1.plot(episodes_x, curr_rew_ma, color='#1d3557', linewidth=2.5, label='Curriculum Learning (Media Mobile)')
    ax1.fill_between(episodes_x, curr_rew_ma - curr_rew_std, curr_rew_ma + curr_rew_std, color='#457b9d', alpha=0.25)
    
    if direct_res is not None:
        ax1.plot(episodes_x, dir_rew_ma, color='#e63946', linewidth=2.2, linestyle='--', label='Direct Random Training (Media Mobile)')
        ax1.fill_between(episodes_x, dir_rew_ma - dir_rew_std, dir_rew_ma + dir_rew_std, color='#f1faee', alpha=0.15)
        ax1.set_title('Confronto Convergenza e Prestazioni: Curriculum Learning vs Direct Random Training', fontsize=13, fontweight='bold', pad=10)
    else:
        ax1.set_title('Convergenza e Prestazioni: Curriculum Learning', fontsize=13, fontweight='bold', pad=10)

    ax1.set_ylabel('Reward Totale (Shaped)', fontsize=10, fontweight='bold')
    ax1.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.9)
    ax1.grid(True, linestyle='--', alpha=0.6)

    final_curr = curr_rew_ma[-1]
    if direct_res is not None:
        final_dir = dir_rew_ma[-1]
        annot_text = f'Curriculum: {final_curr:.1f} | Direct: {final_dir:.1f}'
    else:
        annot_text = f'Curriculum: {final_curr:.1f}'

    ax1.annotate(annot_text,
                 xy=(num_episodes, final_curr),
                 xytext=(max(1, num_episodes - 4000), final_curr + 15),
                 arrowprops=dict(facecolor='#1d3557', shrink=0.05, width=1.5, headwidth=6),
                 fontsize=9, fontweight='bold', color='#1d3557',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='#f1faee', edgecolor='#1d3557', linewidth=1.2))

    ax2.plot(episodes_x, curr_wasted_ma, color='#27ae60', linewidth=2.5, label='Curriculum Learning (Passi Sprecati)')
    ax2.fill_between(episodes_x, curr_wasted_ma - curr_wasted_std, curr_wasted_ma + curr_wasted_std, color='#2ecc71', alpha=0.20)

    if direct_res is not None:
        ax2.plot(episodes_x, dir_wasted_ma, color='#d35400', linewidth=2.2, linestyle='--', label='Direct Random (Passi Sprecati)')
        ax2.fill_between(episodes_x, dir_wasted_ma - dir_wasted_std, dir_wasted_ma + dir_wasted_std, color='#e67e22', alpha=0.15)

    ax2.set_ylabel('Passi Sprecati Attaccante', fontsize=10, fontweight='bold')
    ax2.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.9)
    ax2.grid(True, linestyle='--', alpha=0.6)

    ax3.plot(episodes_x, curr_eff_ma, color='#8e44ad', linewidth=2.5, label='Curriculum Learning (Efficiency Ratio)')
    ax3.fill_between(episodes_x, curr_eff_ma - curr_eff_std, curr_eff_ma + curr_eff_std, color='#be90d4', alpha=0.20)

    if direct_res is not None:
        ax3.plot(episodes_x, dir_eff_ma, color='#c0392b', linewidth=2.2, linestyle='--', label='Direct Random (Efficiency Ratio)')
        ax3.fill_between(episodes_x, dir_eff_ma - dir_eff_std, dir_eff_ma + dir_eff_std, color='#e74c3c', alpha=0.15)

    ax3.set_ylabel('Efficiency Ratio (Eccesso/Totali)', fontsize=10, fontweight='bold')
    ax3.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.9)
    ax3.grid(True, linestyle='--', alpha=0.6)

    ax4.plot(episodes_x, curriculum_res['q_table_sizes'], color='#2a9d8f', linewidth=2.2, label='Curriculum Learning (Stati Q Mappati)')
    if direct_res is not None:
        ax4.plot(episodes_x, direct_res['q_table_sizes'], color='#e76f51', linewidth=2.0, linestyle='--', label='Direct Random (Stati Q Mappati)')
    ax4.set_ylabel('N. Stati Mappati', fontsize=10, fontweight='bold')
    ax4.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.9)
    ax4.grid(True, linestyle='--', alpha=0.6)

    ax5.plot(episodes_x, curriculum_res['epsilons'], color='#e76f51', linewidth=2.0, label='Curriculum Epsilon')
    if curriculum_res.get('alphas') is not None:
        ax5.plot(episodes_x, curriculum_res['alphas'], color='#38bdf8', linewidth=2.0, linestyle='--', label='Curriculum Alpha')
    if direct_res is not None:
        if direct_res.get('epsilons') is not None:
            ax5.plot(episodes_x, direct_res['epsilons'], color='#d35400', linewidth=1.8, linestyle=':', label='Direct Epsilon')
        if direct_res.get('alphas') is not None:
            ax5.plot(episodes_x, direct_res['alphas'], color='#0284c7', linewidth=1.8, linestyle=':', label='Direct Alpha')
    ax5.set_xlabel('Episodi di Addestramento', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Parametri Q-Learning', fontsize=10, fontweight='bold')
    ax5.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.9)
    ax5.grid(True, linestyle='--', alpha=0.6)

    fase_1_end = int(num_episodes * 0.20)
    fase_2_end = int(num_episodes * 0.40)

    for ax in (ax1, ax2, ax3, ax4, ax5):
        ax.axvline(x=fase_1_end, color='#8e44ad', linestyle='--', linewidth=1.5, alpha=0.8)
        ax.axvline(x=fase_2_end, color='#2980b9', linestyle='--', linewidth=1.5, alpha=0.8)

    y1_min, y1_max = ax1.get_ylim()
    y_pos1 = y1_max - (y1_max - y1_min) * 0.15
    ax1.text(fase_1_end / 2, y_pos1, 'FASE 1: Grafo Fisso (20%)', fontsize=8.5, fontweight='bold', color='#8e44ad', ha='center', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#8e44ad', alpha=0.95))
    ax1.text(fase_1_end + (fase_2_end - fase_1_end) / 2, y_pos1, 'FASE 2: Perturbato (20%)', fontsize=8.5, fontweight='bold', color='#2980b9', ha='center', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#2980b9', alpha=0.95))
    ax1.text(fase_2_end + (num_episodes - fase_2_end) / 2, y_pos1, 'FASE 3: Random (60%)', fontsize=8.5, fontweight='bold', color='#27ae60', ha='center', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#27ae60', alpha=0.95))

    plt.tight_layout()
    plt.savefig(timestamp_filename, dpi=300, bbox_inches='tight')
    plt.savefig(latest_filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Grafico di convergenza salvato con successo in '{timestamp_filename}' e '{latest_filename}'")


def save_reward_pie_chart(curriculum_res, direct_res=None, timestamp=None):
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    logs_dir = os.path.join("logs", "rewardpie")
    os.makedirs(logs_dir, exist_ok=True)

    timestamp_filename = os.path.join(logs_dir, f"rewardpie_{timestamp}.png")
    latest_filename = "rewardpie_latest.png"

    def calc_components(res):
        total_base = sum(res['base_step_rewards'])
        total_cost = sum(res['action_costs'])
        total_shaping = sum(res['shaping_rewards'])
        total_terminal = sum(res['terminal_bonuses'])
        return [max(0.0, total_base), max(0.0, total_cost), max(0.0, total_shaping), max(0.0, total_terminal)]

    curr_vals = calc_components(curriculum_res)
    labels = ['Base Step Reward', 'Costo Azioni', 'Reward Shaping', 'Bonus Terminale']
    colors = ['#2a9d8f', '#e76f51', '#38bdf8', '#e63946']

    if direct_res is not None:
        dir_vals = calc_components(direct_res)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        fig.patch.set_facecolor('#0f172a')

        ax1.set_facecolor('#0f172a')
        ax1.pie(curr_vals, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors, textprops=dict(color="w", fontweight="bold"), wedgeprops=dict(width=0.6, edgecolor='#0f172a', linewidth=2))
        ax1.set_title('Scomposizione Reward: Curriculum Learning', color='white', fontsize=12, fontweight='bold', pad=15)

        ax2.set_facecolor('#0f172a')
        ax2.pie(dir_vals, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors, textprops=dict(color="w", fontweight="bold"), wedgeprops=dict(width=0.6, edgecolor='#0f172a', linewidth=2))
        ax2.set_title('Scomposizione Reward: Direct Random Training', color='white', fontsize=12, fontweight='bold', pad=15)
        plt.suptitle('Analisi della Composizione dei Reward (Curriculum vs Direct)', color='white', fontsize=14, fontweight='bold', y=0.98)
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(8, 6))
        fig.patch.set_facecolor('#0f172a')
        ax1.set_facecolor('#0f172a')
        ax1.pie(curr_vals, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors, textprops=dict(color="w", fontweight="bold"), wedgeprops=dict(width=0.6, edgecolor='#0f172a', linewidth=2))
        ax1.set_title('Scomposizione Reward: Curriculum Learning', color='white', fontsize=12, fontweight='bold', pad=15)
        plt.suptitle('Analisi della Composizione dei Reward (Curriculum Learning)', color='white', fontsize=14, fontweight='bold', y=0.98)

    plt.tight_layout()
    plt.savefig(timestamp_filename, dpi=300, bbox_inches='tight', facecolor='#0f172a')
    plt.savefig(latest_filename, dpi=300, bbox_inches='tight', facecolor='#0f172a')
    plt.close()

    print(f"📊 Grafico a torta dei reward salvato con successo in '{timestamp_filename}' e '{latest_filename}'")


PRESETS = {
    'small': {
        'episodes': 5000,
        'epsilon_decay': 0.9990,
        'alpha_decay': 0.9997,
        'log_freq': 500,
        'name': 'Small (5.000 episodi)'
    },
    'medium': {
        'episodes': 25000,
        'epsilon_decay': 0.9994,
        'alpha_decay': 0.9998,
        'log_freq': 1000,
        'name': 'Medium (25.000 episodi)'
    },
    'large': {
        'episodes': 100000,
        'epsilon_decay': 0.99985,
        'alpha_decay': 0.99996,
        'log_freq': 2500,
        'name': 'Large (100.000 episodi)'
    }
}

def select_training_mode():
    parser = argparse.ArgumentParser(description="Addestramento Difensore Active Defense Q-Learning")
    parser.add_argument('-m', '--mode', choices=['small', 'medium', 'large'], help="Modalità di addestramento: small (5k), medium (25k), large (100k)")
    parser.add_argument('-s', '--skip-direct', action='store_true', help="Salta l'addestramento Direct Random Training per velocizzare")
    parser.add_argument('-i', '--interactive', action='store_true', help="Forza il menu interattivo di selezione a schermo")
    args, unknown = parser.parse_known_args()
    
    skip_direct = args.skip_direct
    mode = args.mode
    force_interactive = args.interactive
    
    if force_interactive or not mode:
        if sys.stdin.isatty() or force_interactive:
            print("\n" + "="*60)
            print("🎮 SELEZIONE MODALITÀ DI ADDESTRAMENTO (CURRICULUM VS DIRECT RANDOM)")
            print("="*60)
            print("  [1] Small   ->   5.000 episodi (Addestramento Rapido di Test)")
            print("  [2] Medium  ->  25.000 episodi (Addestramento Bilanciato)")
            print("  [3] Large   -> 100.000 episodi (Addestramento Esteso Completo)")
            print("="*60)
            try:
                choice = input("👉 Scegli la modalità [1/2/3] (Default: 1 - Small): ").strip()
            except (EOFError, KeyboardInterrupt):
                choice = '1'
            if choice == '2':
                mode = 'medium'
            elif choice == '3':
                mode = 'large'
            else:
                mode = 'small'
            
            try:
                skip_ans = input("👉 Vuoi saltare l'addestramento Direct Random? [s/N]: ").strip().lower()
                if skip_ans in ('s', 'si', 'y', 'yes'):
                    skip_direct = True
            except (EOFError, KeyboardInterrupt):
                pass
        else:
            mode = 'small'

    return mode, skip_direct


def run_training_session(mode_type, num_episodes, eps_decay, alpha_decay, log_freq):
    fase_1_end = int(num_episodes * 0.20)
    fase_2_end = int(num_episodes * 0.40)
    is_curriculum = (mode_type == 'curriculum')

    if is_curriculum:
        p1_len = max(1, fase_1_end)
        p2_len = max(1, fase_2_end - fase_1_end)
        p3_len = max(1, num_episodes - fase_2_end)

        eps_decay_p1 = (0.05 / 0.90) ** (1.0 / p1_len)
        alpha_decay_p1 = (0.03 / 0.10) ** (1.0 / p1_len)

        eps_decay_p2 = (0.03 / 0.50) ** (1.0 / p2_len)
        alpha_decay_p2 = (0.02 / 0.08) ** (1.0 / p2_len)

        eps_decay_p3 = (0.01 / 0.45) ** (1.0 / p3_len)
        alpha_decay_p3 = (0.02 / 0.07) ** (1.0 / p3_len)

        init_eps_decay = eps_decay_p1
        init_alpha_decay = alpha_decay_p1
    else:
        init_eps_decay = (0.01 / 0.90) ** (1.0 / num_episodes)
        init_alpha_decay = (0.02 / 0.10) ** (1.0 / num_episodes)

    agent = difensore(
        action_dimension=4, 
        learning_rate=0.10, 
        epsilon=0.9, 
        gamma=0.95, 
        epsilon_decay=init_eps_decay, 
        alpha_decay=init_alpha_decay,
        min_epsilon=0.01,
        min_alpha=0.02,
        initial_q_value=150.0
    )

    mode_label = "CURRICULUM LEARNING" if is_curriculum else "ADDESTRAMENTO DIRETTO RANDOM"
    print("\n" + "="*70)
    print(f"🚀 AVVIO ADDESTRAMENTO: {mode_label} ({num_episodes} episodi)")
    print("="*70)

    rewards_history = []
    base_step_rewards_history = []
    action_costs_history = []
    shaping_rewards_history = []
    terminal_bonuses_history = []
    q_table_sizes_history = []
    epsilons_history = []
    alphas_history = []
    wasted_steps_history = []
    efficiency_ratios_history = []
    outcomes_history = []
    min_dists_history = []
    final_dists_history = []

    for episodio in range(1, num_episodes + 1):
        if is_curriculum:
            if episodio <= fase_1_end:
                seed_ep = 42
                lunghezza_percorso = 15
                fase_str = "Fase 1 (Grafo Fisso)"
            elif episodio <= fase_2_end:
                seed_ep = 42 + (episodio % 5)
                lunghezza_percorso = 15
                fase_str = "Fase 2 (Perturbato)"
            else:
                seed_ep = None
                lunghezza_percorso = np.random.randint(10, 21)
                fase_str = "Fase 3 (Random)"

            if episodio == fase_1_end + 1:
                print(f"\n🔄 [Curriculum] PASSAGGIO ALLA FASE 2: PERTURBAZIONE CONTROLLATA (Episodio {episodio})")
                agent.reset_epsilon(0.50)
                agent.reset_learning_rate(0.08)
                agent.epsilon_decay = eps_decay_p2
                agent.alpha_decay = alpha_decay_p2
            elif episodio == fase_2_end + 1:
                print(f"\n🔄 [Curriculum] PASSAGGIO ALLA FASE 3: GENERALIZZAZIONE CASUALE (Episodio {episodio}) [60% Episodi Total]")
                agent.reset_epsilon(0.45)
                agent.reset_learning_rate(0.08)
                agent.min_alpha = 0.05
                agent.epsilon_decay = eps_decay_p3
                agent.alpha_decay = alpha_decay_p3
        else:
            seed_ep = None
            lunghezza_percorso = np.random.randint(10, 21)
            fase_str = "Direct Random"

        env = environment(pathlength=lunghezza_percorso, gamma=0.95, weight_shaping=0.05, dif=agent)
        env.reset(seed=seed_ep)
        done = False
        total_reward = 0.0
        ep_base_step = 0.0
        ep_action_cost = 0.0
        ep_shaping = 0.0
        ep_terminal_bonus = 0.0
        ep_min_dist = env.distanceToEnd
        
        while not done and env.sim_on:
            prev_state, action, reward, next_state, done = env.step(training=True)
            agent.learn(prev_state, action, reward, next_state, done)
            total_reward += reward

            bd = getattr(env, 'last_reward_breakdown', {})
            ep_base_step += bd.get('base_step_reward', 0.0)
            ep_action_cost += bd.get('action_cost', 0.0)
            ep_shaping += bd.get('shaping_reward', 0.0)
            ep_terminal_bonus += bd.get('terminal_bonus', 0.0)
            
            if env.distanceToEnd < ep_min_dist:
                ep_min_dist = env.distanceToEnd

        agent.decay_epsilon()
        agent.decay_learning_rate()
        
        min_path_len = max(1, env.G.pathlength - 1)
        explored_count = len(env.att.explored_nodes)
        wasted_steps = max(0, explored_count - min_path_len)
        eff_ratio = wasted_steps / max(1, explored_count)
        outcome = env.last_outcome if hasattr(env, 'last_outcome') else 'GaveUp'

        rewards_history.append(total_reward)
        base_step_rewards_history.append(ep_base_step)
        action_costs_history.append(ep_action_cost)
        shaping_rewards_history.append(ep_shaping)
        terminal_bonuses_history.append(ep_terminal_bonus)
        q_table_sizes_history.append(len(agent.q_table))
        epsilons_history.append(agent.epsilon)
        alphas_history.append(agent.learning_rate)
        wasted_steps_history.append(wasted_steps)
        efficiency_ratios_history.append(eff_ratio)
        outcomes_history.append(outcome)
        min_dists_history.append(ep_min_dist)
        final_dists_history.append(env.distanceToEnd)
        
        if episodio % log_freq == 0 or episodio == 1:
            print(f"Episodio {episodio:6d}/{num_episodes} [{fase_str}] | Reward: {total_reward:6.1f} | Passi Sprecati: {wasted_steps:2d} | Eff. Ratio: {eff_ratio:4.2f} | Epsilon: {agent.epsilon:.3f} | Alpha: {agent.learning_rate:.3f} | Stati Q: {len(agent.q_table)}")

    return {
        'agent': agent,
        'rewards': rewards_history,
        'base_step_rewards': base_step_rewards_history,
        'action_costs': action_costs_history,
        'shaping_rewards': shaping_rewards_history,
        'terminal_bonuses': terminal_bonuses_history,
        'q_table_sizes': q_table_sizes_history,
        'epsilons': epsilons_history,
        'alphas': alphas_history,
        'wasted_steps': wasted_steps_history,
        'efficiency_ratios': efficiency_ratios_history,
        'outcomes': outcomes_history,
        'min_dists': min_dists_history,
        'final_dists': final_dists_history,
        'is_curriculum': is_curriculum
    }


def save_comparative_posthoc_log(curriculum_res, direct_res, evaluation_trace, num_episodes, timestamp=None):
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    logs_dir = os.path.join("logs", "stats")
    os.makedirs(logs_dir, exist_ok=True)

    timestamp_log = os.path.join(logs_dir, f"log_{timestamp}.txt")
    latest_log = "log_latest.txt"

    lines = []
    lines.append("="*80)
    lines.append("REPORT DI ANALISI A POSTERIORI: ACTIVE DEFENSE RL")
    lines.append("="*80)
    lines.append(f"Timestamp Esecuzione: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Totale Episodi Addestramento: {num_episodes}\n")

    def get_summary(res):
        last_n = max(100, num_episodes // 10)
        rew_last = res['rewards'][-last_n:]
        wasted_last = res['wasted_steps'][-last_n:]
        eff_last = res['efficiency_ratios'][-last_n:]
        outcomes_last = res['outcomes'][-last_n:]

        gave_up_pct = sum(1 for o in outcomes_last if o == 'GaveUp') / len(outcomes_last) * 100
        stuck_pct = sum(1 for o in outcomes_last if o == 'Stuck') / len(outcomes_last) * 100
        target_pct = sum(1 for o in outcomes_last if o == 'Target Reached') / len(outcomes_last) * 100
        defense_success = gave_up_pct + stuck_pct

        return {
            'mean_reward': float(np.mean(rew_last)),
            'std_reward': float(np.std(rew_last)),
            'mean_wasted': float(np.mean(wasted_last)),
            'mean_eff': float(np.mean(eff_last)),
            'gave_up_pct': gave_up_pct,
            'stuck_pct': stuck_pct,
            'target_pct': target_pct,
            'defense_success': defense_success,
            'q_size': len(res['agent'].q_table)
        }

    curr_sum = get_summary(curriculum_res)
    dir_sum = get_summary(direct_res) if direct_res is not None else None

    lines.append("1. CONFRONTO SINTETICO PRESTAZIONI FINALI (ULTIMO 10% EPISODI)")
    lines.append("-" * 80)
    if dir_sum is not None:
        lines.append(f"{'Metrica di Prestazione':38s} | {'Curriculum Learning':20s} | {'Direct Random Training':20s}")
        lines.append("-" * 80)
        lines.append(f"{'Reward Totale Medio (Shaped)':38s} | {curr_sum['mean_reward']:8.2f} ± {curr_sum['std_reward']:5.2f} | {dir_sum['mean_reward']:8.2f} ± {dir_sum['std_reward']:5.2f}")
        lines.append(f"{'Passi Sprecati Attaccante (Media)':38s} | {curr_sum['mean_wasted']:8.2f} nodi        | {dir_sum['mean_wasted']:8.2f} nodi")
        lines.append(f"{'Efficiency Ratio (Eccesso/Totali)':38s} | {curr_sum['mean_eff']:8.2f}           | {dir_sum['mean_eff']:8.2f}")
        lines.append(f"{'Tasso di Successo Difesa (GaveUp+Stuck)':38s} | {curr_sum['defense_success']:8.1f}%           | {dir_sum['defense_success']:8.1f}%")
        lines.append(f"{'  ├─ Resa Pazienza (GaveUp)':38s} | {curr_sum['gave_up_pct']:8.1f}%           | {dir_sum['gave_up_pct']:8.1f}%")
        lines.append(f"{'  └─ Fuga Attaccante (Target Reached)':38s} | {curr_sum['target_pct']:8.1f}%           | {dir_sum['target_pct']:8.1f}%")
        lines.append(f"{'Stati Mappati nella Q-Table':38s} | {curr_sum['q_size']:8d} stati        | {dir_sum['q_size']:8d} stati")
    else:
        lines.append(f"{'Metrica di Prestazione':38s} | {'Curriculum Learning':20s}")
        lines.append("-" * 80)
        lines.append(f"{'Reward Totale Medio (Shaped)':38s} | {curr_sum['mean_reward']:8.2f} ± {curr_sum['std_reward']:5.2f}")
        lines.append(f"{'Passi Sprecati Attaccante (Media)':38s} | {curr_sum['mean_wasted']:8.2f} nodi")
        lines.append(f"{'Efficiency Ratio (Eccesso/Totali)':38s} | {curr_sum['mean_eff']:8.2f}")
        lines.append(f"{'Tasso di Successo Difesa (GaveUp+Stuck)':38s} | {curr_sum['defense_success']:8.1f}%")
        lines.append(f"{'  ├─ Resa Pazienza (GaveUp)':38s} | {curr_sum['gave_up_pct']:8.1f}%")
        lines.append(f"{'  └─ Fuga Attaccante (Target Reached)':38s} | {curr_sum['target_pct']:8.1f}%")
        lines.append(f"{'Stati Mappati nella Q-Table':38s} | {curr_sum['q_size']:8d} stati")
    lines.append("-" * 80 + "\n")

    lines.append("2. ANALISI CRITICA E DINAMICA DEGLI IPERPARAMETRI (ALPHA VS EPSILON)")
    lines.append("-" * 80)
    lines.append("  • Modulazione Differenziata e Coordinata (Alpha vs Epsilon):")
    lines.append("    - Epsilon (Esplorazione) decade progressivamente per spingere l'agente verso l'exploitation greedy.")
    lines.append("    - Alpha (Tasso di Apprendimento Adattivo per Stato) preserva la plasticità sugli stati scoperti di recente.")
    lines.append("  • Ribilanciamento Fasi Curriculum (20% Fase 1 - 20% Fase 2 - 60% Fase 3):")
    lines.append("    - Dedicando il 60% degli episodi totali alla Fase 3 (Generalizzazione Casuale), l'agente Curriculum")
    lines.append("      dispone del budget di episodi necessario per adattare i Q-values alla stocasticità dell'ambiente.")
    if dir_sum is not None:
        if curr_sum['defense_success'] >= dir_sum['defense_success']:
            lines.append(f"  • Risultato Comparativo: Il Curriculum Learning bilanciato supera il Direct Random")
            lines.append(f"    con un Tasso di Successo Difensivo del {curr_sum['defense_success']:.1f}% contro il {dir_sum['defense_success']:.1f}% del Direct Random.")
        else:
            lines.append(f"  • Risultato Comparativo: Il Direct Random registra un Tasso di Successo Difensivo del {dir_sum['defense_success']:.1f}%")
            lines.append(f"    rispetto al {curr_sum['defense_success']:.1f}% del Curriculum, evidenziando il fenomeno di Distribution Shift / Overfitting iniziale.")
    else:
        lines.append(f"  • Risultato Curriculum Learning: Tasso di Successo Difensivo del {curr_sum['defense_success']:.1f}%.")
    lines.append("")

    lines.append("3. ISPEZIONE DELLA Q-TABLE FINALE (CURRICULUM LEARNING)")
    lines.append("-" * 80)
    lines.append("  Formato Stato: <PazienzaBucket(0-4), DistanzaBucket(0-4), NearTrap(0-1)> -> Q[Bait, Loop, Deadend, Wait]")
    for st_tuple, q_vals in sorted(curriculum_res['agent'].q_table.items()):
        q_formatted = ", ".join(f"{v:7.2f}" for v in q_vals)
        best_act = np.argmax(q_vals)
        lines.append(f"  Stato {str(st_tuple):22s} -> Q: [{q_formatted}] | Best Action: {best_act}")
    lines.append("")

    lines.append("4. TRACCIA DELLA SIMULAZIONE DI TEST FINALE (EVALUATION - REWARD BREAKDOWN)")
    lines.append("-" * 135)
    phi_next_lbl = "Phi(s')"
    lines.append(f"{'Turno':5s} | {'Nodo Attaccante':25s} | {'Stato MDP':26s} | {'Azione Q':22s} | {'BaseRew':7s} | {'Cost':6s} | {'Phi(s)':7s} -> {phi_next_lbl:7s} | {'Shaping':7s} | {'TotalRew':8s} | {'Pazienza':8s}")
    lines.append("-" * 135)
    for tr in evaluation_trace:
        base_r = tr.get('base_step_reward', 0.0)
        cost_r = tr.get('action_cost', 0.0)
        phi_p = tr.get('phi_prev', 0.0)
        phi_n = tr.get('phi_next', 0.0)
        shap_r = tr.get('shaping_reward', 0.0)
        tot_r = tr.get('reward', 0.0)
        lines.append(
            f"Turno {tr['turn']:2d} | Nodo {tr['node']:2d} [{tr['node_name']:16s}] | {str(tr['state']):26s} | {tr['action_name']:22s} | "
            f"{base_r:7.2f} | {cost_r:6.2f} | {phi_p:7.2f} -> {phi_n:7.2f} | {shap_r:7.2f} | {tot_r:8.2f} | {tr['patience']:8.1f}"
        )
    lines.append("-" * 135 + "\n")

    log_content = "\n".join(lines)
    with open(timestamp_log, "w", encoding="utf-8") as f:
        f.write(log_content)
    with open(latest_log, "w", encoding="utf-8") as f:
        f.write(log_content)

    print(f"\n📄 Report di analisi salvato con successo in '{timestamp_log}' e '{latest_log}'")


def cleanup_root_directory():
    stray_files = ["log_latest", "convergence_latest", "rewardpie_latest", "training_convergence.png", "simulazione_step_0_inizio.png"]
    for f in stray_files:
        if os.path.exists(f):
            try:
                os.remove(f)
            except Exception:
                pass

    if os.path.exists("logs"):
        os.makedirs(os.path.join("logs", "convergence"), exist_ok=True)
        os.makedirs(os.path.join("logs", "rewardpie"), exist_ok=True)
        os.makedirs(os.path.join("logs", "stats"), exist_ok=True)
        os.makedirs(os.path.join("logs", "simulazione"), exist_ok=True)
        
        for f in os.listdir("logs"):
            f_path = os.path.join("logs", f)
            if os.path.isfile(f_path):
                if f.startswith("convergence_"):
                    os.rename(f_path, os.path.join("logs", "convergence", f))
                elif f.startswith("rewardpie_"):
                    os.rename(f_path, os.path.join("logs", "rewardpie", f))
                elif f.startswith("log_"):
                    os.rename(f_path, os.path.join("logs", "stats", f))
                elif f.startswith("simulazione_step_"):
                    os.rename(f_path, os.path.join("logs", "simulazione", f))


def main():
    chosen_mode, skip_direct = select_training_mode()
    cfg = PRESETS[chosen_mode]

    NUM_EPISODI = cfg['episodes']
    eps_decay = cfg['epsilon_decay']
    alpha_decay = cfg['alpha_decay']
    log_freq = cfg['log_freq']

    timestamp_run = datetime.now().strftime('%Y%m%d_%H%M%S')

    print(f"\n🚀 Avvio Esperimento: Modalità {cfg['name']}")

    curriculum_res = run_training_session('curriculum', NUM_EPISODI, eps_decay, alpha_decay, log_freq)

    if not skip_direct:
        print("\n" + "="*70)
        print("🚀 AVVIO ADDESTRAMENTO: ADDESTRAMENTO DIRETTO RANDOM")
        print("="*70)
        direct_res = run_training_session('direct_random', NUM_EPISODI, eps_decay, alpha_decay, log_freq)
    else:
        print("\n⏩ Addestramento Direct Random saltato dall'utente per velocizzare l'esecuzione.")
        direct_res = None

    save_comparative_convergence_plot(
        curriculum_res, direct_res,
        timestamp=timestamp_run
    )

    save_reward_pie_chart(
        curriculum_res, direct_res,
        timestamp=timestamp_run
    )

    print("\n" + "="*50)
    print("INIZIO SIMULAZIONE DI VALUTAZIONE FINALE (AGENT CURRICULUM)")
    print("="*50)

    lunghezza_test = 20
    dif_eval = curriculum_res['agent']
    dif_eval.epsilon = 0.0
    env_test = environment(pathlength=lunghezza_test, gamma=0.95, weight_shaping=0.05, dif=dif_eval)
    env_test.reset()
    done = False

    step_sim = 0
    total_test_reward = 0.0

    action_names = {
        0: "Esca (Bait)", 
        1: "Loop", 
        2: "Vicolo Cieco (Deadend)", 
        3: "Nessuna Azione / Wait"
    }

    logs_sim_dir = os.path.join("logs", "simulazione")
    os.makedirs(logs_sim_dir, exist_ok=True)

    env_test.G.save_graph_png(os.path.join(logs_sim_dir, "simulazione_step_0_inizio.png"), attacker_node=env_test.att.current_node, attacker_patience=env_test.att.patience)
    evaluation_trace = []

    while not done and env_test.sim_on:
        step_sim += 1
        att_node = env_test.att.current_node
        node_name = env_test.G.G.nodes[att_node]['name']
        curr_state = env_test.getCurrentState()
        
        prev_state, action, reward, next_state, done = env_test.step(training=False)
        chosen_action = action
        total_test_reward += reward

        bd = getattr(env_test, 'last_reward_breakdown', {})
        trace_step = {
            'turn': step_sim,
            'node': att_node,
            'node_name': node_name,
            'state': curr_state,
            'action': chosen_action,
            'action_name': action_names.get(chosen_action, 'Sconosciuta'),
            'reward': reward,
            'patience': env_test.att.patience,
            'base_step_reward': bd.get('base_step_reward', 0.0),
            'action_cost': bd.get('action_cost', 0.0),
            'phi_prev': bd.get('phi_prev', 0.0),
            'phi_next': bd.get('phi_next', 0.0),
            'shaping_reward': bd.get('shaping_reward', 0.0)
        }
        evaluation_trace.append(trace_step)
        
        print(f"\n--- TURNO {step_sim} ---")
        print(f"📍 Posizione Attaccante: Nodo {att_node} [{node_name}]")
        print(f"📊 Stato MDP: Bucket_Pazienza={curr_state[0]}, Bucket_Distanza={curr_state[1]}, Near_Trap={curr_state[2]}")
        print(f"🛡️  Azione scelta dalla Q-Table: {action_names.get(chosen_action, 'Sconosciuta')} (Azione {chosen_action})")
        print(f"💥 Reward di questo turno (Shaped): {reward:.2f} [Base: {bd.get('base_step_reward', 0.0):.2f}, Cost: {bd.get('action_cost', 0.0):.2f}, Shaping: {bd.get('shaping_reward', 0.0):.2f}]")
        print(f"😡 Pazienza REALE dell'attaccante: {env_test.att.patience:.1f}")
        print(f"🗺️  Frontiera attuale dell'A*: {[n[2] for n in env_test.att.frontier]}")

    env_test.G.save_graph_png(os.path.join(logs_sim_dir, f"simulazione_step_{step_sim}_finale.png"), attacker_node=env_test.att.current_node, attacker_patience=env_test.att.patience)

    print("\n" + "="*50)
    print("SIMULAZIONE TERMINATA")
    print("="*50)
    print(f"🏆 Reward Totale accumulato: {total_test_reward:.2f}")
    print(f"🔍 Nodi totali esplorati dall'attaccante: {len(env_test.att.explored_nodes)}")

    save_comparative_posthoc_log(curriculum_res, direct_res, evaluation_trace, NUM_EPISODI, timestamp=timestamp_run)
    cleanup_root_directory()


if __name__ == "__main__":
    main()
