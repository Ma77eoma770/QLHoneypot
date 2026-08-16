# Active Defense: Dynamic Graph Adversarial Generation

Sistema di **Active Defense (Honeypot/Tarpit Dinamico)** basato su **Reinforcement Learning (Tabular Q-Learning)**. Il sistema altera la topologia di un grafo in tempo reale tramite perturbazioni difensive (*Esca/Bait*, *Loop*, *Vicolo Cieco/Deadend*) per massimizzare il logoramento computazionale, temporale e mnemonico di un attaccante autonomo basato su ricerca $A^*$ (*Focused Crawler* a razionalità limitata).

---

## Struttura del Progetto

Il progetto è organizzato in modo modulare con il codice sorgente contenuto nella cartella `src/`:

```text
AIproj/
├── src/                          # Codice sorgente principale (Core Modules)
│   ├── __init__.py               # Inizializzazione package Python
│   ├── attaccante.py             # Agente Attaccante (Focused Crawler A* con decay pazienza)
│   ├── difensore.py              # Agente Difensore (Tabular Q-Learning con State Aggregation)
│   ├── environment.py            # Ambiente MDP con Potential-Based Reward Shaping (Ng et al.)
│   ├── grafo.py                  # Generatore di grafi stratificati e motore di rendering HD
│   └── main.py                   # Modulo principale di addestramento e valutazione
├── logs/                         # Cartella contenente i log e i grafici generati
│   ├── convergence/              # Grafici di convergenza ad alta risoluzione (.png)
│   ├── rewardpie/                # Grafici a torta della scomposizione reward (.png)
│   ├── simulazione/              # Snapshot del grafo passo-passo durante la valutazione (.png)
│   └── stats/                    # Report di analisi a posteriori (.txt)
├── Dockerfile                    # Configurazione per la creazione del container Docker
├── docker-compose.yml            # Orchestrazione container Docker e mount volumi
├── .dockerignore                 # File esclusi dal contesto Docker
├── .gitignore                    # Configurazione Git per ignorare file temporanei/log
├── requirements.txt              # Dipendenze Python del progetto
├── main.py                       # Wrapper entrypoint alla radice per esecuzione rapida
└── README.md                     # Documentazione ufficiale del progetto
```

---

## Guida Rapida all'Esecuzione

È possibile eseguire il progetto sia **in locale** che tramite **Docker / Docker Compose**.

### Opzione 1: Esecuzione Locale (Python)

#### 1. Prerequisiti
Assicurati di avere installato **Python 3.9+** ed `pip`.

#### 2. Installazione delle dipendenze
Crea un ambiente virtuale e installa le librerie necessarie:

```bash
# Creazione e attivazione virtualenv
python3 -m venv .venv
source .venv/bin/activate   # Su Linux/macOS
# .venv\Scripts\activate    # Su Windows

# Installazione dipendenze
pip install -r requirements.txt
```

#### 3. Avvio dell'Addestramento
Puoi avviare l'addestramento direttamente tramite l'entrypoint della radice:

```bash
# Esecuzione rapida (Modalità Small - 5.000 episodi, saltando l'addestramento Direct Random)
python main.py -m small -s

# Esecuzione completa (Modalità Medium - 25.000 episodi)
python main.py -m medium

# Esecuzione estesa (Modalità Large - 100.000 episodi)
python main.py -m large
```

In alternativa, se non vengono specificati argomenti da riga di comando, il programma avvierà un **menu interattivo**:

```bash
python main.py
```

---

### Opzione 2: Esecuzione tramite Docker e Docker Compose (Consigliata)

Un'immagine Docker preconfigurata consente di eseguire immediatamente l'applicazione in qualsiasi ambiente isolato, senza dover configurare dipendenze o librerie grafiche sul sistema ospitante.

#### 1. Esecuzione Automatica Predefinita (Default)

Se vuoi avviare rapidamente l'addestramento automatico predefinito (modalità `small` a 5.000 episodi) in un solo comando non-bloccante:

```bash
# Build ed esecuzione automatica predefinita
docker compose up --build
```

#### 2. Esecuzione Interattiva con Menu a Schermo (`-i`)

Se vuoi scegliere a schermo la modalità di addestramento (`small`, `medium`, `large`) ed i parametri tramite il menu interattivo:

```bash
# Avvio del menu interattivo a schermo
docker compose run --rm active-defense -i
```

#### 3. Esecuzione con argomenti diretti via Docker Compose

Se desideri specificare la modalità direttamente da riga di comando:

```bash
# Esecuzione diretta in modalità Medium (25.000 episodi)
docker compose run --rm active-defense -m medium

# Esecuzione diretta in modalità Large saltando il Direct Random
docker compose run --rm active-defense -m large -s
```

#### 4. Build ed Esecuzione manuale con Docker CLI

```bash
# Build dell'immagine Docker
docker build -t active-defense .

# Esecuzione del menu interattivo con Docker CLI
docker run -it --rm -v $(pwd)/logs:/app/logs active-defense -i

# Esecuzione diretta non-interattiva
docker run --rm -v $(pwd)/logs:/app/logs active-defense -m small -s
```

---

## Opzioni da Riga di Comando (CLI)

Il punto di ingresso `main.py` accetta i seguenti argomenti:

| Flag | Esteso | Opzioni | Descrizione |
| :--- | :--- | :--- | :--- |
| `-m` | `--mode` | `small`, `medium`, `large` | **small**: 5.000 episodi (test rapido)<br>**medium**: 25.000 episodi (bilanciato)<br>**large**: 100.000 episodi (esteso) |
| `-s` | `--skip-direct` | *Flag presente/assente* | Salta l'addestramento *Direct Random Training* per velocizzare l'esecuzione mantenendo solo il *Curriculum Learning*. |
| `-i` | `--interactive` | *Flag presente/assente* | Forza il menu di selezione interattiva a schermo. |

---

## Risultati e Dove Trovarli

Tutti gli output generati dall'esperimento vengono organizzati e salvati nelle seguenti posizioni:

1. **`log_latest.txt`** (e in `logs/stats/log_YYYYMMDD_HHMMSS.txt`):
   - Report completo di analisi a posteriori contenente:
     - Tabella comparativa delle prestazioni (Reward medio, Passi sprecati, Efficiency Ratio, Tasso di successo difensivo).
     - Ispezione completa della **Q-Table** finale.
     - Traccia passo-passo della simulazione di test con scomposizione dettagliata dei reward per ogni turno.

2. **`convergence_latest.png`** (e in `logs/convergence/convergence_YYYYMMDD_HHMMSS.png`):
   - Grafico a 5 subplot contenente:
     - Confronto della curva di convergenza del Reward Totale (Media Mobile e Deviazione Standard).
     - Andamento dei Passi Sprecati dall'attaccante.
     - Efficiency Ratio.
     - Dimensione della Q-Table (numero di stati mappati).
     - Decadimento dei parametri $Epsilon$ e $Alpha$.

3. **`rewardpie_latest.png`** (e in `logs/rewardpie/rewardpie_YYYYMMDD_HHMMSS.png`):
   - Grafico a torta che illustra la scomposizione percentuale dei reward (*Base Step Reward*, *Costo Azioni*, *Reward Shaping*, *Bonus Terminale*).

4. **`logs/simulazione/`**:
   - Immagini ad alta risoluzione del grafo topologico ad ogni turno di simulazione (`simulazione_step_0_inizio.png`, `simulazione_step_N_finale.png`).
   - Evidenzia in tempo reale la posizione dell'attaccante (cerchio rosso) e la sua pazienza residua.
