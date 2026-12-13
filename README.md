# Learn-Vs-Search

A comparative study of two ways to play Connect-4: an agent that **learns** the game
purely from experience, and an agent that **searches** for the best move by reasoning
ahead. Both are built from scratch in plain Python and pitted against each other on
tic-tac-toe and scaled Connect-4 boards.

- **Learn** — tabular **Q-learning**, trained only through self-play. It starts knowing
  nothing and builds a table of how good each move is in each position by playing games
  against itself.
- **Search** — depth-limited **minimax with alpha-beta pruning**, the classic adversarial
  search algorithm. It never "learns"; it looks a fixed number of moves ahead every time.

## The research question

> **How many self-play games does the Q-learning agent need before it can match
> depth-limited minimax?**

Minimax always works, so even if the learner never catches up, that is a measurable
result: the learner needed more than N games to reach depth-d search, and the logged
experiments show why.

## Results at a glance

Net score = win% minus loss% against minimax (0 = even match), measured at the end of
training (100,000 games for tic-tac-toe, 500,000 for each Connect-4 board).

| Board | vs depth | Win / Draw / Loss | Net score |
|-------|----------|-------------------|-----------|
| Tic-tac-toe | 9 (perfect) | 0 / 200 / 0 | 0% (best possible: all draws) |
| Tic-tac-toe | 1 and 2 | 181 / 19 / 0 and 92 / 108 / 0 | +90.5% and +46% |
| Connect-4 5×4 | 2 / 4 / 6 | 31/95/74, 27/98/75, 26/90/84 | −21.5% / −24% / −29% |
| Connect-4 5×5 | 2 / 4 | 13/12/75, 5/8/87 | −62% / −82% |

- **Tic-tac-toe** is learned perfectly after roughly 30,000 self-play games; the table
  holds 4,513 of the 4,520 non-terminal positions.
- **5×4** improves steadily (−40.5% to −21.5% against depth 2) but is still behind search,
  and the curves were still rising at 500,000 games.
- **5×5** shows no improvement: the table grows about 6.7× (0.4M to 2.7M states) but covers
  only about 0.0003% of possible configurations, so strength stays flat. Coverage, not
  memory, is the limit of a tabular learner.
- **Alpha-beta** returns the same move as plain minimax with about 97% fewer positions
  searched at depth 7.

Each point uses 100–200 evaluation games from a single training run, so differences of a
few percentage points are within noise; the conclusions rest on the large gaps and the
trends across checkpoints.

## The boards

The same game engine runs three boards, so the same agents can be compared as the game
grows.

| Board | Size | Possible configurations (3^cells) | Role |
|-------|------|-----------------------------------|------|
| **Tic-tac-toe** | 3×3 | 19,683 | A solved game: full-depth minimax is perfect, and a trained learner should stop losing. |
| **Connect-4 (small)** | 5×4 | ≈ 3.5 billion | Real Connect-4 mechanics (gravity, four-in-a-row, diagonals) on a board small enough to train quickly. |
| **Connect-4 (main)** | 5×5 | ≈ 850 billion | The main experiment board: rich tactics, but already too large to cover. |

Four-in-a-row wins on every Connect-4 board. The larger 6×5 and standard 7×6 boards
(about 4.5 trillion reachable positions for 7×6) are out of scope: their state space is too
large for a lookup table and would need a neural network instead.

## How it works

### One engine, many agents

Everything hinges on one small idea: **agents never know which board they are playing.**
Every board satisfies a single `Game` interface, so the search and learning code is
written *once* and runs on all three boards unchanged.

```
Game  (what every board provides)                Agent  (what every player provides)
  legal_moves()   -> list of integer moves          choose(game) -> one legal move
  apply(move)     -> a NEW game state
  winner()        -> P1 / P2 / None               Implementations:
  current_player()                                   RandomAgent
  state_key()     -> hashable Q-table key            MinimaxAgent(depth)
  is_terminal() / is_draw()                          QLearningAgent(qtable)
                                                     HumanAgent
```

- **A move is always a plain integer** — a cell index for tic-tac-toe, a column for
  Connect-4 — so no agent ever special-cases a board.
- **Boards are immutable**: `apply(move)` returns a *new* game instead of changing the
  current one, which removes the "forgot to undo that move" class of bugs from the search
  and learning loops.

![System architecture](figures/architecture.png)

### Minimax with alpha-beta pruning

The search agent is negamax (minimax written as one function, with the sign flipping at
each level) with optional alpha-beta pruning and a depth limit.

- `depth=None` searches to the end of the game, so it plays tic-tac-toe perfectly; an
  integer limits how many moves ahead it looks (Easy, Medium and Hard in the UI are depths
  2, 4 and 6).
- At the depth limit a position scores zero, so a depth-d agent only sees forced wins and
  losses inside its horizon. There is no hand-written positional heuristic.
- Pruning never changes the chosen move; it only skips branches that cannot matter. The
  agent counts the positions it examines, which is the data behind the efficiency graph.
- With a seed, it picks randomly among equally good moves so evaluation games vary.

### Tabular Q-learning

The learner's whole "brain" is a dictionary `Q[position][move]`; unseen entries are 0
("no opinion").

- **Epsilon-greedy:** while training, play a random move with probability ε, otherwise the
  best known move. Exploration is switched off when evaluating or playing.
- **Update:** `Q ← Q + α · (target − Q)`. If the move ends the game, the target is +1 for a
  win and the draw reward (0) for a draw; otherwise it is `γ · (−value of the next
  position)`.
- **The minus sign** is the two-player part: the next position belongs to the opponent, so
  whatever is good for them is equally bad for the mover.
- **Self-play:** one agent plays both sides and learns from both, with no outside data.
- Defaults: α = 0.1, γ = 1.0, ε = 0.1, draw reward 0.

### Symmetry folding

A Connect-4 board and its left-right mirror have the same value. With `--fold`, a position
and its mirror share one table entry (moves are mirrored too), so each fact is learned once
and the table is smaller. On 5×5 this saved only about 10%, because with so little of the
game covered, mirror pairs rarely both appear. Folded tables record that in their metadata,
so they reload the same way they were trained.

### Fair evaluation

Going first is an advantage, so every evaluation alternates seats exactly 50/50 and logs
results per seat as well as in total. The learner always plays greedily when evaluated.
(Training is self-play, so one agent already plays both seats.)

## Figures

Drawn by `plot.py` from the logged CSVs (so experiments run once and plots can be redrawn
at any time). `experiment.py` draws them automatically at the end of a run.

- **Learning curve** — win/draw/loss rate vs. minimax as training progresses; answers the
  research question.
- **Net score** and **outcome mix** — strength and the win/draw/loss shares over training.
- **Depth scaling** — how the finished learner holds up as the searcher looks deeper.
- **Per-seat / first-move advantage** — first-mover vs. second-mover results.
- **Coverage** — table size over training, and strength against table size.
- **Board comparison** — the final result on each board side by side.
- **Alpha-beta efficiency** — positions searched by plain minimax vs. alpha-beta by depth.
- **Hyperparameter sweep** — how the learning rate affects convergence.

![Board comparison](figures/board_comparison.png)

## Interfaces

Two viewers sit on top of the finished agents. They load a trained table and call each
agent's `choose(game)`; no game rules or AI live in them.

- **Web interface** (Flask, runs locally): human vs minimax, human vs Q-learner, and
  Q-learner vs minimax / random watch modes, with board and search-depth selectors, a
  restart button, and a Results page that shows the generated graphs.
- **Pygame window** (`ui.py`) and a **terminal player** (`play.py`).

| Menu | Game | Results page |
|------|------|--------------|
| ![Menu](screenshots/menu.png) | ![Game](screenshots/game_5x4.png) | ![Graphs](screenshots/graphs_page.png) |

## Getting started

Requires **Python 3.12**.

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate         # Windows (use: source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
pytest                          # run the correctness tests
```

### Running it

```bash
# Train a Q-table by self-play (saved to qtable_<board>.pkl.gz at the end of the run)
python train.py --board 5x4 --games 500000
python train.py --board 5x4 --games 500000 --resume     # keep training the saved table
python train.py --board 5x5 --games 500000 --fold       # fold mirror positions (5x5)
python train.py --board ttt --games 150000 --validate   # also test against minimax

# Experiment: train a fresh agent, test it against minimax at checkpoints, log CSV, draw graphs
python experiment.py --board 5x4 --games 500000 --depths 2,4,6 --eval-games 200

# Cross-board comparison and alpha-beta efficiency figures
python plot.py --compare logs/ttt.csv logs/5x4.csv logs/5x5.csv
python plot.py --alpha-beta 5x4

# Play it
python web/server.py     # then open http://127.0.0.1:5000
python ui.py             # Pygame window
python play.py --board ttt --x human --o minimax
```

Boards: `ttt`, `5x4`, `5x5`. A table is only written when a training run finishes. The
web interface loads `qtable_<board>.pkl.gz` from the project folder; if a board has no
table yet, the Q-learner falls back to a random player until you train one.

## Project layout

```
games/        board engines — the Game interface (base.py) and each board
agents/       the players: random, minimax, q-learning, human
tests/        hand-checked correctness tests (run with pytest)
train.py      run self-play training; produces a Q-table file
experiment.py train + evaluate against minimax at checkpoints; logs CSV and draws graphs
plot.py       draws every figure from the CSV logs
sweep.py      hyperparameter sweeps (e.g. learning rate)
play.py       play in the terminal
ui.py         Pygame viewer over the agents
web/          local browser interface (Flask server + HTML/CSS/JS)
logs/         experiment results (CSV)
figures/      generated graphs (PNG)
screenshots/  screenshots of the web interface
```

## Trained tables

Trained Q-tables are **not** stored in git history — they are large binary files that
would bloat the repository. Instead:

- code, logs (CSV) and generated figures live in git;
- trained tables (`qtable_*.pkl.gz`, gzip-compressed) are git-ignored; train your own with
  the commands above, or distribute them as **GitHub Release** assets.
