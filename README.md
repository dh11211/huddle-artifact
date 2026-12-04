# Huddle

Code for the paper "Huddle: Oblivious Vector Search with Dynamic Volume Hiding in SGX". Huddle is a
doubly oblivious retrieval store in an Intel SGX enclave. This is a research prototype and is not ready for production use.

## What is here

| Folder | Contents |
|---|---|
| `enclave/` | Enclave and host source of the design in the paper. It ranks the candidates of the unsorted region on their full vectors (§III-C), and the timed reads of §V ranked them by code score (§V-A). `Enclave/h3f.inc` holds the store logic, `Enclave/hd_circuit_oram.cpp` the doubly oblivious Circuit ORAM, `App/` the host side. |
| `native/` | A native build of the store logic, a Python simulator of the design, and the test store generators |
| `fixtures/` | Small test stores |
| `scripts/`, `checks/`, `docker/` | Build, run and check scripts, and the build image |
| `figures/` | Plot scripts for Figs. 2 and 3 and the rows of the run summaries they read |

Not here: the single-query scan and the non-private read that the paper compares against (their measured times are in
`figures/data/`), the recall runs of §V-G, and scripts that build Tables I to IV (`native/sim_events.py` simulates the
growth rules and the width-history attack behind Table I).

## Requirements

- Without SGX: Python 3 with matplotlib, and `clang++` or `g++` (C++17; set `CXX=g++`).
- With SGX: an Intel CPU with SGX and flexible launch control, `/dev/sgx_enclave`, and either Docker or Intel SGX SDK 2.29
  with `gcc`, `make`, `patch` and Python 3 with numpy. The small stores fit in 16 GB. The evaluated store needs about 75 GB
  on one worker and 62 GB on seven. The paper's numbers are from a Xeon E-2288G (8 cores, SGXv1).

## Without SGX (about 2 minutes)

```bash
(cd native && python3 test_events.py native)
```

Replays nine small streams under each growth rule on one and seven workers. All 36 event logs equal the simulator's line by
line and every out-of-order maintenance call is refused. The last line is `EVENT_TEST PASS`.

```bash
(cd figures && python3 plot_width.py && python3 plot_load.py)
```

Draws Figs. 2 and 3 from the run summaries and writes the plots and their points to `figures/out/`.

## With SGX

Build (about 5 minutes):

```bash
docker build -t huddle-sgx docker/
docker run --rm --user $(id -u):$(id -g) -v $PWD:$PWD -w $PWD huddle-sgx scripts/build.sh
```

With the SDK on the host, run `scripts/build.sh` and prefix the stages below with `HD_HOST=1`.

Each stage ends with `CHECK PASS <stage>` and exit status 0, or names the failing case and exits 1. Outputs go to `results/`.

| Command | What it checks | Time |
|---|---|---|
| `scripts/run_stages.sh correct` | Answers after deletes and list deletes, on one and seven workers, against the model and a clear-text reference. The deployed build refuses the test hooks. | 30 min |
| `scripts/run_stages.sh qtrace` | §IV: each query's host trace has the same form whatever the entity holds, for every entity, both growth rules, one and seven workers. | 25 min |
| `scripts/run_stages.sh load` | The open-loop driver of §V-E and the padded read of §V-F on the small stores. Each run finishes its schedule with no wrong answer on read-back. These timings are not the paper's. | 10 min |

## Evaluated store (optional, about 3.5 hours and 75 GB)

Download `Books.csv.gz` (0-core ratings, Amazon Reviews 2023):
https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/0core/rating_only/Books.csv.gz

```bash
export STREAM_DIR=$HOME/huddle_stream STATES_DIR=$HOME/huddle_states
cd native && python3 make_states.py $STREAM_DIR /path/to/Books.csv.gz $STATES_DIR cohort:100000:500:8
STATE=$STATES_DIR/u_100000_500.state ../scripts/run_stages.sh setup_eval
```

`make_states.py` takes under an hour on one core. `setup_eval` runs the setup of §V-A on one and seven workers (about
2 h 20 min). To measure one point of Fig. 3, set `STATE`, `RATE` (queries per second, the multiple times the knee in the
figure's caption), `NQ` (number of queries) and `WORKERS` (1, 2, 4 or 7), then:

```bash
scripts/run_stages.sh load_eval
scripts/summarize_load.py results/runs/le_1    # le_7 for seven workers
```

The times at two and four workers in §V-C and §V-D use a build that also admits those worker counts.
`scripts/workers_2_4.py` changes six lines: the shard division by 2 and 4, and the two-tier read's settings per shard. The
build also reserves a few more ORAM node versions for the larger trees. Every other build is unchanged.

```bash
scripts/build.sh load24
scripts/run_stages.sh load24    # small stores at two and four workers, about 5 minutes
```

`load_eval` then takes `WORKERS=2` or `4`.
