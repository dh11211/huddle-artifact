# Huddle

Huddle is a doubly oblivious retrieval store in an Intel SGX enclave. This folder holds the enclave and host source of the
evaluated build, a native build of the store logic with a Python simulator of the design, small test stores, the generator of the
evaluated Amazon store, and the scripts that draw Figs. 2 and 3. It is a research prototype.

## Requirements

- Native test: `clang++` (C++17; set `CXX=g++` to use g++) and Python 3.
- Enclave: an Intel CPU with SGX and flexible launch control, the in-kernel driver (`/dev/sgx_enclave`), and either Docker or the
  Intel SGX SDK 2.29 with its runtime, `gcc`, `make`, `patch` and Python 3 with numpy. The small stores fit in 16 GB; the evaluated
  store needs about 75 GB at one worker and 62 GB at seven. The paper's numbers come from a Xeon E-2288G (8 cores, SGXv1).
- Figures: Python 3 with matplotlib.

## Build (about 5 minutes)

```bash
docker build -t huddle-sgx docker/
docker run --rm --user $(id -u):$(id -g) -v $PWD:$PWD -w $PWD huddle-sgx scripts/build.sh
```

On a host with the SDK, run `scripts/build.sh` directly. It builds `ed`, the evaluated binary; `e`, the same store with the test
hooks the checks read; `eq`, which adds trace markers (`scripts/qtrace.patch`); and `load` and `load_pad`, which add the open-loop
load driver and a switch that pads every read to width 4096 (`scripts/load.patch`). Each addition compiles only under its own flag.

## Run

Each stage ends with `CHECK PASS <stage>` and exit 0, or names the failing case and exits 1. Stages run in the image when it exists;
`HD_HOST=1` runs them on the host. Outputs go to `results/`.

| Command | What it shows | Time |
|---|---|---|
| `cd native && python3 test_events.py native` | The store logic, built natively, replays nine small streams under each growth rule at one and seven workers, and each of the 36 event logs equals the simulator's line by line. Every out-of-order maintenance call is refused. Last line `EVENT_TEST PASS`. | 1 min |
| `scripts/run_stages.sh correct` | Replays with deletes and list deletes at one and seven workers. Every entity with a delete, up to 4,000 updated entities and 1,000 others are read back and compared with the model, and a reference check recomputes queried answers in the clear. The deployed build `ed` refuses all 20 test hooks and applies 20,000 updates. | 30 min |
| `scripts/run_stages.sh qtrace` | Whole-read traces (§IV): every entity is queried under both growth rules, at one and seven workers and two read widths each. Each query's host trace is R's chunks, the shortlist network, ten slot passes and ten payload reads, then the merge, and it is the same whatever the entity holds. | 25 min |
| `scripts/run_stages.sh load` | The open-loop driver (§V-E) on the small stores: Poisson arrivals at one and seven workers, and a run that pads every read to width 4096 (§V-F). Each run finishes its schedule with 0 wrong answers on read-back. | 10 min |

## Evaluated store

The Amazon store is built from the 0-core ratings of Amazon Reviews 2023 (`Books.csv.gz`,
https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/0core/rating_only/Books.csv.gz):

```bash
export STREAM_DIR=$HOME/huddle_stream STATES_DIR=$HOME/huddle_states
cd native && python3 make_states.py $STREAM_DIR /path/to/Books.csv.gz $STATES_DIR cohort:100000:500:8
STATE=$STATES_DIR/u_100000_500.state ../scripts/run_stages.sh setup_eval
```

`make_states.py` replays the time-ordered stream to boundary 500 with C = 10^5 (one core, under an hour) and writes the store and
its next eight epochs of updates. `setup_eval` runs setup and the re-randomization pass at one and seven workers (about 2 h 20 min,
§V-A). `load_eval`, with `STATE`, `RATE` (queries per second), `NQ` (queries) and `WORKERS` (1 or 7) set, runs the load driver on the
store, and `scripts/summarize_load.py results/runs/le_1` prints its latency quantiles. `native/make_small.py OUT` regenerates
`fixtures/small/deletes.state` and `l_deletes.state` byte for byte.

`figures/plot_width.py` (Fig. 2, §V-D) and `figures/plot_load.py` (Fig. 3, §V-E) draw from the run summaries in `figures/data/` and
write the PDFs and their points to `figures/out/`.

## Layout

| Folder | Contents |
|---|---|
| `enclave/` | Enclave and host source. `Enclave/bench_h3b.cpp` holds the ecalls, `Enclave/h3f.inc` the store logic, `Enclave/setup_a.inc` the admission checks, `Enclave/hd_circuit_oram.cpp` the doubly oblivious Circuit ORAM; `App/` is the host side. |
| `scripts/` | `build.sh`, `run_stages.sh`, the two patches, `summarize_load.py`, and `tlock.c`, which redirects the host app's lock file on the host |
| `checks/`, `native/` | Checkers of `correct` and `qtrace`; the native build, simulator, test and store generators |
| `fixtures/` | Small stores for `correct` and `load`, and the two query states of `qtrace` |
| `figures/` | Plot scripts and their data |
