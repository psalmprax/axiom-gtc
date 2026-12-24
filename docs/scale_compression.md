# Trained byte model compression

Run from the repository root with a supported x86 CPU, NumPy and a C compiler.

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/bench_scale_compression.py --repeats 2
```

[Two CPU runs](../benchmarks/results/scale_compression.json) record the
training settings, exact input digests, model sizes, quality and latency.
The single-run command retains its list output. For repeated runs the
top-level `admitted_every_run` decision requires the same model, training
settings and input windows in every trial. Each candidate must pass all
documents in every trial. No runtime default is changed.

## What qualifies

Each evaluation must contain at least two documents. Each document
contributes up to 20 windows and must supply at least 15 distinct complete
windows. A scored window found in the training bytes or repeated across
evaluation documents invalidates the run before training begins.

The dense and compressed models must both outperform the most frequent
label in each scored document on next-byte accuracy. Their negative log
likelihood must beat the add-one-smoothed byte distribution from training.
These are minimal checks against constant or context-free predictions.
Agreement alone can reward matching a model that always predicts a space.
The compression criteria remain 98% or greater top-choice agreement, at
most 0.005 extra nats per byte, fewer stored weight bytes, median paired
speed of at least 1.25× and no 95th-percentile latency regression.

## Results and limitations

The 256-wide four-layer model uses 400 updates with a learning rate of
0.0005. The earlier 60-update configuration produced one distinct top
prediction on packed_decode_resolution.md. I compared two learning rates
at 400 updates using the three existing evaluation documents. Those
documents therefore served as development data. The fourth document,
byte_and_continuous.md, was added after the selection. It comes from the
same technical domain. Each document contributes 960 labels.

| Document | Dense accuracy | Distinct top choices | INT8 agreement | INT8 speed, run 1 | Run 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| validated_routes.md | 27.40% | 33 | 100% | 1.325× | 1.376× |
| packed_decode_resolution.md | 23.75% | 35 | 99.17% | 1.236× | 1.349× |
| optimal_design_packed_network.md | 24.27% | 31 | 99.27% | 1.262× | 1.366× |
| byte_and_continuous.md | 24.06% | 40 | 99.58% | 1.263× | 1.378× |

INT8 stored 2,348,032 bytes against 8,962,048 in dense mode. The larger
model passed the absolute prediction checks. Its INT8 result on the second
document missed the speed requirement in run 1. No candidate qualified
across both runs at either width. These results concern a small CPU
byte model on a shared AMD EPYC host. GPU and large pretrained model
performance remain unmeasured.
