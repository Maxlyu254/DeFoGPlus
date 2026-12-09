# QM9 structural-prior results

Run the analysis on Campus Cluster. The inputs are the three completed QM9
batch directories in scratch, including the active B1 seed-1 continuation
under batch 3. The output directory defaults to this directory.

```bash
root=/scratch/xinyan14/motiflow-experiments
batches=(
  "$root/qm9-batch1/batch1-ready-20261026"
  "$root/qm9-batch2/batch2-retry-20261029"
  "$root/qm9-batch3/batch3-matrix-20261108"
)
python experiment_results/analyze_qm9.py \
  --curves "${batches[@]}" \
  --statistics "${batches[@]}" \
  --table-seeds 0 \
  --composition-backup "$root/qm9-batch1/seed0-composition-backup-11846896" \
  --output-dir experiment_results
```

Use Python 3.9 or newer with Matplotlib 3.7 or newer. Both input arguments
also accept individual run directories or their metric files. The statistics
input uses each run's final summary and the corresponding
`samples/final-epoch1000-*/composition-metrics.json` files.
On Campus Cluster, the interpreter used for these figures is
`/scratch/xinyan14/motiflow-tools/qm9-results-plotting/bin/python`.

The [validity](qm9_validity.png) and [novelty](qm9_novelty.png) curves cover
epochs 0–1,000 on a linear scale. The [early validity](qm9_early_validity.png)
figure shows the available checkpoints from epochs 1 to 50. All three
figures average seeds 0, 1, and 2 at each checkpoint, using matched
2,000-attempt pools since deduplication makes novelty sensitive to pool size.

`early_validity_differences.csv` reports the mean paired change in validity
from B0 at each evaluated checkpoint from epoch 1 to 100, in percentage
points. Each difference uses the same checkpoint and training seed.

```bash
python experiment_results/early_validity_differences.py --curves "${batches[@]}"
```

`final_metrics.csv` reports validity, uniqueness, novelty, and VUN at epoch
1,000 for all six configurations. It averages the three fresh 10,000-attempt
pools within each training seed, then averages the three seed means.

`final_atom_change_and_novelty.csv` averages three fresh 10,000-attempt pools
from seed 0 for all three metrics. It uses the final summaries from the original batch-1
cluster directory. The original seed-0 composition files were recovered
from the existing local backup into the cluster scratch directory above.
The script checks each composition file's attempt, valid, distinct, and
novel counts against the corresponding original summary.

For the reweighted column, each matched seed and repeat uses
the compositions with at least 10 distinct valid molecules for **each** of
B0, B1, M0, and M1. Each composition's common weight is the average of the
four models' relative frequencies within that shared set. Coverage is the
share of a model's distinct valid outputs in the shared set. All reported
metrics and coverage are percentages.

For other seed selections, use `--table-seeds`. If composition files are
missing, `--allow-incomplete-reweighting` uses only complete matched seeds
for the reweighted column and lists them in the table. The curves and
`final_metrics.csv` always use all three seeds.
