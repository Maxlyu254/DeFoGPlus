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
  --output-dir experiment_results
```

Use Python 3.9 or newer with Matplotlib 3.7 or newer. Both input arguments
also accept individual run directories or their metric files. The statistics
input uses each run's final summary and the corresponding
`samples/final-epoch1000-*/composition-metrics.json` files.
On Campus Cluster, the interpreter used for these figures is
`/scratch/xinyan14/motiflow-tools/qm9-results-plotting/bin/python`.

The three curves average seeds 0, 1, and 2 at each evaluated checkpoint.
They use matched 2,000-attempt pools because deduplication makes novelty and
VUN sensitive to pool size. The early validity figure shows the available
checkpoints from epochs 1 to 50.

The final table averages three fresh 10,000-attempt pools for each of the
three seeds. For the reweighted column, each matched seed and repeat uses
the compositions with at least 10 distinct valid molecules for **each** of
B0, B1, M0, and M1. Each composition's common weight is the average of the
four models' relative frequencies within that shared set. Coverage is the
share of a model's distinct valid outputs in the shared set. All reported
metrics and coverage are percentages.

If composition files are missing, `--allow-incomplete-reweighting` still
produces the curves and raw final metrics from all three seeds. It uses only
complete matched seeds for the reweighted column and reports their count.
An empty reweighted value indicates zero complete matched seeds.

The checked-in December 8, 2026 outputs used that flag. The cluster still
had every curve and final summary, but its scratch and home backups lacked
the final composition files for B0 seeds 0–2, B1 seed 0, M0 seeds 0–1, and
M1 seed 0. The final atom-change and raw novelty columns use all three
seeds, and the reweighted column is empty.
