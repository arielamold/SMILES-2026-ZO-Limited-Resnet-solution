# SOLUTION

## Reproducibility

The solution was tested with Python 3.10 and PyTorch 2.5.1.

To run the evaluation:

```bash
python validate.py --data_dir ./data --batch_size 32 --n_batches 32 --output results.json
```

The script produces `results.json` with the final validation metrics.

---

## Final Approach

I modified `zo_optimizer.py`.

The main idea was to use a simple SPSA-style zero-order optimizer instead of the original parameter-wise finite-difference approach.

To keep the optimization stable and computationally feasible, I tuned only the final classification layer of ResNet18:
- `fc.weight`
- `fc.bias`

The optimizer estimates an update direction using two forward passes with positive and negative random perturbations.

I also added simple gradient clipping to avoid unstable updates.

I decided not to optimize the full network because zero-order optimization becomes too noisy and expensive for large parameter spaces under the given compute budget.

---

## Experiments

At first I tried using the default finite-difference estimator from the template, but it was too slow because it perturbed parameters separately.

I also considered tuning deeper ResNet layers, but this increased instability and did not seem practical within the available budget.

The final version therefore focuses only on the classification head and uses SPSA for efficiency.
