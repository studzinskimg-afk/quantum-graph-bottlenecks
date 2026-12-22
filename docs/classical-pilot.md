# Does correcting one concept help the other three?

This [historical pilot](../extras/concept_graph_pilot.py) is separate from the paper's results. It compares two ways of updating concept probabilities. It has no downstream class label, sampled training set or hardware noise.

Run it from the project root with NumPy and SciPy installed.

```sh
python extras/concept_graph_pilot.py
```

The first two lines repeat the [two-qubit check](first-experiment.md). The four-bit experiment follows.

## Follow one example through the code

1. **Generate the population.** In `distribution`, the first true bit is fair and each next bit copies its neighbour with probability 0.8. Each sensor independently flips its bit with probability 0.25. The joint table weights all 16 true strings against all 16 sensor strings.
2. **Form concept scores.** A reading of 0 or 1 gives a probability of 0.25 or 0.75 that its own true bit is 1. For example, sensor string 0101 gives $(0.25,0.75,0.25,0.75)$.
3. **Fit before editing.** Both models start with 12 zero parameters, one per directed pair. The classical model updates log odds simultaneously. The quantum simulation encodes the scores and applies gates in a fixed order. BFGS minimises the population mean squared error per concept (Brier score).
4. **Check the gradient.** In `objective`, multiply each prediction error (prediction minus truth) by the derivative of its probability. Sum over the four concepts, average over the population and multiply by $2/4$. The classical derivative uses the logistic function. The quantum derivative shifts each angle by $\pm\pi/2$ and halves the difference in probabilities. Both gradients agreed with central differences to within $10^{-8}$ in the script's test.
5. **Reveal one true bit.** In `risk`, choose a position uniformly, overwrite its input score with the truth and run the fitted model again. Average the squared error over the **other three** positions. The Bayes reference uses the exact conditional probabilities given the available observations.

## Read the output

For the default chain $0,1,2,3$, lower risk is better.

| Model | Before | After | Reduction |
|---|---:|---:|---:|
| Sensor alone | 0.18750000 | 0.18750000 | 0.00000000 |
| Classical | 0.16528782 | 0.14412041 | 0.02116741 |
| Quantum | 0.16770666 | 0.14748470 | 0.02022196 |
| Bayes optimum | 0.16527459 | 0.14291085 | 0.02236374 |

The final loop refits both models for 12 distinct placements of the chain while keeping the gate order fixed. The classical model had lower post-edit risk in all 12. This comparison concerns these two models on this population.

**Exercise.** Find `others` in `risk`. Why does the sensor baseline gain exactly zero?

**Answer.** The baseline returns the input scores unchanged. Only the revealed score changes, and `others` excludes it. The reduction measures how well the correction propagates to the remaining concepts.
