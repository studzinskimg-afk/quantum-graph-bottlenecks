# Can two identical concept vectors give opposite predictions?

In a classical concept bottleneck, suppose the classifier receives only the vector $c(x)$ and returns a probability $h(c(x))$. If two examples have the same vector, every choice of $h$ gives them the same prediction. This simple test also works for a quantum predictor. The difference is that the predictor can receive a physical state containing more information than the scores describe.

Use [this NumPy script](../examples/bottleneck.py) to explore Figure 1 and Eqs. (1)–(10) of *Sufficiency limits and interventions in quantum graph concept bottlenecks*. It uses two qubits, one gate and no training data. You can run it on a laptop.

## 1. Predict the first two rows

Imagine the concepts are two probabilities, $c_i$ and $c_j$. Each is the chance of reading a 1 on the corresponding input qubit in the standard basis. The predictor applies a gate and returns $q_j$, the chance of reading a 1 on the second qubit **after** the gate.

Both `rho+` and `rho-` have scores $(0.5, 0.5)$. A classifier given only those scores must return the same probability for both. Does the gate?

Run the following command at the project root in your Python environment. Only NumPy is needed for this example.

```sh
python examples/bottleneck.py
```

The script checks every entry before rounding it for display. It calculates probabilities by matrix multiplication, so there is no sampling noise.

```text
input        c_i    c_j   <ZX>    q_j  slope
rho+         0.50   0.50   1.00   0.00  -0.50
rho-         0.50   0.50  -1.00   1.00   0.50
encode 0     0.00   0.50   1.00   0.00  -0.50
encode 1     1.00   0.50  -1.00   1.00   0.50
reset 0      0.00   0.50   0.00   0.50   0.00
reset 1      1.00   0.50   0.00   0.50   0.00
```

The $q_j$ column uses the gate angle $\theta=\pi/2$. The slope column gives the derivative of $q_j$ with respect to the angle at $\theta=0$.

## 2. Find the missing feature

Think of two fair coins. Each coin lands heads half the time, whether the pair always agrees or always disagrees. Marginal probabilities hide this distinction. The example uses a related correlation between the outcomes of a $Z$ measurement on $i$ and an $X$ measurement on $j$. These measurements have outcomes $+1$ and $-1$. Their average product is the `<ZX>` column.

In the script, $\rho$ is a $4\times4$ density matrix describing the two qubits. The mean of a measurement $A$ is $\langle A\rangle=\mathrm{tr}(A\rho)$. The two inputs in Eq. (9) are

$$
\rho_\pm = \frac{I_4\pm Z\otimes X}{4}.
$$

They have identical individual qubit states. The $Z,X$ outcomes always agree on $\rho_+$ and always disagree on $\rho_-$. Both states are separable, so this effect needs no entanglement.

The gate of Eq. (6) turns that correlation into a prediction. From Eq. (7),

$$
q_j(\theta)=\frac{1-(1-2c_j)\cos\theta-\langle Z_i X_j\rangle\sin\theta}{2}.
$$

At $\pi/2$, the two rows give 0 and 1. A single such pair disproves sufficiency on any input family containing both. The gap reaches 1, the largest possible difference between probabilities. At a general angle the formula also explains why recording the extra score $(1+\langle Z_iX_j\rangle)/2$ would suffice for this gate.

## 3. Decide what an intervention means

Compare `encode 0` with `reset 0`. Both have the edited vector $(0,0.5)$. Why does only one give a certain output?

| Operation | What happens to qubit $j$ | Result when the source bit changes from 0 to 1 |
|---|---|---|
| Edit the scores and encode again, Eq. (3) | The encoder prepares the state $(\lvert0\rangle+\lvert1\rangle)/\sqrt2$ with $X$ mean 1. | $q_j$ changes from 0 to 1. |
| Discard and reset $i$ in $\rho_+$, Eq. (4) | The target keeps its original state $I_2/2$ with $X$ mean 0. The reset removes the old correlation. | $q_j$ stays at $1/2$. |

The encoder assigns a unique state to every score vector, so its outputs are determined by those scores. A physical reset preserves the remaining qubits' state. Both target states in the table have $c_j=0.5$. Only the first has a nonzero $X$ mean.

The paper's response in Eq. (5) takes a **maximum over target states**, holding the target fixed across the two resets in each comparison. The last two rows show zero response in one context. The two encoder rows exhibit a context that attains the maximum of 1.

## 4. Connect the slope to training

For this gate the parameter-shift rule computes a derivative from two forward passes,

$$
q_j'(\theta)=\frac{q_j(\theta+\pi/2)-q_j(\theta-\pi/2)}{2}.
$$

The first two rows have opposite slopes at zero despite their matching concepts. In training, differentiate the classical loss at the original scores and multiply by the derivatives of the probabilities using the chain rule. Shifting the entire nonlinear loss can give the wrong gradient. See **Training and gradients** in Supplementary Note 4.

## Check your understanding

1. What happens to the first two predictions at $\theta=\pi/6$?
2. What happens if you reset $i$ in the state prepared by `encode(0.5, 0.5)`?

<details>
<summary>Answers</summary>

1. The sine is $1/2$, so the outputs are $1/4$ and $3/4$. The pair alone establishes a gap of at least $1/2$. For equal scores the cosine terms cancel and both correlation means lie between $-1$ and $1$, so no larger gap is possible at this angle.
2. The target keeps its $X$ mean of 1. These resets reproduce the two encoder rows at $\theta=\pi/2$.

</details>

This example tests a particular gate and six preparations. The general claims about how many inputs can switch one output require the arguments in the paper. A numerical search that finds no counterexample cannot establish sufficiency on all states.
