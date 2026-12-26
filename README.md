# Quantum vs classical classifiers

**When does a small quantum classifier help, and when does a classical model win?**

This project trains a two-qubit classifier with [PennyLane](https://pennylane.ai), compares it with
classical models on the same data, and then uses [Qiskit](https://www.ibm.com/quantum/qiskit) to
simulate what noisy hardware would do to it.

## Main findings

1. **The quantum classifier keeps up, but it shows no advantage.** It matches a tuned SVM on two of
   the three datasets, and is about one point behind on the third.
2. **Entanglement makes no measurable difference here.** Removing the only gate that links the qubits
   leaves accuracy the same, so the good results don't come from anything uniquely quantum.
3. **More layers stop helping after two.** Beyond that, training accuracy keeps rising while accuracy
   on new data slowly falls, which is overfitting.
4. **Noise shrinks the signal long before it changes the answers.** With a 3% two-qubit gate error,
   an 8-layer circuit loses 36% of its signal, but fewer than 2% of its predictions change.

![Decision boundaries of three models on three datasets](figures/boundaries.png)

*Points are test data, and percentages are test accuracy for one random split.*

## How the quantum classifier works

Each data point has two features, used as rotation angles. One layer of the circuit does three things:

1. **Load the data:** rotate both qubits by the two features (`RY`, then `RZ`).
2. **Apply trainable rotations:** three angles per qubit (`Rot`). These are the weights.
3. **Entangle:** link the two qubits with a `CNOT`.

Repeating the layer loads the data again, which lets the circuit draw a more curved boundary. At the
end, each qubit is measured to give a number between -1 and 1. A weighted sum of the two decides the
class. Training is ordinary gradient descent (Adam), on an exact simulator.

The three-layer version has 21 trainable parameters.

## Results

### Quantum vs classical

Test accuracy (%), mean ± standard deviation over 10 random datasets, each with 100 training points
and 200 test points:

| Model | Blobs | Moons | Circles |
|---|---|---|---|
| Quantum, 3 layers | 91.8 ± 2.4 | 95.2 ± 1.8 | 96.5 ± 1.1 |
| Quantum, no entanglement | 92.3 ± 2.1 | 95.5 ± 1.7 | 96.6 ± 2.0 |
| Logistic regression | 92.7 ± 2.1 | 85.7 ± 2.0 | 48.1 ± 2.8 |
| SVM, default settings | 92.5 ± 2.2 | 92.3 ± 1.4 | 97.4 ± 1.0 |
| SVM, tuned | 92.3 ± 2.4 | 94.5 ± 2.1 | 97.3 ± 1.1 |
| Small neural network (21 parameters) | 91.7 ± 2.5 | 90.0 ± 5.1 | 93.6 ± 3.2 |

![Test accuracy of each model on each dataset](figures/comparison.png)

*Small dots are individual runs, and large dots are averages.*

- **Blobs** can be split with a straight line, so logistic regression is all you need.
- **Moons** is the quantum model's best case. It beats the default SVM by 2.8 points, but tuning the
  SVM closes the gap: the remaining 0.6 points is within the noise (95% interval -0.7 to +2.0).
- **Circles** goes to the SVM by about one point.

The quantum classifier did beat the neural network of the same size on moons and circles. That
network was not tuned, so this is a hint, not a conclusion.

### Circuit depth

![Training and test accuracy against the number of layers](figures/depth.png)

One layer is too simple for any of these datasets. Two is enough for all of them.

### Hardware noise

The trained circuit runs on Qiskit's Aer simulator with 1,000 shots per point, on the moons dataset
(average of 5 seeds). One setting controls the noise: the error rate of the two-qubit gate. Errors in
single-qubit gates and readout scale with it.

![Signal strength and accuracy under noise](figures/noise.png)

- **The signal fades faster in deeper circuits,** because every layer adds another noisy gate (left).
- **Accuracy is much more robust,** because a prediction only changes if noise pushes the score across
  the decision threshold. The cost is that a weaker signal needs more shots to read reliably.
- **Qiskit's compiler can hide the effect of depth** (right). Any two-qubit circuit can be rewritten
  with at most three CNOTs, so by default the 8-layer circuit is no noisier than the 3-layer one.
  The left column keeps one CNOT per layer, which is closer to how
  larger circuits behave.

## Limits

- Two qubits and two features are easy to simulate on a laptop, so this cannot show a quantum speed-up.
- The datasets are small and artificial. The results may not carry over to real data.
- The noise model is simplified. It is not a copy of a specific quantum chip.
- Only the SVM was tuned. The quantum model uses its first settings, chosen before seeing results.

These findings agree with a larger benchmark, [Bowles, Ahmed and Schuld
(2024)](https://arxiv.org/abs/2403.07059v2), where classical models generally beat quantum
classifiers and removing entanglement often did no harm.

## Running it yourself

You need Python 3.12 or newer

```bash
python -m venv .venv
source .venv/bin/activate      # on Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest                         # about 10 seconds
python experiments/plot.py     # redraw the figures from the saved results
python experiments/run.py      # repeat every experiment, about 12 minutes on 4 cores
```

To try the classifier on its own:

```python
from qvc.data import load_dataset
from qvc.quantum import QuantumClassifier

X_train, X_test, y_train, y_test = load_dataset("moons", seed=0)
model = QuantumClassifier(n_layers=3).fit(X_train, y_train)
print(model.score(X_test, y_test))
```

## Where things are

| Path | What it does |
|---|---|
| `src/qvc/quantum.py` | The quantum circuit and its training. Starting point |
| `src/qvc/data.py` | The three datasets |
| `src/qvc/classical.py` | The classical models |
| `src/qvc/noise.py` | The simulated noisy hardware |
| `experiments/` | Scripts that run the experiments and draw the charts |
| `results/` | Every individual result, as CSV |
