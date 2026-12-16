# bayesq
bayesq is a Python library for building and querying Bayesian Networks, designed for flexible experimentation and probabilistic reasoning. It has its own exact inference engine and needs only numpy.

## Features

- Easy definition of Bayesian Network structures using nodes, edges, and conditional probability tables (CPTs).
- Flexible query system to calculate probabilities of variables given evidence.
- Causal queries: `.do(...)` computes the effect of an intervention, P(Y | do(X=x)).
- d-separation: check which variables the graph makes independent.
- What every operation computes is defined in [SEMANTICS.md](SEMANTICS.md) and tested against brute-force enumeration and pgmpy.
- Variables can be defined in any order; mistakes (typos, unknown states, cycles, CPT columns that do not sum to 1, impossible evidence) raise a `ValueError` that says what is wrong.

## Setup

This project requires Python 3.12 or newer.

1. Clone the repository:

    ```sh
    git clone <repository_url>
    cd bayes
    ```

    The package is named `bayesq` (the name `bayes` is taken on PyPI).

2. [Optional] Install [uv](https://docs.astral.sh/uv/getting-started/installation/) to manage the project's dependencies: 

     ```sh
     curl -LsSf https://astral.sh/uv/install.sh | sh
     ```

3. Install the dependencies:

     ```sh
     uv sync
     ```

     or install directly from `pyproject.toml`:

     ```sh
     pip install .
     ```

After that, you can run scripts to ensure everything is working as expected:

```sh
uv run -m examples.01_water
```

or 

```sh
python3 -m examples.01_water
```

## Illustrative Use Case

Here's a simple example to illustrate how to use `bayesq`:

```python
from bayesq import BayesModel

model = BayesModel.given([
  {'variable': 'Rain', 'values': [[0.8], [0.2]]},
  {'variable': 'Sprinkler', 'values': [[0.99, 0.01], [0.6, 0.4]], 'evidences': ['Rain']},
  {'variable': 'GrassWet', 'values': [[0.9, 0.1, 0.1, 0.01], [0.1, 0.9, 0.9, 0.99]], 'evidences': ['Rain', 'Sprinkler']}
])

result = model\
  .when(variables = ['GrassWet'], evidences = {'Rain': 1})\
  .then()

print(f"Variables: {result.variables}")
print(f"Evidences: {result.evidences}")
print(f"Computed Probability Distribution: {result.cpd}")
```

In this example, we define a simple Bayesian Network with three variables: `Rain`, `Sprinkler`, and `GrassWet`. We then query the probability of `GrassWet` given that `Rain` is true.

### How to write `values`

`values` has **one row per state** of the variable and **one column per combination of its parents' states**, with the last parent changing fastest. Each column is a distribution and must sum to 1. For `GrassWet` above, the columns are `(Rain=0, Sprinkler=0)`, `(0, 1)`, `(1, 0)`, `(1, 1)`.

States are numbered from 0 in the order of the rows.

## API Documentation

### BayesModel

Static class for building Bayesian Network models.

#### `given(probs: List[Dict[str, Any]]) -> BayesModelInstance`

Initializes a Bayesian Network model.

**Arguments:**

- `probs`: A list of dictionaries, one per variable, in any order: `variable` (its name), `values` (its CPT, see above) and optionally `evidences` (its parents).

**Returns:**

- A `BayesModelInstance` for querying the network.

### BayesModelInstance

An instance of a Bayesian Network model.

#### `when(variables: List[str] | str, evidences: Dict[str, int] = None) -> Query`

Describes the query P(variables | evidences). Names and states are checked here.

**Arguments:**

- `variables`: Variables to query.
- `evidences`: Evidence variables with their observed states.

**Returns:**

- A new `Query`. Each call returns its own, so earlier queries and results never change.

#### `d_separated(x, y, given=()) -> bool`

Whether `x` and `y` are d-separated by `given` in the network's graph. `True` means they are independent given `given` whatever the CPT numbers are. It is a property of the graph: `False` does not guarantee that these particular numbers make them dependent.

```python
model.d_separated('Rain', 'Sprinkler')                    # False: Rain -> Sprinkler
model.d_separated('Sprinkler', 'Rain', given='GrassWet')  # False
```

### Query

#### `do(interventions: Dict[str, int]) -> Query`

Sets each variable to a state from outside, cutting it off from its causes, and returns a new query for P(variables | do(interventions), evidences). Evidence is conditioned on after the intervention.

```python
model.when(['GrassWet']).do({'Sprinkler': 1}).then()   # P(GrassWet | do(Sprinkler=1))
```

This reads the network as causal: every arrow is a direct cause. See `examples/04_kidney_stones.py`, where seeing and doing give opposite answers (Simpson's paradox).

#### `then() -> BayesItem`

Performs inference on the network.

**Returns:**

- A `BayesItem` containing query results.

### BayesItem

Holds the result of a Bayesian Network query.

**Properties:**

- `variables`: List of queried variables.
- `evidences`: Evidence variables and their observed values.
- `do`: Intervened variables and their forced states.
- `cpd`: The computed distribution, a `Factor`.

### Factor

The distribution over the queried variables. It has the same attributes as a pgmpy `DiscreteFactor` and prints the same way:

- `variables`: the queried variables, in the order you asked for them.
- `cardinality`: the number of states of each.
- `values`: an ndarray with one axis per variable, e.g. `values[1, 0]`.
- `state_names`: the states of each variable.
- `get_value(**assignment)`: one probability, e.g. `cpd.get_value(GrassWet=1)`.

## Running the tests

```sh
uv run pytest
```

pgmpy and networkx are test-only dependencies: the tests compare every answer with them and with brute-force enumeration.