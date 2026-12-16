# bayesq
bayesq is a Python library for building and querying Bayesian Networks, designed for flexible experimentation and probabilistic reasoning. The project leverages pgmpy for constructing and performing inference on Bayesian Networks.

## Features

- Easy definition of Bayesian Network structures using nodes, edges, and conditional probability tables (CPTs).
- Flexible query system to calculate probabilities of variables given evidence.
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

### Query

#### `then() -> BayesItem`

Performs inference on the network.

**Returns:**

- A `BayesItem` containing query results.

### BayesItem

Holds the result of a Bayesian Network query.

**Properties:**

- `variables`: List of queried variables.
- `evidences`: Evidence variables and their observed values.
- `cpd`: The computed distribution (a pgmpy `DiscreteFactor`).

## Running the tests

```sh
uv run pytest
```
- `cpd`: The computed probability distribution.