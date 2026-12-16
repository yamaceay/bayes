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

```python
from bayesq import BayesModel

model = BayesModel.given([
  {'variable': 'Rain', 'states': ['no', 'yes'], 'cpt': {'yes': 0.2}},
  {'variable': 'Sprinkler', 'states': ['off', 'on'], 'evidences': ['Rain'],
   'cpt': {'no': {'on': 0.01}, 'yes': {'on': 0.4}}},
  {'variable': 'GrassWet', 'states': ['dry', 'wet'], 'evidences': ['Rain', 'Sprinkler'],
   'cpt': {('no', 'off'): {'wet': 0.1}, ('no', 'on'): {'wet': 0.9},
           ('yes', 'off'): {'wet': 0.9}, ('yes', 'on'): {'wet': 0.99}}},
])

model.P("GrassWet=wet | Rain=yes")            # 0.936
model.P("Rain=yes | GrassWet=wet")            # 0.684
print(model.P("Rain | GrassWet=wet"))         # the whole distribution, as a table
model.P("GrassWet=wet | do(Sprinkler=on)")    # 0.918: turning the sprinkler on
model.when('Rain', {'GrassWet': 'wet'}).then().map()   # {'Rain': 'yes'}
```

Each distribution in `cpt` may leave out one state, which gets the rest of the probability: `{'yes': 0.2}` means `{'no': 0.8, 'yes': 0.2}`. For a variable with parents, `cpt` maps each combination of parent states (a tuple, or a bare state for one parent) to a distribution.

### `P("...")` strings

Write the query as on paper: `P("A=a, B=b | C=c, do(D=d)")`. If every variable before `|` has a state, you get a number; if none has, you get the distribution. The exact rules are in [SEMANTICS.md](SEMANTICS.md#6-probability-strings).

### Belief tests

`P()` makes the knowledge in a model testable. Put the conclusions it must keep in ordinary tests, so a change to a CPT that breaks one fails CI:

```python
def test_beliefs():
    assert model.P("Rain=yes | GrassWet=wet") > 0.5
    assert model.P("GrassWet=wet | do(Sprinkler=on)") > model.P("GrassWet=wet")
```

### Writing the CPT as a matrix

Instead of `cpt` you can give `values`: **one row per state** and **one column per combination of parent states**, with the last parent changing fastest (pgmpy's layout). Each column must sum to 1. Without `states`, states are numbered from 0.

```python
model = BayesModel.given([
  {'variable': 'Rain', 'values': [[0.8], [0.2]]},
  {'variable': 'Sprinkler', 'values': [[0.99, 0.6], [0.01, 0.4]], 'evidences': ['Rain']},
  {'variable': 'GrassWet', 'values': [[0.9, 0.1, 0.1, 0.01], [0.1, 0.9, 0.9, 0.99]], 'evidences': ['Rain', 'Sprinkler']}
])
result = model.when(['GrassWet'], {'Rain': 1}).then()   # P(GrassWet | Rain=1)
print(result)
```

For `GrassWet`, the columns are `(Rain=0, Sprinkler=0)`, `(0, 1)`, `(1, 0)`, `(1, 1)`.

### Real networks

```python
asia = BayesModel.read_bif('asia.bif')   # .bif or .bif.gz, e.g. from the bnlearn repository
```

## API Documentation

### BayesModel

Static class for building Bayesian Network models.

#### `given(probs: List[Dict[str, Any]]) -> BayesModelInstance`

Initializes a Bayesian Network model.

**Arguments:**

- `probs`: A list of dictionaries, one per variable, in any order: `variable` (its name), its CPT as `cpt` or `values` (see above), and optionally `evidences` (its parents) and `states` (its state names, `str` or `int`).

#### `read_bif(path)` / `parse_bif(text)` -> BayesModelInstance

Read a network in the BIF format of the bnlearn repository. States are kept as strings.

**Returns:**

- A `BayesModelInstance` for querying the network.

### BayesModelInstance

An instance of a Bayesian Network model.

#### `when(variables: List[str] | str, evidences: Dict[str, state] = None) -> Query`

Describes the query P(variables | evidences). Names and states are checked here.

**Arguments:**

- `variables`: Variables to query.
- `evidences`: Evidence variables with their observed states.

**Returns:**

- A new `Query`. Each call returns its own, so earlier queries and results never change.

#### `P(text: str) -> float | Factor`

Evaluates a probability string such as `"Rain=yes | GrassWet=wet, do(Sprinkler=on)"`; see above.

#### `parents(variable) -> List[str]`, `values(variable) -> ndarray`, `nodes`

Inspect the model: a variable's parents (in CPT column order), its CPT in the `values` layout, and `nodes[variable]`, its states.

#### `d_separated(x, y, given=()) -> bool`

Whether `x` and `y` are d-separated by `given` in the network's graph. `True` means they are independent given `given` whatever the CPT numbers are. It is a property of the graph: `False` does not guarantee that these particular numbers make them dependent.

```python
model.d_separated('Rain', 'Sprinkler')                    # False: Rain -> Sprinkler
model.d_separated('Sprinkler', 'Rain', given='GrassWet')  # False
```

### Query

#### `do(interventions: Dict[str, state]) -> Query`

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

#### `map() -> Dict[str, state]`

The most probable joint assignment of the queried variables. For several variables this can differ from each one's own most likely state.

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