# AI Testing Practice

Hands-on exercises for the course **[AI Testing Hands-On: Prepare for ISTQB® CT-AI v2.0](https://learnautomatedtesting.com/courses/ai-testing-ct-ai/)**
on learnautomatedtesting.com.

The exercises test a real (practice) machine learning system: the loan approval model and its data on
**[practiceautomatedtesting.com](https://practiceautomatedtesting.com/istqb)**, through the
[ML practice API](https://practiceautomatedtesting.com/swagger?api=ml). The model has known defects on purpose:
finding them is the exercise.

## Set up

You need Python 3.10 or newer (`python3 --version`; on Windows `py --version`).

```bash
git clone https://github.com/learn-automated-testing/ai-testing-practice.git
cd ai-testing-practice
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest setup -v                    # checks Python, the packages and the API
```

If the three setup tests pass, you are ready for every exercise in the course.

## Run the exercises

```bash
pytest -v                          # everything
pytest module-4 -v                 # one module
pytest -k confusion -v             # tests whose name matches
```

By default the tests use the live site. To test another copy of the API, set `ML_API_BASE`:

```bash
ML_API_BASE=http://localhost:3000/api/ml pytest -v
```

## Exercises

| File | Lesson | What you practise |
|---|---|---|
| `setup/` | 12 Set up your practice project | Python, packages, API reachable |
| `module-3/test_first_model.py` | 13 Hands-on: create an ML model | Train a decision tree; compare with a baseline; read what it learned |
| `module-3/test_data_preparation.py` | 15 Data preparation | Clean, impute, encode; test every preparation step |
| `module-3/test_splits.py` | 16 Training, validation and test data | Cross-validation, a holdout test set, leakage checks |
| `module-4/test_metrics.py` | 18 Metrics from a confusion matrix (K3) | Calculate TP/FP/FN/TN and the metrics; test acceptance criteria |
| `module-4/test_evaluate_model.py` | 19 Hands-on: evaluate a model with metrics | Your model versus the bank's, with scikit-learn's metrics |
| `module-4/test_model_combinations.py` | 20 Hands-on: model and dataset combinations | 7 models on 2 datasets; why scaling matters for k-NN |
| `module-4/test_perceptron.py` | 22 Hands-on: implement a perceptron | Learn AND and OR; fail on XOR |
| `module-5/test_statistical.py` | 26 Why statistical testing is needed | One applicant, 50 answers, a confidence interval |
| `module-5/red-team-cases.csv` | 29 Red teaming GenAI systems (K3) | Red-team findings as a regression set (not run by pytest) |
| `module-6/test_bias.py` | 35 Testing for bias | Disparate impact analysis with counterfactual applicants |
| `module-6/test_representativeness.py` | 37 Testing for data representativeness | Training versus production: KS tests, ranges, cities |
| `module-6/test_dataset_constraints.py` | 38 Dataset constraint testing (K3) | Single-value, multi-value and comparison constraints |
| `module-6/test_label_correctness.py` | 39 Label correctness testing | Model confidence analysis; Cohen's kappa |
| `module-6/test_input_data.py` | 40 Hands-on: input data testing | Missing values, duplicates and outliers |
| `module-7/test_functional_performance.py` | 44 Functional performance testing | Sample sizes, success runs, confidence intervals |
| `module-7/test_adversarial.py` | 45 Adversarial testing | A black-box attack with a surrogate model |
| `module-7/test_metamorphic.py` | 46 Metamorphic testing (K3) | Monotonic and invariance relations |
| `module-7/test_drift.py` | 47 Drift testing | Static drift (KS) and dynamic drift (feedback) |
| `module-7/test_fitting.py` | 48 Overfitting and underfitting | Training, validation and test scores by tree depth |
| `module-7/test_ab_and_back_to_back.py` | 49 A/B and back-to-back testing | v1 versus v2: differences, metrics, McNemar's test |

Tests marked **xfail** are findings: defects the practice model has on purpose. They are expected to fail, and turn red
if a defect disappears, so a fix never goes unnoticed. A full run gives about 79 passed and 22 xfailed.

Each exercise is a test file you can read on its own, with the lesson it belongs to at the top.

## Using this repository

- **Follow along:** start with an empty folder and write the files yourself, as the lessons describe. Look here when you get stuck.
- **Start halfway:** clone this repository and run the setup tests.

ISTQB® is a registered trademark of the International Software Testing Qualifications Board. This course is not an
ISTQB®-accredited training course.
