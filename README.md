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

| Folder | Lesson | What you practise |
|---|---|---|
| `setup/` | Set up your practice project | Python, packages, API reachable |
| `module-3/test_first_model.py` | Hands-on: create an ML model | Train a decision tree on the loan data; compare with a baseline; read what it learned |
| `module-4/test_metrics.py` | Metrics from a confusion matrix (K3) | Calculate TP/FP/FN/TN and the metrics; test them against acceptance criteria |
| `module-5/red-team-cases.csv` | Red teaming GenAI systems (K3) | The findings of a red-team session as a regression set (not run by pytest) |
| `module-6/test_dataset_constraints.py` | Dataset constraint testing (K3) | Write constraints for a dataset; find the violations in training and production data |
| `module-7/test_metamorphic.py` | Metamorphic testing (K3) | Monotonic and invariance relations against `/predict/batch`; known defects as `xfail` |

More exercises are added as the course lessons are written. Each one is a test file you can read on its own,
with the lesson it belongs to at the top.

## Using this repository

- **Follow along:** start with an empty folder and write the files yourself, as the lessons describe. Look here when you get stuck.
- **Start halfway:** clone this repository and run the setup tests.

ISTQB® is a registered trademark of the International Software Testing Qualifications Board. This course is not an
ISTQB®-accredited training course.
