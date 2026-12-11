"""Experiment owns the parts in the class diagram and runs the whole project.

    python experiment.py        (runs every step in order)
"""
import subprocess
import sys

from clustering import ClusterAnalyzer, Visualizer
from data_prep import DataLoader, Preprocessor
from models import CONFIGS, Evaluator
from semi_supervised import SemiSupervisedEM

STEPS = ["data_check.py", "overfitting.py", "models.py", "semi_supervised.py",
         "clustering.py", "rank_candidates.py"]


class Experiment:
    def __init__(self):
        self.loader = DataLoader()
        self.data = self.loader.load()
        self.preprocessor = Preprocessor()
        self.evaluator = Evaluator()
        self.classifiers = [cls(**params) for _, cls, params in CONFIGS]
        self.cluster_analyzer = ClusterAnalyzer(self.data)
        self.visualizer = Visualizer()
        self.em = SemiSupervisedEM()

    def compare_models(self):
        X_train, _, y_train, _, _ = self.loader.split(self.data)
        return self.evaluator.cross_validate(X_train, y_train.to_numpy())

    def run(self):
        for step in STEPS:
            print(f"\n=== {step} ===", flush=True)
            subprocess.run([sys.executable, step], check=True)


if __name__ == "__main__":
    Experiment().run()
