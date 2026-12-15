"""Train two slice review models and evaluate once on held-out phantoms."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from phantom import dataset


def partition(seed):
    ids = np.random.default_rng(seed).permutation(160)
    return ids[:100], ids[100:130], ids[130:]


def texture(images):
    features = []
    for axis in (1, 2):
        gradient = np.abs(np.diff(images, axis=axis))
        features.extend([gradient.mean((1, 2)), gradient.std((1, 2))])
    return np.column_stack(features)


def select_threshold(labels, scores):
    thresholds = np.r_[np.unique(scores), np.nextafter(scores.max(), np.inf)]
    # Equal class counts in each partition make accuracy equal balanced accuracy.
    accuracy = ((scores[:, None] >= thresholds) == labels[:, None]).mean(axis=0)
    return float(thresholds[np.argmax(accuracy)])


def run(seed, output):
    output.mkdir(parents=True, exist_ok=True)
    train, valid, test = [dataset(ids, seed) for ids in partition(seed)]
    models = [
        ('texture_logistic', texture, LogisticRegression(max_iter=500)),
        ('pixel_mlp', lambda x: x.reshape(len(x), -1),
         MLPClassifier(hidden_layer_sizes=(64, 16), max_iter=300, alpha=0.01,
                       random_state=seed)),
    ]
    results = {}
    with (output / 'test_predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model', 'phantom_id', 'slice_level', 'ghost', 'score'])
        for name, transform, estimator in models:
            model = make_pipeline(StandardScaler(), estimator)
            model.fit(transform(train[0]), train[1])
            validation = model.predict_proba(transform(valid[0]))[:, 1]
            threshold = select_threshold(valid[1], validation)
            scores = model.predict_proba(transform(test[0]))[:, 1]
            tn, fp, fn, tp = confusion_matrix(test[1], scores >= threshold).ravel()
            results[name] = dict(auroc=float(roc_auc_score(test[1], scores)),
                                 average_precision=float(average_precision_score(test[1], scores)),
                                 threshold=threshold, tn=int(tn), fp=int(fp),
                                 fn=int(fn), tp=int(tp))
            for i, score in enumerate(scores):
                writer.writerow([name, test[2][i], (i % 6) // 2, test[1][i], float(score)])
    summary = {'seed': seed, 'subjects_train_valid_test': [100, 30, 30], 'models': results}
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.seed, args.output)
