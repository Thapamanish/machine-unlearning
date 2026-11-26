"""Framework-independent classification metrics for ten CIFAR classes."""
def classification(truth, prediction, n_classes=10, target=3):
    if len(truth) != len(prediction) or not len(truth):
        raise ValueError('Empty or unequal inputs')
    cm = [[0] * n_classes for _ in range(n_classes)]
    for y, p in zip(truth, prediction):
        y, p = int(y), int(p)
        if not 0 <= y < n_classes or not 0 <= p < n_classes:
            raise ValueError('Label out of range')
        cm[y][p] += 1
    counts = [sum(row) for row in cm]
    if any(n == 0 for n in counts):
        raise ValueError('All classes must be represented')
    recall = [cm[i][i] / counts[i] for i in range(n_classes)]
    return {'accuracy': sum(cm[i][i] for i in range(n_classes))/sum(counts),
            'macro_recall': sum(recall)/n_classes, 'target_recall': recall[target],
            'per_class_recall': recall, 'confusion_matrix': cm}
