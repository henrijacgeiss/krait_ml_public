import numpy as np


def calc_binary_empirical_shannon_mutual_information(activations_x, activations_y):
    assert len(activations_x.shape) == 1
    assert len(activations_y.shape) == 1
    assert activations_x.shape[0] == activations_y.shape[0]

    n_samples = activations_x.shape[0]
    p_x_1 = activations_x.sum() / n_samples
    p_x_0 = 1 - p_x_1

    p_y_1 = activations_y.sum() / n_samples
    p_y_0 = 1 - p_y_1

    p_xy_11 = 0
    p_xy_10 = 0
    p_xy_01 = 0
    p_xy_00 = 0

    for i in range(n_samples):
        if activations_x[i] == 1. and activations_y[i] == 1.:
            p_xy_11 += 1
        elif activations_x[i] == 1. and activations_y[i] == 0.:
            p_xy_10 += 1
        elif activations_x[i] == 0. and activations_y[i] == 1.:
            p_xy_01 += 1
        elif activations_x[i] == 0. and activations_y[i] == 0.:
            p_xy_00 += 1


    p_xy_11 /= n_samples
    p_xy_10 /= n_samples
    p_xy_01 /= n_samples
    p_xy_00 /= n_samples

    mi = ((p_xy_11 * np.log2(p_xy_11 / (p_x_1 * p_y_1))) if p_xy_11 > 0.0 else 0.0) + \
         ((p_xy_10 * np.log2(p_xy_10 / (p_x_1 * p_y_0))) if p_xy_10 > 0.0 else 0.0) + \
         ((p_xy_01 * np.log2(p_xy_01 / (p_x_0 * p_y_1))) if p_xy_01 > 0.0 else 0.0) + \
         ((p_xy_00 * np.log2(p_xy_00 / (p_x_0 * p_y_0))) if p_xy_00 > 0.0 else 0.0)

    return mi


def calc_binary_prediction_accuracy(activations_input, activations_target):
    assert len(activations_input.shape) == 1
    assert len(activations_target.shape) == 1
    assert activations_input.shape[0] == activations_target.shape[0]

    correct_predictions = np.sum(activations_input == activations_target)
    accuracy = correct_predictions / activations_input.shape[0]
    return accuracy


def calc_binary_balanced_accuracy(activations_input, activations_target):
    assert len(activations_input.shape) == 1
    assert len(activations_target.shape) == 1
    assert activations_input.shape[0] == activations_target.shape[0]

    true_positives = np.sum((activations_input == 1) & (activations_target == 1))
    false_negatives = np.sum((activations_input == 0) & (activations_target == 1))
    true_negatives = np.sum((activations_input == 0) & (activations_target == 0))
    false_positives = np.sum((activations_input == 1) & (activations_target == 0))

    sensitivity = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    specificity = true_negatives / (true_negatives + false_positives) if (true_negatives + false_positives) > 0 else 0.0

    balanced_accuracy = 0.5 * (sensitivity + specificity)
    return balanced_accuracy



if __name__ == "__main__":
    act_x = np.array([1, 1, 1, 1, 0, 0, 0])
    act_y = np.array([0, 0, 0, 1, 1, 1, 1])
    #act_y = np.array([1, 1, 0, 0, 0, 0, 0])
    print(calc_binary_empirical_shannon_mutual_information(act_x, act_y))
    print(calc_binary_prediction_accuracy(act_x, act_y))
