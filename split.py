import scipy.io as sio
import os
import sys

import numpy as np


def split_digit_data(N, V, inCP, seed):
    """
    Split digit data into multiple views with controlled missingness.

    Parameters:
    - N: The total number of data points (samples).
    - V: The number of views.
    - inCP: The fraction of data to be intentionally missing from each view.
    - seed: Seed for the random number generator for reproducibility.

    Returns:
    - splitInd: An N x V matrix indicating the presence (1) or absence (0) of data points in each view.
    """
    # Initialize the splitInd matrix to ones, indicating all data points are present in all views
    splitInd = np.ones((N, V), dtype=int)

    # Calculate the number of data points to remove from each view
    delNum = int(np.floor(N * inCP))

    # Set the random seed for reproducibility
    np.random.seed(seed)

    # Initialize a list to store the indices for data removal in each view
    indCell = []

    # Introduce initial missingness
    for i in range(V):
        random_perm = np.random.permutation(N)
        indCell.append(random_perm)
        splitInd[random_perm[:delNum], i] = 0

    counter = np.ones(V, dtype=int) * delNum + 1

    # Adjust for samples that are missing in all views
    while True:
        zerosInd = np.where(np.sum(splitInd, axis=1) == 0)[0]
        if len(zerosInd) == 0:
            break
        else:
            i = np.random.randint(V)
            splitInd[zerosInd[0], i] = 1
            if counter[i] < N:  # Check to avoid index out of bounds
                splitInd[indCell[i][counter[i]], i] = 0
                counter[i] += 1

    return splitInd


data_name = "BDGP"
num_sample = 2500
num_views = 2
missing_rate = 0.5
seed = 123

res = [[split_digit_data(num_sample, num_views, missing_rate, seed) for _ in range(10)]]

main_dir = sys.path[0]
save_dict = {'folds': np.array(res)}
sio.savemat(os.path.join(main_dir, 'data', data_name + '_percentDel_' + str(missing_rate) + '.mat'), save_dict)
print('111111')
