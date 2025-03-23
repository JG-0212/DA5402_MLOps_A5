# importing system libraries
import os
import pickle
import shutil

# importing third party library
import numpy as np

# function to generate partition indices
def give_partitions(per_part, req_part, n, random_seed=42):
    vals = np.arange(n)
    i = 0
    r = np.random.RandomState(random_seed)
    partitions = []
    while i < req_part:
        r.shuffle(vals)
        partitions.append(vals[:per_part])
        vals = vals[per_part:]
        i += 1
    return partitions

# function to do stratified sampling
def stratified_sample(partition_no=1, n_partitions=3, n_each=2000, random_seed=42):
    path = 'cifar-10-batches-py/'
    root = './train/'
    lf = open(path+'batches.meta', 'rb')
    labeldict = pickle.load(lf, encoding='latin1')
    labelnames = labeldict['label_names']

    try:
        os.mkdir('sampled_data')
    except:
        pass

    for i in range(10):
        try:
            os.mkdir('sampled_data'+'/'+labelnames[i])
        except Exception:
            pass

    for l in range(10):
        folderpath = root+labelnames[l]
        files = os.listdir(folderpath)
        indices = give_partitions(n_each, n_partitions, n=6000)[partition_no]
        # indices = r.permutation(range(len(files)))[:n_each].tolist()
        for i in indices:
            shutil.copy(folderpath+'/'+files[i],
                        './sampled_data/'+labelnames[l])


if __name__ == '__main__':
    stratified_sample(partition_no=2, n_partitions=3, n_each=2000)
