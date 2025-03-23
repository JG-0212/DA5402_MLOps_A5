#import system libraries
import os
import pickle

#import third party libraries
import numpy as np
from PIL import Image as im

#load all data batches as train 
def load_all_as_train():
    path = 'cifar-10-batches-py/'
    file_pre = 'data_batch_'

    try:
        os.mkdir('train')
    except:
        pass

    lf = open(path+'batches.meta', 'rb')
    labels = pickle.load(lf, encoding='latin1')
    for i in range(10):
        try:
            os.mkdir('train'+'/'+labels['label_names'][i])
        except Exception:
            pass

    for i in range(1, 7):
        if i <= 5:
            file = file_pre + str(i)
        else:
            file = 'test_batch'

        f = open(path+file, 'rb')
        dict = pickle.load(f, encoding='bytes')

        for image, label, filename in zip(dict[b'data'], dict[b'labels'], dict[b'filenames']):
            im_r = image[0:1024].reshape(32, 32)
            im_g = image[1024:2048].reshape(32, 32)
            im_b = image[2048:].reshape(32, 32)
            data = im.fromarray(np.dstack((im_r, im_g, im_b)), "RGB")
            abs_path = '.'+'/'+'train'+'/' + \
                labels['label_names'][label]+'/'+filename.decode()
            data.save(abs_path)


if __name__ == '__main__':
    load_all_as_train()
