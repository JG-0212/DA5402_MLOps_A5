import yaml
import subprocess
import pickle
import os
import pandas as pd
from PIL import Image
import numpy as np

def read_yaml(filename):
    with open(filename) as f:
        config =yaml.safe_load(f)
    return config

def get_data(version_tag):
    try:
        subprocess.run(["git","checkout",version_tag],check = True)
    except Exception as e:
        print(e)
    
    try:
        subprocess.run(["dvc","checkout"], check = True)
    except Exception as e:
        print(e)

def back_to_main():
    try:
        subprocess.run(["git","checkout","main"],check = True)
    except Exception as e:
        print(e)
    
    try:
        subprocess.run(["dvc","checkout"], check = True)
    except Exception as e:
        print(e)

def convert_to_df():
    root = './sampled_data/'
    path = 'cifar-10-batches-py/'
    lf = open(path+'batches.meta','rb')
    labeldict = pickle.load(lf,encoding = 'latin1')
    labelnames = labeldict['label_names']

    image_data = []
    label_data = []
    
    for l in range(10):
        folderpath = root+labelnames[l]
        files =os.listdir(folderpath)

        for image in files:
            im = Image.open(folderpath+'/'+image)
            imarr = np.array(im).flatten()
            image_data.append(imarr)
            label_data.append(l)
    
    df = pd.DataFrame(np.array(image_data))
    #add labels
    df['labels'] = label_data

    df = df.sample(frac = 1).reset_index(drop = True)
    return df

if __name__ == '__main__':
    config = read_yaml('params.yaml')
    version_tag = config["setup"]["version"]
    
    if version_tag == 'v1':
        get_data('v1.0')
        df = convert_to_df()
        df.to_csv('cifar_data.csv',index = False)
    elif version_tag == 'v2':
        get_data('v2.0')
        df = convert_to_df()
        df.to_csv('cifar_data.csv',index = False)       
    elif version_tag == 'v3':
        get_data('v3.0')
        df = convert_to_df()
        df.to_csv('cifar_data.csv',index = False)
    elif version_tag == 'v1+v2':
        get_data('v1.0')
        df = convert_to_df()
        get_data('v2.0')
        df_next = convert_to_df()
        df = pd.concat([df, df_next], ignore_index=True)
        df.to_csv('cifar_data.csv',index = False)
    elif version_tag == 'v1+v2+v3':
        get_data('v1.0')
        df = convert_to_df()
        get_data('v2.0')
        df_next = convert_to_df()
        df = pd.concat([df, df_next], ignore_index=True)
        get_data('v3.0')
        df_next = convert_to_df()
        df = pd.concat([df, df_next], ignore_index=True)
        df.to_csv('cifar_data.csv',index = False)
    print(f"Dataset created of shape {df.shape}")
    
    back_to_main()


