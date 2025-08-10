## Requirements ##
- Please download the CIFAR-10 tar file and unzip them.
- Run loader.py script to automatically extract all the images and store in './train/' folder
- Please run sampler.py script the required number of times with partition_no = 0,1,2 corresponding to v1,v2,v3
- It stores the required images in './sampled_images
- e.g: If I need v1+v2, I will run sampler.py with partition_no 0 and 1
  
## Directory structure ##
- DA5402_MLOPS_A5.pdf : Problem statement rolled out
- ./train/ : The directory contains all images of CIFAR-10 dataset. Should be created before running the code.
- ./sampled_images/ : The directory which houses our partition (v1/v2/v3/v1+v2/v1+v2+v3). Should be created ahead.
- loader.py : Utility mentioned in the previous section
- sampler.py : Utility mentioned in the previous section
- data_setup.py : Creates and stores a dataframe based on './sampled_data/'
- prepare.py : Preprocesses and splits the dataframe
- model_train_tune.py : Tunes the hyper parameters and saves the best model
- evaluate.py : Computes class wise accuracy and plots the confusion matrix
- sampled_data.dvc : dvc file to track the dataset
- dvc.yaml : pipeline stages
- params.yaml : pipeline parameters
- dvc.lock : pipeline tracker

## Task attempts ##
- Task 1:
  - please refer loader.py for the solution
- Task 2:
  - please refer sampler.py for the solution
- Task 3:
  - please refer dvc.yaml for the setup
- Task 4:
    - The code is capable to handle any version/ combination of versions with any random_seed
    - Here is a sample result for an experiment run on v1 with the following configuration
    - seed 40, 5 epochs, n_layers = [2,3,4] , filters = [8,16,32]
    - The hyper-parameters correspond to the best model and the class labels report the accuracy
    - | Version    | n_layers    | filter_size   | airplane | automobile | bird | cat | deer | dog | frog | horse | ship | truck |
      |-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|
      | v1 | 2 | 32 | 0.38 | 0.50 | 0.32 | 0.52 | 0.78 | 0.43 | 0.69 | 0.57 | 0.78 | 0.8 |
    - The confusion matrix for the same is 
    ![cm](confusion_matrix_1.png) 

  ## Remarks ##
  - Data versioning was attempted as visible in the commits, but since dvc is tracking outputs, whenever we checkout to a tag, dvc checkout raises error.
  It is not able to find the output files' cache in the checked out commit. Hence, the method was not used. However, my guess is that if I have one copy of the
  output files when I create data, this should work.
  - Logging in every script is taken care of, by print statements.
  - The code is commented and follows PEP-8 guide to my best efforts.
  - Due to interest of time, the hyper-parameter ranges are narrow and other results for task-4 couldn't be presented.

