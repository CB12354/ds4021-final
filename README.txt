DS 4021 · Final Project · Starter kit (sessions 25 and 26)
==============================================================

1. Unzip this folder and open it in Jupyter (or VS Code). Every member of the group works in their own copy.
   Google Colab: upload the zip, run  !unzip DS4021_Final_Project_Kit.zip  and  %cd DS4021_Final_Project_Kit
   Packages: numpy, pandas, matplotlib, seaborn, scikit-learn, torch, joblib (the ones used in the labs).

2. Everyone opens 00_setup_and_EDA.ipynb and runs Step 1 with the SAME dataset and question.
   Check that you all see the same fingerprint. Step 2 (exploratory analysis) is done once, together.

3. Each member opens the notebook of their track (groups of three: A, B and C; groups of two: any two):
      A_linear_and_svm.ipynb        penalized linear model + SVM
      B_forest_and_boosting.ipynb   random forest + gradient boosting
      C_pytorch_mlp.ipynb           neural network in PyTorch
   Your notebook saves your cross-validation results in results/<model>.csv.

4. Session 26: one person collects every member's notebook and results/*.csv (and, from track C,
   project/nn_final.pt and project/nn_prep.joblib) into their kit and runs 99_final_evaluation.ipynb.

5. Hand in
      Group task on the platform:      ONE zip of the kit folder with all the notebooks, results/ and project/
                                (leave out data/ if you used a menu dataset).
      Individual task on the platform: EACH member uploads their own track notebook (.ipynb).

data/  the seven menu datasets (see the dataset sheet). Your own CSV goes here too.
project/  created by Step 1: train.csv (80 %), test.csv (20 %, the reporting set: only 99 opens it), config.json.
results/  one CSV per model, written by the track notebooks.
project_utils.py  shared helper functions (split, folds, metrics, preprocessing, saving results).
