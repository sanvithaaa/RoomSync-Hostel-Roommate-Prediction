# RoomSync – Hostel Roommate Compatibility Predictor

## About the Project
RoomSync is an Applied Machine Learning project that helps college students find compatible hostel roommates based on their lifestyle and personal preferences.

It uses unsupervised machine learning techniques to group students and calculate compatibility scores.

## Objectives
- Collect student lifestyle preferences through a Google Form survey.
- Group students based on similar preferences.
- Find the most compatible roommates.
- Display compatibility scores and explain the matching results.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- PCA (Principal Component Analysis)
- Jupyter Notebook

## Machine Learning Algorithms
We evaluated four clustering algorithms:
1. K-Means
2. DBSCAN
3. Gaussian Mixture Model (GMM)
4. Agglomerative Hierarchical Clustering

PCA was used to reduce the number of features while retaining 90% of the variance.

## Methodology
1. Collected student responses through a structured survey.
2. Cleaned the data and handled missing values.
3. Encoded categorical and ordinal features.
4. Applied MinMax scaling.
5. Used PCA for dimensionality reduction.
6. Applied and compared four clustering algorithms.
7. Used cosine similarity and weighted scoring to find compatible roommates.
8. Generated the top 3 roommate matches with explanations.

## Results
- Female cohort: K-Means (k=4) was selected.
- Male cohort: Agglomerative Clustering (k=10) was selected.
- Mean top-1 compatibility score: 0.743 for females and 0.753 for males.

## Project Files
- `hostel_compatibility(1).ipynb` – Data preprocessing, analysis, PCA and clustering.
- `full_pipeline.py` – Compatibility matching and scoring pipeline.
- `RoomSync_AML_Report.pdf` – Detailed project report, methodology and results.

**Note:** The uploaded matching pipeline depends on a separate preprocessing module that is not included in this repository. The files represent the available project materials,
