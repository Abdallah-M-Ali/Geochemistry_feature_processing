# Geochemistry_feature_processing
This module contains the GeoChimProcessor class, which is responsible for processing geochemical data. It provides methods for data cleaning, normalization, and analysis. 
The class has clear path starts from:
1.  Load data
2.  Describe data
3.  Keep important columns
4.  Keep elements of interest (pathfinders for target commodity)
5.  Visualize & clip to study area
6.  Deal with text data
7.  Convert data types & units (_PPM)
8.  Drop duplicates
9.  Drop columns/rows with specific % of missing values
10. Deal with missing values & BDL (below detection limit)
11. Data imputation
12. Data normalization & transformation
13. Statistical analysis & visualization
    
        ├── IF single / multiple commodity locations available:
        │     a. Calculate distance between sample and deposit
        │     b. Define geochemical core, halo, and background
        │     c. Calculate enrichment rate
        │     d. Calculate feature importance
        │        (element contribution to classification model)
        │     e. Compare enrichment rate vs. PCA vs. feature importance
        └── IF producing feature maps:
              ├── Single-element maps  → IDW on Log-transformed data
              └── Multi-element maps  → compositional transform (CLR, ILR, …)
                                       → PCA → PCA feature maps
    
15. Produce final GPKG file with all processed data & results

Note: this workflow was produce and collected from different Github repositories and papers, and I tried to combine them in one workflow to make it easy for the user to use it.

Author: Abdallah M. Mohamed Taha
Date: 2026-10-29
