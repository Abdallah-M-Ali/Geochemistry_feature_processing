# Geochemistry_feature_processing
This module contains the GeoChimProcessor class, which is responsible for processing geochemical data. It provides methods for data cleaning, normalization, and analysis. 
The class has clear path starts from:
   loading the data,
   describe the data,
   keep the important columns,
   keep elements of interest (pathfinders for the target commodity),
   visualize and clip to study area,
   Deal with text data,
   convert data types and unit (_PPM),
   drop duplicates,
   drop columns and rows with specific percentage of missing values,
   deal with missing values and BDL,
   data imputation,
   data normalization and transformation,
   stasictical analysis, and visulization.
       if the location of single or multiple commidity available:
          calculate the distance between the sample and the deposit,
          define geochemical core, halo, and background,
          calculate the enrichment rate,
          calculate the feature importance which help see the contribution of each element to the classification model
          finally compare the enrichment rate, PCA, FI
    if want to produce single element feature maps
        then use IDW of Log transformed data
    else if want to produce multi-element feature maps
        then use other compusional method such CLT, ILT, .. etc
        compute the PCA for the transformed data and produce the PCA feature maps
    finally produce the final GPKG file with all the processed data and results

Note: this workflow was produce and collected from different Github repositories and papers, and I tried to combine them in one workflow to make it easy for the user to use it.

Author: Abdallah M. Mohamed Taha
Date: 2026-10-29
