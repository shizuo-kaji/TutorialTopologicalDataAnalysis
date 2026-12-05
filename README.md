# Tutorial on Topological Data Analysis
*Written by Shizuo Kaji*

## Overview
This repository provides hands-on tutorials for topological data analysis (TDA), with notebooks that run in Google Colaboratory so no local Python setup is required.

## Main Notebooks
| Notebook | Description | Colab |
| --- | --- | --- |
| [**TopologicalDataAnalysisWithPython.ipynb**](TopologicalDataAnalysisWithPython.ipynb) | End-to-end TDA workflow with examples across multiple data types and machine learning tasks. | [Open in Colab](https://colab.research.google.com/github/shizuo-kaji/TutorialTopologicalDataAnalysis/blob/master/TopologicalDataAnalysisWithPython.ipynb) |
| [**PersistentHomology_Interactive.ipynb**](PersistentHomology_Interactive.ipynb) | Interactive examples focused on persistent homology concepts. | [Open in Colab](https://colab.research.google.com/github/shizuo-kaji/TutorialTopologicalDataAnalysis/blob/master/PersistentHomology_Interactive.ipynb) |

## What You Will Learn
The tutorial notebook includes:
- **Interactive intuition-building** for persistent homology of Vietoris-Rips and cubical complexes
- **Feature extraction** using persistent homology from point clouds, graphs, images, volumes, and time-series data
- **Coefficient fields and torsion**. Compute the barcodes of the same triangulated projective plane over fields of order 2 and 3 to see how the coefficients affect first and second homology.
- **Extended persistence**. Two circuits in a road network close at the same elevation. Their extended persistence pairs distinguish their elevation ranges of 40 m and 15 m.
- **Representative cycles** that locate the loops behind persistence intervals in images
- **Zigzag persistence** for tracking components and holes through time-varying images
- **Periodic boundaries with cripser 0.0.39**. Two rotating dials give the same energy image on a rectangle, a cylinder and a torus. Compare their barcodes and move the angular seam. [CubicalRipser release notes](https://github.com/shizuo-kaji/CubicalRipser/blob/main/docs/release-notes.md)
- **Wasserstein distance between persistence diagrams**. Shift every endpoint by 100 million and verify that the distance between the two diagrams stays the same.
- **Stability across signals, images and point clouds**. Compare bottleneck, 1-Wasserstein and 2-Wasserstein distances as the magnitude and number of disturbances vary.
- **Persistence landscapes and permutation tests**. Compare the first two mean landscape layers for images containing one or two rings, then test the difference over all 924 assignments of images to groups.
- **Multiparameter persistence**. Compare two paths through a distance–measurement error bifiltration. Use `multipers` to build a second bifiltration from distance and sampling density, then compare the barcodes as sparse interior points enter a sampled circle. [multipers documentation](https://davidlapous.github.io/multipers/)
- **Regression and classification** using topological features
- **Dimensionality reduction**. Compare PCA, t-SNE and UMAP on the same handwritten digits, then use UMAP to project held-out images. [UMAP API guide](https://umap-learn.readthedocs.io/en/latest/api.html)
- **Mapper on handwritten digits**. Group images with similar ink coverage and draw the overlap graph directly in the notebook. [GUDHI Mapper manual](https://gudhi.inria.fr/python/latest/cover_complex_sklearn_isk_ref.html)
- **Density-based clustering with GUDHI ToMATo**. Vary the prominence threshold to see which clusters survive in a pair of crescent-shaped point clouds and which regions merge in a photograph of coins. [GUDHI clustering manual](https://gudhi.inria.fr/python/latest/clustering.html)

## Background
This tutorial was originally prepared for the online event:
**[TDA for Applications: Tutorial and Workshop](https://sites.google.com/view/tda-application-tutorial/)** (18-19 June 2020).

## Reference
- **[Persistent Homology - An Introduction via Interactive Examples](https://iuricichf.github.io/ICT/index.html):** A quick and interactive introduction to persistent homology theory.
