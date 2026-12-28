# Tutorial on Topological Data Analysis
*Written by Shizuo Kaji*

Hands-on notebooks on topological data analysis (TDA) with Python. Every notebook runs in Google Colaboratory, so no local setup is needed. The explanations are written in English and Japanese.

Python によるトポロジカルデータ解析（TDA）の実習用ノートブックです．どれも Google Colaboratory でそのまま実行できます．説明は英語と日本語の両方で書いてあります．

![Topological data analysis pipeline: input data (point clouds, images and volumes, time series, graphs and videos) to filtrations (Vietoris–Rips, Alpha, DTM, cubical, sublevel, zigzag, extended, multiparameter) to persistence diagrams (H0, H1, H2) to downstream analysis (distances and statistics, vectorisation and machine learning, optimisation).](docs/assets/scheme.svg)

## In the browser

[TDA in the browser](https://shizuo-kaji.github.io/TutorialTopologicalDataAnalysis/) is a small web app for trying persistent homology without Python. It has five pages: point clouds, images, time series, distances between diagrams, and optimisation. Each follows one of the notebooks below. The app covers only a part of what the notebooks do, and computes H0 and H1 for small data.

[ブラウザで試す TDA](https://shizuo-kaji.github.io/TutorialTopologicalDataAnalysis/) は，Python を使わずにパーシステントホモロジーを試せる小さな Web アプリです．点群，画像，時系列，図の間の距離，最適化の五つのページがあり，それぞれ下のノートブックの一つに対応しています．扱うのはノートブックの内容の一部で，小さなデータの H0 と H1 を計算します．

The app is plain HTML and JavaScript in [`docs/`](docs/), with no build step. To run it locally:

```bash
python3 -m http.server --directory docs
```

and open `http://localhost:8000`.

## Notebooks

The badge opens a notebook in Colab. The notebooks do not depend on each other, so you can start anywhere. If persistent homology is new to you, begin with 0 and 1.

| | Notebook | Contents | Colab |
| :-: | --- | --- | --- |
| 0 | [Interactive persistent homology](PersistentHomology_Interactive.ipynb) | Move sliders and watch a complex and its barcode change: Vietoris–Rips complexes, weighted graphs, signals and images.<br>スライダーを動かして，複体とバーコードの変化を見る入門． | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shizuo-kaji/TutorialTopologicalDataAnalysis/blob/master/PersistentHomology_Interactive.ipynb) |
| 1 | [Point clouds](01_PointClouds.ipynb) | Vietoris–Rips, alpha and DTM filtrations, persistence diagrams and images, H0 and single-linkage clustering, distances between diagrams.<br>点群の PH，パーシステンス図とその間の距離． | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shizuo-kaji/TutorialTopologicalDataAnalysis/blob/master/01_PointClouds.ipynb) |
| 2 | [Images](02_Images.ipynb) | Cubical complexes (V- and T-constructions), distance transform, representative cycles, classification with persistence images.<br>画像の PH，距離変換，代表サイクル，分類． | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shizuo-kaji/TutorialTopologicalDataAnalysis/blob/master/02_Images.ipynb) |
| 3 | [Periodic images, volumes and videos](03_VolumesAndVideos.ipynb) | Periodic boundary conditions, 3D volumes, zigzag persistence for time-varying images.<br>周期境界，三次元ボリューム，動画の zigzag persistence． | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shizuo-kaji/TutorialTopologicalDataAnalysis/blob/master/03_VolumesAndVideos.ipynb) |
| 4 | [Time series](04_TimeSeries.ipynb) | Sublevel filtration and delay embedding of signals; regression of a frequency, compared with an LSTM.<br>時系列の下位集合フィルトレーションと遅延埋め込み，回帰． | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shizuo-kaji/TutorialTopologicalDataAnalysis/blob/master/04_TimeSeries.ipynb) |
| 5 | [Distances, stability and statistics](05_DistancesAndStatistics.ipynb) | Bottleneck and Wasserstein distances, stability, persistence landscapes, permutation tests.<br>図の間の距離，安定性，ランドスケープと置換検定． | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shizuo-kaji/TutorialTopologicalDataAnalysis/blob/master/05_DistancesAndStatistics.ipynb) |
| 6 | [Variants of persistent homology](06_VariantsOfPersistence.ipynb) | Coefficient fields and torsion, extended persistence on graphs, multiparameter persistence.<br>係数体とねじれ，拡張パーシステンス，マルチパラメータ． | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shizuo-kaji/TutorialTopologicalDataAnalysis/blob/master/06_VariantsOfPersistence.ipynb) |
| 7 | [Dimension reduction, classification and clustering](07_MachineLearning.ipynb) | PCA, t-SNE, UMAP and Mapper on handwritten digits; PH features for a classifier; ToMATo clustering.<br>次元削減と Mapper，分類の特徴量，ToMATo によるクラスタリング． | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shizuo-kaji/TutorialTopologicalDataAnalysis/blob/master/07_MachineLearning.ipynb) |
| 8 | [Optimisation with PyTorch](08_Optimisation.ipynb) | Gradients of birth and death values; persistence terms in loss functions for images, point clouds and graph drawings.<br>PH を損失関数に組み込んだ最適化． | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shizuo-kaji/TutorialTopologicalDataAnalysis/blob/master/08_Optimisation.ipynb) |

Each of the notebooks 1–8 runs from top to bottom in under a minute on a laptop CPU, not counting the installation of packages.

## Running locally

```bash
pip install -r requirements.txt
```

Then open the notebooks in Jupyter. The first code cell of each notebook also installs whatever is missing.

## Background

This tutorial was first prepared for the online event [TDA for Applications: Tutorial and Workshop](https://sites.google.com/view/tda-application-tutorial/) (18–19 June 2020) and has been extended since. It used to be a single notebook, `TopologicalDataAnalysisWithPython.ipynb`; that file now only lists the parts above.

## References

- [Persistent Homology - An Introduction via Interactive Examples](https://iuricichf.github.io/ICT/index.html): a quick, interactive introduction to the theory of persistent homology.
- Software used in the notebooks: [CubicalRipser](https://github.com/shizuo-kaji/CubicalRipser) for cubical complexes, [Ripser.py](https://ripser.scikit-tda.org/) and [GUDHI](https://gudhi.inria.fr/) for simplicial complexes, Mapper and ToMATo, and [multipers](https://davidlapous.github.io/multipers/) for multiparameter persistence.
