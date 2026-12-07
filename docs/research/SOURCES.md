# Source links and access register

Access snapshot: **2026-12-07**.

The repository does not redistribute third-party PDFs unless their license explicitly permits it. Use the stable publisher, proceedings, DOI, official-documentation, or arXiv links below.

## Target encoding and leakage control

1. scikit-learn developers, **TargetEncoder API**  
   https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html

2. scikit-learn developers, **Target Encoder's Internal Cross-Fitting**  
   https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html

3. Micci-Barreca, D. (2001), **A Preprocessing Scheme for High-Cardinality Categorical Attributes in Classification and Prediction Problems**  
   Bibliographic record: https://dblp.org/rec/journals/sigkdd/Micci-Barreca01.html

4. Pargent, F., Pfisterer, F., Thomas, J., and Bischl, B. (2022), **Regularized Target Encoding Outperforms Traditional Methods in Supervised Machine Learning with High Cardinality Features**  
   DOI: https://doi.org/10.1007/s00180-022-01207-6

5. Prokhorenkova, L. et al. (2018), **CatBoost: Unbiased Boosting with Categorical Features**  
   NeurIPS: https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html  
   arXiv: https://arxiv.org/abs/1706.09516

## Binning

6. Navas-Palencia, G. (2020), **Optimal Binning: Mathematical Programming Formulation**  
   arXiv: https://arxiv.org/abs/2001.08025

## Variable clustering and mixed-data components

7. Chavent, M., Kuentz-Simonet, V., Liquet, B., and Saracco, J. (2012), **ClustOfVar: An R Package for the Clustering of Variables**  
   Journal of Statistical Software: https://www.jstatsoft.org/article/view/v050i13  
   arXiv: https://arxiv.org/abs/1112.0295

8. Audigier, V., Husson, F., and Josse, J. (2016), **A Principal Components Method to Impute Missing Values for Mixed Data**  
   Publisher and bibliographic databases should be used according to institutional access.

9. SAS Institute Inc., **SAS/STAT 15.1 User's Guide: The VARCLUS Procedure**  
   https://support.sas.com/documentation/onlinedoc/stat/151/varclus.pdf  
   Consulted 2026-12-07. This is the external specification for the centroid, covariance, PROPORTION, and scoring options. It is not evidence that `varclus-ace` reproduces PROC VARCLUS. See [PROC VARCLUS gap](../PROC_VARCLUS_GAP.md).

## Rotation

10. Neuhaus, J. O. and Wrigley, C. (1954), **Application of the Quartimax Method of Rotation to Thurstone's Primary Mental Abilities Study**  
   DOI: https://doi.org/10.1007/BF02289011

11. Kaiser, H. F. (1958), **The Varimax Criterion for Analytic Rotation in Factor Analysis**  
    DOI: https://doi.org/10.1007/BF02289233

## Numerical linear algebra

12. Golub, G. H. and Van Loan, C. F. (2013), **Matrix Computations**, 4th edition, Johns Hopkins University Press.

## Source-use boundary

These sources support design choices and validation principles. The exact current implementation is defined by the repository source and the [mathematical specification](../MATHEMATICAL_SPECIFICATION.md). External references should not be used to infer capabilities that are absent from the current code.
