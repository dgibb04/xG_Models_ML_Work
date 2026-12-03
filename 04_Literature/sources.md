# Sources

All research the project builds on, grouped by what it supports. The README and validation plan link these where they are used. Add new sources here as well as at the point of use.

Peer-reviewed papers are marked **(peer-reviewed)**. Other sources are practitioner work, which is useful context but carries less weight in the report.

## Data

- MoneyPuck shot data and methodology: https://moneypuck.com/data.htm · https://moneypuck.com/about.htm
- MoneyPuck shot data dictionary: https://peter-tanner.com/moneypuck/downloads/MoneyPuck_Shot_Data_Dictionary.csv

## Hockey expected goals: models, baselines and evaluation

- Macdonald, Lennon & Sturdivant (2012), *Evaluating NHL Goalies, Skaters, and Teams Using Weighted Shots*: https://arxiv.org/abs/1205.1746. An early logistic shot-probability model with ROC AUC 0.764, and the basis for equal shot weighting.
- Younggren & Younggren (2020), *Expected Goals in Hockey: A Review (2004–2020)*: https://docs.google.com/presentation/d/1lT3Iafa2QWpf0JwdzG8voc0BgVVjHFFf/htmlpresent. Gives the baseline ladder for 5v5 xG, with AUC and log loss on future seasons: distance only 0.732 AUC, logistic with context 0.766, XGBoost 0.776.
- Evolving-Hockey xG model: https://evolving-hockey.com/?p=394. Reports AUC and log loss by strength state (EV 0.782, PP 0.718, SH 0.798 cross-validated AUC), the reason we report results by manpower.
- Sprigings & Toumi (2015): https://hockey-graphs.com/2015/10/01/expected-goals-are-a-better-predictor-of-future-scoring-than-corsi-goals/. Shows xG predicts future scoring better than shot counts, a team-level validity check.
- Noel (2025), *Expected by Whom? A Skill-Adjusted Expected Goals Model for NHL Shooters and Goaltenders*: https://arxiv.org/abs/2511.07703. A LightGBM xG model evaluated with log loss, Brier score and AUC.
- nhlscraper xG vignette: https://ftp.fau.de/cran/web/packages/nhlscraper/vignettes/expected-goals-model.html
- HockeyStats xG methodology: https://hockeystats.com/methodology/expected-goals
- Säfvenberger, *Building an expected goals model in ice hockey*: https://safvenberger.github.io/expected-goals-in-ice-hockey
- Nandakumar, R tutorial deck: https://docs.google.com/presentation/d/1EqFki81LJk7FEf6KGfILqVIwMNXDfty68jsfu3dKBns/htmlpresent. Practitioner comparison: distance-only logistic 0.728 AUC, cross-validated XGBoost 0.769, MoneyPuck 0.771.
- Benasuli, *Modeling Expected Goals in the NHL*: https://medium.com/@jamiebenasuli/modeling-expected-goals-in-the-nhl-38acd584d9ce. Practitioner MoneyPuck-data logistic baseline: AUC 0.756, log loss 0.228.

## Expected goals in other sports: model comparisons and calibration

- Robberechts & Davis (2020), *How data availability affects the ability to learn good xG models*: https://dtai.cs.kuleuven.be/sports/blog/how-data-availability-affects-the-ability-to-learn-good-xg-models. Argues calibrated probabilities are the main goal of an xG model, and that AUC alone can hide poor calibration. This is why log loss is our primary metric.
- Mead, O'Hare & McMenemy (2023), *Expected goals in football: Improving model performance and demonstrating value*, PLOS One 18(4): e0282295 **(peer-reviewed)**: https://pmc.ncbi.nlm.nih.gov/articles/PMC10075453/. Compares logistic, MLP, random forest, AdaBoost and XGBoost. Tuned XGBoost was best (log loss 0.2818 vs. 0.2856 for logistic). It lists SVMs among xG approaches but does not test one.
- Hewitt & Karakuş (2023), *A Machine Learning Approach for Player and Position Adjusted Expected Goals in Football*: https://arxiv.org/abs/2301.13052. Uses logistic regression and gradient boosting.
- *Expected Goals Modeling in Football: A Comparative Approach Using Classical and Machine Learning Methods* (2025): https://zenodo.org/records/16034196. Compares logistic regression, LDA, bagging, random forest and neural networks.
- Fairchild, Pelechrinis & Kokkodis (2018), *Spatial analysis of shots in MLS*, Journal of Sports Analytics **(peer-reviewed)**: https://journals.sagepub.com/doi/10.3233/JSA-170207. Compares the Brier score with a constant-rate reference (0.15 vs. 0.19), the same skill-score idea we use.

**SVMs in xG research.** We found no published hockey xG model that uses an SVM, and no soccer study that reports SVM results against other models. A Turkish Super League shot study reportedly compares SVM and Naive Bayes, but we could not access it, so it is not cited. Our SVM results therefore have no external benchmark.

## Support vector machines and probability calibration

- Cortes & Vapnik (1995), *Support-Vector Networks* **(peer-reviewed)**: https://doi.org/10.1007/BF00994018
- Hsu, Chang & Lin, *A Practical Guide to Support Vector Classification*: https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf. The source for standardizing inputs and searching C and gamma on a log2 grid.
- Keerthi & Lin (2003), *Asymptotic Behaviors of Support Vector Machines with Gaussian Kernel*, Neural Computation 15(7) **(peer-reviewed)**: https://doi.org/10.1162/089976603321891855. Shows that small gamma with large C approaches a linear SVM. This explains why our first RBF grid was over-regularized.
- Platt (1999), *Probabilistic Outputs for Support Vector Machines*: https://home.cs.colorado.edu/~mozer/Teaching/syllabi/6622/papers/Platt1999.pdf. The sigmoid calibration used for every SVM.
- Niculescu-Mizil & Caruana (2005), *Predicting Good Probabilities with Supervised Learning*, ICML **(peer-reviewed)**: https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf. Raw scores from SVMs and boosted trees need calibration before they can be used as probabilities. Check the paper's specific results before quoting them.
- scikit-learn SVC computational notes: https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html. Kernel SVM fit time grows at least quadratically with the number of shots, the reason for 20,000-shot fitting samples.
- Williams & Seeger (2000), *Using the Nyström Method to Speed Up Kernel Machines*, NIPS 13 **(peer-reviewed)**: https://papers.nips.cc/paper/1866-using-the-nystrom-method-to-speed-up-kernel-machines. Approximates the kernel matrix from a subset of landmark shots, so a linear SVM can stand in for an RBF SVM on the full data.
- Rahimi & Recht (2007), *Random Features for Large-Scale Kernel Machines*, NIPS 20 **(peer-reviewed)**: https://papers.nips.cc/paper/3182-random-features-for-large-scale-kernel-machines. Random Fourier features approximate the RBF kernel so fast linear methods can train on large datasets. An alternative to Nyström.

## Validation and model selection

- Roberts et al. (2017), *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure*, Ecography **(peer-reviewed)**: https://doi.org/10.1111/ecog.02881. Supports whole-game blocked folds.
- scikit-learn StratifiedGroupKFold: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html
- Cawley & Talbot (2010), *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*, JMLR **(peer-reviewed)**: https://www.jmlr.org/papers/v11/cawley10a.html. The reason for small grids and the improvement rule.

## Hyperparameter tuning by model family

- Probst, Boulesteix & Bischl (2019), *Tunability: Importance of Hyperparameters of Machine Learning Algorithms*, JMLR **(peer-reviewed)**: https://www.jmlr.org/papers/v20/18-444.html. Which hyperparameters matter for each model family.
- Bergstra & Bengio (2012), *Random Search for Hyper-Parameter Optimization*, JMLR **(peer-reviewed)**: https://www.jmlr.org/papers/v13/bergstra12a.html. Fixed-budget random search.
- Probst, Wright & Boulesteix (2019), *Hyperparameters and tuning strategies for random forest*, WIREs Data Mining and Knowledge Discovery **(peer-reviewed)**: https://doi.org/10.1002/widm.1301. Random forest search ranges.
- Friedman (2001), *Greedy Function Approximation: A Gradient Boosting Machine*, Annals of Statistics **(peer-reviewed)**: https://doi.org/10.1214/aos/1013203451. Learning rate and number of trees in gradient boosting.
- Bengio (2012), *Practical Recommendations for Gradient-Based Training of Deep Architectures*: https://arxiv.org/abs/1206.5533. MLP tuning priorities.
- Prechelt (1998), *Early Stopping — But When?*, in Neural Networks: Tricks of the Trade **(peer-reviewed)**: https://doi.org/10.1007/3-540-49430-8_3. MLP early stopping.

## Software

- scikit-learn LogisticRegression: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- scikit-learn GaussianNB: https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html
