"""Library code for the ECE 771 deblurring project.

priors            MAP penalties (Tikhonov, Huber, total variation, hyper-Laplacian) and the ADMM solver
methods           inverse and Wiener filters, Landweber, Richardson-Lucy, unsupervised Wiener-Hunt,
                  wavelet l1 and plug-and-play
lambda_selection  discrepancy principle and Monte-Carlo SURE for choosing the regularization weight
paths             project folders (datasets, degradations, results)
plotting          shared figure style
"""
