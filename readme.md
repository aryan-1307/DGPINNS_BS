This project implements a Data-Guided Physics-Informed Neural Network (DG-PINN) for European call option pricing and implied volatility surface learning using the Black-Scholes PDE. Python Files

fetch.py → Downloads and processes AAPL options data model.py → Contains neural networks and PDE residual function train.py → Trains the DG-PINN model run.py → Runs the full DG-PINN pipeline accuracy.py → Computes numerical evaluation metrics baseline.py → Implements PINN baseline and comparison

Generated Output Files

options_data.csv → Processed options dataset dgpinn_best.pt → Best trained DG-PINN model results.csv → DG-PINN prediction results results.png->DG-PINN plots numerical_results.csv → DG-PINN numerical metrics pinn_best.pt → Best trained vanilla PINN model pinn_results.csv → PINN prediction results comparison_results.csv → Numerical comparison between PINN and DG-PINN comparison.png → Visual comparison plots between PINN and DG-PINN