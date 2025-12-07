import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator

class DecisionCurveAnalysis(BaseEstimator):
    """
    Decision Curve Analysis (DCA) for assessing the clinical utility of models.
    
    This class calculates the Net Benefit of a prediction model across a range of 
    threshold probabilities and compares it to 'Treat All' and 'Treat None' strategies.
    """

    def __init__(self, thresholds=np.arange(0.01, 1.00, 0.01)):
        """
        Parameters
        ----------
        thresholds : array-like, default=np.arange(0.01, 1.00, 0.01)
            The probability thresholds at which to calculate Net Benefit.
            Values must be strictly between 0 and 1.
        """
        self.thresholds = thresholds

    def _calculate_net_benefit(self, y_true, y_pred_binary, threshold):
        """
        Calculates Net Benefit for a specific set of predictions at a specific threshold.
        Formula: (TP / N) - (FP / N) * (pt / (1 - pt))
        """
        n = len(y_true)
        tp = np.sum((y_true == 1) & (y_pred_binary == 1))
        fp = np.sum((y_true == 0) & (y_pred_binary == 1))
        
        # Exchange rate: value of a TP vs harm of an FP
        exchange_rate = threshold / (1.0 - threshold)
        
        net_benefit = (tp / n) - (fp / n) * exchange_rate
        return net_benefit

    def fit(self, y_true, y_prob):
        """
        Calculate Net Benefit for the Model, Treat All, and Treat None.
        
        Parameters
        ----------
        y_true : array-like
            True binary labels (0 or 1).
        y_prob : array-like
            Predicted probabilities from the model.
        """
        self.y_true_ = np.array(y_true)
        self.y_prob_ = np.array(y_prob)
        self.prevalence_ = np.mean(self.y_true_)
        
        # 1. Calculate Model Net Benefit
        self.net_benefit_model_ = []
        for pt in self.thresholds:
            y_pred_binary = (self.y_prob_ >= pt).astype(int)
            nb = self._calculate_net_benefit(self.y_true_, y_pred_binary, pt)
            self.net_benefit_model_.append(nb)
            
        # 2. Calculate "Treat All" Net Benefit
        # Strategy: Predict 1 for everyone
        self.net_benefit_all_ = []
        y_all_ones = np.ones_like(self.y_true_)
        for pt in self.thresholds:
            nb = self._calculate_net_benefit(self.y_true_, y_all_ones, pt)
            self.net_benefit_all_.append(nb)
            
        # 3. Calculate "Treat None" Net Benefit
        # Strategy: Predict 0 for everyone. Net Benefit is always 0.
        self.net_benefit_none_ = np.zeros_like(self.thresholds)
        
        return self

    def plot(self, ax=None, model_label='Model', color='red'):
        """
        Plots the Decision Curve.
        """
        if not hasattr(self, 'net_benefit_model_'):
            raise ValueError("This instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))

        # Plot Treat All (Reference)
        ax.plot(self.thresholds, self.net_benefit_all_, linestyle=':', color='gray', label='Treat All')
        
        # Plot Treat None (Reference)
        ax.plot(self.thresholds, self.net_benefit_none_, linestyle='-', color='black', label='Treat None')
        
        # Plot Model
        ax.plot(self.thresholds, self.net_benefit_model_, color=color, linewidth=2, label=model_label)
        
        # Formatting for academic style
        ax.set_ylim(bottom=-0.05, top=max(self.prevalence_, max(self.net_benefit_model_)) + 0.05)
        ax.set_xlim(0, 1)
        ax.set_xlabel('Threshold Probability')
        ax.set_ylabel('Net Benefit')
        ax.set_title('Decision Curve Analysis')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.5)
        
        return ax