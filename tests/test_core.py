import numpy as np
from src.dca.core import DecisionCurveAnalysis

# 1. Simulate Data (e.g., 500 patients)
np.random.seed(42)
N = 500
# True status (30% prevalence of disease)
y_true = np.random.binomial(1, 0.3, N)
# Model predictions (add some noise to true status to simulate a decent model)
noise = np.random.normal(0, 0.2, N)
y_prob = 0.3 * y_true + 0.5 + noise
# Clip to 0-1 range
y_prob = np.clip(y_prob, 0, 1)

# 2. Run DCA
dca = DecisionCurveAnalysis(thresholds=np.arange(0.01, 1.0, 0.01))
dca.fit(y_true, y_prob)

# 3. Plot
dca.plot()
import matplotlib.pyplot as plt
plt.show()