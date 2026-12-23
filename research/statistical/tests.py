import numpy as np
import scipy.stats as stats

def cohens_d(group1, group2):
    """Compute Cohen's d effect size."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
    d = (np.mean(group1) - np.mean(group2)) / np.sqrt(pooled_var)
    return float(d)

def mean_confidence_interval(data, confidence=0.95):
    """Calculate the confidence interval for the mean of a sample."""
    a = 1.0 * np.array(data)
    n = len(a)
    m, se = np.mean(a), stats.sem(a)
    h = se * stats.t.ppf((1 + confidence) / 2., n-1)
    return float(m - h), float(m + h)

def compare_models(metric_scores_model1, metric_scores_model2, paired=True):
    """
    Compare two models across multiple folds or seeds using t-tests.
    """
    if paired:
        t_stat, p_val = stats.ttest_rel(metric_scores_model1, metric_scores_model2)
    else:
        t_stat, p_val = stats.ttest_ind(metric_scores_model1, metric_scores_model2)
        
    return {
        "t_statistic": float(t_stat),
        "p_value": float(p_val),
        "effect_size_cohens_d": cohens_d(metric_scores_model1, metric_scores_model2),
        "significant_0_05": bool(p_val < 0.05)
    }
