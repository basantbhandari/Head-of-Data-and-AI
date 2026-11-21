### 1.1 Explain the bias-variance trade-off.

The expected prediction error of a model on new data splits into three parts: **bias** (error from wrong or too-simple assumptions), **variance** (error from sensitivity to the particular training sample) and **irreducible noise**. Making a model more flexible usually lowers bias and raises variance, so the goal is the complexity that minimises their sum on unseen data.

For squared error, at a point $x$ with true function $f$ and noise variance $\sigma^2$:

$$
E\left[(y - \hat f(x))^2\right] = \left(E[\hat f(x)] - f(x)\right)^2 + \mathrm{Var}(\hat f(x)) + \sigma^2
$$

| | High bias | High variance |
| --- | --- | --- |
| Symptom | Underfitting: training and validation error both high | Overfitting: low training error, much higher validation error |
| Example | Linear model on a strongly non-linear problem | Deep unpruned tree, 1-nearest neighbour |
| Fixes | More features, more flexible model, less regularisation, boosting | More data, regularisation, simpler model, bagging, early stopping |

**Practical points**

- Diagnose with learning curves: if training and validation errors converge at a high value, more data will not help (bias); a persistent gap means variance, and more data or regularisation will help.
- Ensembles attack each side: bagging and random forests reduce variance, boosting reduces bias (see 9.7).
- Modern over-parameterised networks can generalise well despite fitting training data perfectly (double descent, see 11.30), so the classical U-shaped curve is a guide, not a law.

See 8.6 for the full machine learning treatment.

### 1.2 What are the most common probability distributions, and where do they appear in machine learning?

A probability distribution describes how likely each value of a random variable is. Knowing the common ones matters because the assumed distribution of the data or target decides the right loss function, transformation and statistical test.

| Distribution | Type | Describes | Where it shows up in ML |
| --- | --- | --- | --- |
| **Normal (Gaussian)** | Continuous | Sums of many small effects (central limit theorem) | Regression residuals, weight initialisation, Gaussian mixtures, Gaussian Naive Bayes, Gaussian processes, VAE prior, z-score anomaly detection |
| **Bernoulli** | Discrete | One yes or no trial | Binary classification output (sigmoid with binary cross-entropy), dropout masks |
| **Binomial** | Discrete | Number of successes in $n$ trials | Conversion counts, A/B test analysis |
| **Categorical or multinomial** | Discrete | One of $K$ outcomes, or counts over $K$ | Softmax classifiers, LLM next-token sampling, multinomial Naive Bayes |
| **Poisson** | Discrete | Count of events per interval | Orders or calls per hour, Poisson regression, demand forecasting |
| **Exponential** | Continuous | Time between Poisson events | Time-to-event, queueing and latency |
| **Uniform** | Both | Equally likely outcomes | Random initialisation, random hyperparameter search, simulation |
| **Beta** | Continuous on $[0, 1]$ | Uncertainty about a probability | Bayesian A/B testing, Thompson sampling |
| **Dirichlet** | Multivariate on the simplex | Uncertainty about a probability vector | Topic models (LDA), priors for categorical data |
| **Gamma** | Continuous, positive | Waiting time for several events, positive skewed values | Insurance claims, priors for precision or rates |
| **Student's t** | Continuous, heavy tails | Means of small samples | t-tests, t-SNE, robust regression |
| **Log-normal, power law (Zipf)** | Continuous or discrete | Skewed positive values, long tails | Income, prices, latency; word frequencies, item popularity (see 1.47) |

**Quick distinctions**

- Fixed number of trials and a count of successes: binomial. Count of events in an interval with no fixed number of trials: Poisson (see 1.12).
- Single trial: Bernoulli; many categories: categorical or multinomial.
- Waiting time for one event: exponential; for several: gamma.

**Why it matters:** the distribution maps to the loss (squared error assumes Gaussian noise, cross-entropy assumes Bernoulli or categorical, Poisson deviance suits counts), to the transformation (log for log-normal data) and to the test (t-test for means of roughly normal data, chi-square for counts). Questions 1.3 to 1.11 cover the individual distributions.

### 1.3 What is the normal distribution and its functions?

##### Normal Distribution

A **normal distribution** is a continuous probability distribution with a **symmetric, bell-shaped curve**. It is widely used to model continuous data such as measurements, errors, and test scores.

- It is **symmetric around the mean**.
- **Mean = Median = Mode**.
- It is determined by:
  - **Mean ($\mu$):** controls the center.
  - **Standard deviation ($\sigma$):** controls the spread.
- Most observations are close to the mean, while extreme values are less likely.

##### Important Functions

1. **Probability Density Function (PDF)**
   - Describes the likelihood density of values.
   - The total area under the curve equals **1**.
2. **Cumulative Distribution Function (CDF)**
   - Gives the probability that a random variable is **less than or equal to a given value**.
3. **Quantile Function (PPF)**
   - The inverse of the CDF.
   - Finds the value corresponding to a given probability or percentile.
4. **Z-score**
   - Measures how many standard deviations a value is away from the mean.
   - Useful for standardizing values and comparing observations.

##### 68–95–99.7 Rule

- **68%** of values → within 1 standard deviation
- **95%** → within 2 standard deviations
- **99.7%** → within 3 standard deviations

**In short:** The normal distribution models continuous data around a mean, and its **PDF, CDF, PPF, and z-score** are commonly used for probability and statistical analysis.

### 1.4 What is the exponential distribution?

The exponential distribution models the **waiting time until the next event** when events occur independently at a constant average rate $\lambda$ (a Poisson process). It is the continuous counterpart of "time between Poisson arrivals".

**Formulas** for $x \ge 0$:

$$
f(x) = \lambda e^{-\lambda x}, \qquad F(x) = P(X \le x) = 1 - e^{-\lambda x}
$$

- Mean $1/\lambda$, variance $1/\lambda^2$, so the standard deviation equals the mean.
- Right-skewed: many short waits, a few long ones. Median is $\ln 2 / \lambda$, below the mean.

**Memoryless property:** $P(X \gt s + t \mid X \gt s) = P(X \gt t)$. Having waited 10 minutes tells you nothing about how much longer you will wait. It is the only continuous distribution with this property, which is exactly why it is often a poor model for component lifetimes that wear out.

**Example:** if a support queue receives 12 tickets per hour ($\lambda = 0.2$ per minute), the probability that the next ticket arrives within 5 minutes is $1 - e^{-1} \approx 0.63$.

**Applications:** time between customer arrivals or requests, queueing models, time to failure for components with a constant hazard rate, survival analysis baselines.

**Related distributions:** the sum of $k$ independent exponentials is gamma distributed (see 1.10); Weibull generalises it to increasing or decreasing hazard rates, which is more realistic for wear-out or early failures.

### 1.5 What is the binomial distribution?

The binomial distribution gives the probability of observing $k$ successes in $n$ **independent** trials when each trial succeeds with the same probability $p$. It is the sum of $n$ independent Bernoulli trials.

**Probability mass function**

$$
P(X = k) = \binom{n}{k} p^k (1 - p)^{n - k}, \qquad k = 0, 1, \ldots, n
$$

- Mean $np$, variance $np(1-p)$.
- Assumptions: fixed $n$, two outcomes per trial, constant $p$, independence.

**Example:** a model is 80 percent accurate; on 10 independent cases, the probability it gets exactly 8 right is $\binom{10}{8}0.8^8 0.2^2 \approx 0.30$.

**Approximations**

- **Normal:** when $np$ and $n(1-p)$ are both at least about 10, $X$ is approximately normal with mean $np$ and variance $np(1-p)$. This underlies the usual z-test for conversion rates in A/B tests.
- **Poisson:** when $n$ is large and $p$ small, $X$ is approximately Poisson with $\lambda = np$ (see 1.12).

**Applications:** conversion counts in experiments, defect counts in a sample, number of correct predictions on a test set (which gives a confidence interval for accuracy).

**Pitfall:** independence and constant $p$ often fail in practice. Clicks from the same user are correlated, so treating every page view as an independent trial understates the variance; analyse at the level of randomisation (the user) instead (see 1.49).

### 1.6 What is the Bernoulli distribution?

##### Bernoulli Distribution

The **Bernoulli distribution** is a discrete probability distribution that models a **single experiment with only two possible outcomes**:

- **Success:** represented by `1`
- **Failure:** represented by `0`
- The probability of success is **$p$**.
- The probability of failure is **$1 - p$**.

**Example:**

For a single coin toss:

- Heads = success
- Tails = failure

##### Bernoulli vs. Binomial

- **Bernoulli:** One trial.
- **Binomial:** Multiple independent Bernoulli trials and counts the total number of successes.

### 1.7 What is the multinomial distribution?

##### Multinomial Distribution

The **multinomial distribution** is a generalization of the **binomial distribution** that models the number of outcomes in **multiple categories** over a fixed number of independent trials.

- Each trial has **more than two possible outcomes**.
- The number of trials is fixed.
- Each trial belongs to exactly **one category**.
- Each category has its own probability.
- The probabilities of all categories add up to **1**.

**Example:**

If a six-sided die is rolled 20 times, the multinomial distribution can model how many times each number (1–6) appears.

##### Binomial vs. Multinomial

- **Binomial:** 2 possible categories → success/failure.
- **Multinomial:** 3 or more possible categories.

### 1.8 What is the lognormal distribution?

##### Lognormal Distribution

The **lognormal distribution** is a continuous probability distribution for a positive-valued variable whose **natural logarithm follows a normal distribution**.

- The variable can only take **positive values** ($X \gt 0$).
- It is typically **right-skewed**, with a long tail toward larger values.
- It is useful when values grow through **multiplicative effects** rather than additive effects.
- If $X$ is lognormally distributed, then $\ln(X)$ follows a normal distribution.

##### Examples

- Income and wealth distributions
- Stock prices and financial returns
- Product lifetimes
- File sizes and network traffic
- Biological measurements

##### Normal vs. Lognormal

- **Normal:** Can take positive or negative values and is symmetric.
- **Lognormal:** Only positive values and is usually right-skewed.

### 1.9 What is a logistic distribution?

##### Logistic Distribution

The **logistic distribution** is a continuous probability distribution that is **symmetric and bell-shaped**, similar to the normal distribution, but has **heavier tails**.

- It is centered around a **location parameter**, which determines the center.
- A **scale parameter** controls how spread out the distribution is.
- It is symmetric around its center.
- Its heavier tails make extreme values somewhat more likely than under a normal distribution.
- Its **CDF has an S-shaped (sigmoid) curve**, which is especially useful in classification.

##### Applications

- **Logistic regression**
- Binary classification
- Modeling probabilities
- Growth and dose-response models
- Statistical modeling of bounded probabilities

**Normal vs. Logistic:**

- **Normal:** lighter tails.
- **Logistic:** heavier tails and a sigmoid CDF.

### 1.10 What is the gamma distribution and its functions?

##### Gamma Distribution

The **gamma distribution** is a continuous probability distribution used to model **positive-valued quantities**, especially **waiting time until multiple events occur**.

- It only takes **positive values** ($X \gt 0$).
- It is generally **right-skewed**, although its shape can vary.
- It is defined by two parameters:
  - **Shape ($\alpha$):** controls the shape of the distribution.
  - **Rate ($\beta$):** controls the rate at which events occur.
- It generalizes the **exponential distribution**. The exponential distribution models the waiting time for one event, while the gamma distribution can model the waiting time for multiple events.

##### Common Functions

1. **Probability Density Function (PDF)**
   - Describes the probability density of different values.
   - Used to calculate probabilities over ranges.
2. **Cumulative Distribution Function (CDF)**
   - Gives the probability that the random variable is **less than or equal to a given value**.
3. **Quantile Function (PPF)**
   - The inverse of the CDF.
   - Finds the value corresponding to a given probability or percentile.

##### Applications

- Waiting time for multiple events
- Reliability and failure-time analysis
- Queueing systems
- Insurance claim modeling
- Bayesian statistics
- Modeling rainfall and other positive continuous measurements

### 1.11 What is the Poisson distribution, and what is its probability function?

##### Poisson Distribution

The **Poisson distribution** is a discrete probability distribution used to model the **number of times an event occurs within a fixed interval of time, space, or area**, when events occur independently at a constant average rate.

- It is a **discrete distribution**.
- The random variable represents the **number of events**: $0, 1, 2, \ldots$
- It has one parameter, **$\lambda$ (lambda)**, which represents the average number of events in the interval.
- The mean and variance are both **$\lambda$**.
- Examples:
  - Number of customers arriving at a store per hour.
  - Number of calls received by a call center per minute.
  - Number of defects in a manufactured product.

##### Main Function

**Probability Mass Function (PMF)**

The PMF gives the probability of observing exactly **k events** in the interval.

$$
P(X = k) = \frac{e^{-\lambda} \lambda^k}{k!}
$$

where:

- $\lambda$ = average event rate
- $k$ = number of events
- $e$ = Euler's number

##### Other Functions

- **CDF:** Gives the probability of observing **k or fewer events**.
- **Mean:** $\lambda$
- **Variance:** $\lambda$
- **Standard deviation:** $\sqrt{\lambda}$

### 1.12 When would you use a Poisson distribution over a Binomial distribution?

##### Poisson vs. Binomial Distribution

Use a **Poisson distribution** when you want to model the **number of events occurring within a fixed interval**, while a **Binomial distribution** is used when you have a **fixed number of trials** with two possible outcomes.

- **Use Binomial when:**
  - The number of trials is fixed ($n$).
  - Each trial has two outcomes: success/failure.
  - The probability of success ($p$) is known or estimated.
  - Example: Number of defective products among **100 inspected products**.
- **Use Poisson when:**
  - You are counting events within a fixed **time, space, area, or volume**.
  - There is no fixed number of trials.
  - Events occur independently at a roughly constant average rate ($\lambda$).
  - Example: Number of customers arriving at a store **per hour**.

##### Simple Rule

> **Fixed number of trials → Binomial**
>
> **Fixed interval and count of events → Poisson**

**Link between them:** when $n$ is large and $p$ is small, Binomial($n$, $p$) is well approximated by Poisson with $\lambda = np$ (a rule of thumb is $n \ge 20$ and $p \le 0.05$). For example, the number of fraudulent transactions among 100,000 with a fraud rate of 0.01 percent is approximately Poisson with $\lambda = 10$.

**Check the assumption:** real count data are often **overdispersed** (variance larger than the mean) because events cluster, for example a few heavy users generate many orders. Then use a negative binomial model instead of Poisson.

### 1.13 What are variance and standard deviation?

Both measure how spread out values are around the mean. **Variance** is the average squared deviation from the mean; **standard deviation** is its square root, which brings the measure back to the original units.

$$
\sigma^2 = \frac{1}{N}\sum_{i=1}^{N}(x_i - \mu)^2, \qquad s^2 = \frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar x)^2
$$

- $\sigma^2$ is the population variance; $s^2$ is the sample estimate. Dividing by $n - 1$ (Bessel's correction) makes $s^2$ unbiased, because deviations from the sample mean are slightly smaller than deviations from the true mean.
- Standard deviation $\sigma = \sqrt{\sigma^2}$ has the same unit as the data. For roughly normal data, about 68, 95 and 99.7 percent of values lie within one, two and three standard deviations of the mean.

**Example:** `48, 49, 50, 51, 52` and `10, 30, 50, 70, 90` both have mean 50, but sample standard deviations of about 1.6 and 31.6.

**Related quantities**

- **Standard error** of the mean, $s/\sqrt{n}$: the uncertainty of the estimated mean, not the spread of the data. Confusing the two is a common mistake in reports.
- **Coefficient of variation** $s / \bar x$: spread relative to the mean, for comparing variables on different scales.
- Variance of a sum: $\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\mathrm{Cov}(X, Y)$, the basis of portfolio risk and of ensemble variance reduction.

**Pitfalls:** both are sensitive to outliers (squares amplify large deviations); for skewed or heavy-tailed data use the interquartile range or median absolute deviation. In pandas, `Series.std()` uses $n - 1$ by default while NumPy's `np.std` uses $n$ unless you pass `ddof=1`.

### 1.14 Explain the difference between mean, median, and mode.

##### Mean vs. Median vs. Mode

These are three common measures of **central tendency** used to describe the center of a dataset.

- **Mean**
  - The **average** of all values.
  - Add all values and divide by the number of values.
  - Sensitive to **outliers**.
  - Example: `2, 4, 6` → Mean = `4`.
- **Median**
  - The **middle value** when data is arranged in ascending or descending order.
  - Less affected by outliers than the mean.
  - Example: `2, 4, 6` → Median = `4`.
  - For an even number of values, take the average of the two middle values.
- **Mode**
  - The value that occurs **most frequently**.
  - A dataset can have one mode, multiple modes, or no mode.
  - Example: `2, 3, 3, 5` → Mode = `3`.

##### When to use

| Measure | Best used when |
| --- | --- |
| **Mean** | Data is relatively symmetric without major outliers |
| **Median** | Data is skewed or contains outliers |
| **Mode** | You want the most frequent value or category |

**In short:**

> **Mean = average, Median = middle, Mode = most frequent.**

### 1.15 What is the difference between covariance and correlation, and what do correlation values of +1, 0 and -1 mean?

Both measure how two variables move together. **Covariance** gives the direction of the linear relationship in the variables' own units; **correlation** is covariance scaled by both standard deviations, so it is unit-free, lies between -1 and +1 and also shows strength.

$$
\mathrm{Cov}(X, Y) = E[(X - \mu_X)(Y - \mu_Y)], \qquad \rho_{XY} = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y}
$$

| | Covariance | Correlation |
| --- | --- | --- |
| Range | Unbounded | -1 to +1 |
| Units | Product of the two variables' units | None |
| Changes when you rescale a variable | Yes | No |
| Use | Covariance matrices (PCA, portfolio risk, Gaussian models) | Comparing strength of relationships |

**Interpreting the correlation coefficient**

- **+1:** perfect positive linear relationship; all points lie on an upward line.
- **0:** no linear relationship. There can still be a strong non-linear one: $y = x^2$ on a range symmetric around zero has correlation 0.
- **-1:** perfect negative linear relationship.

**Pitfalls**

- **Outliers:** a single extreme point can create or destroy a correlation; Anscombe's quartet has four very different data sets with identical correlations. Always plot.
- **Non-linear or monotonic relationships:** use Spearman's rank correlation or Kendall's tau; for general dependence use mutual information.
- **Restricted range:** correlation among only top performers understates the population relationship.
- **Aggregation:** correlations of group averages are usually much stronger than correlations between individuals (ecological fallacy).
- **Correlation is not causation** (see 1.16).

```python
import pandas as pd
df[["x", "y"]].corr(method="pearson")    # or "spearman", "kendall"
df[["x", "y"]].cov()
```

### 1.16 Explain correlation versus causation.

**Correlation** means two variables move together; **causation** means changing one would change the other. Correlation is a property of observed data; causation is a claim about what would happen under an intervention, and it needs either an experiment or strong assumptions.

**Why correlated variables may not be causal**

- **Confounding:** a third variable drives both. Ice cream sales and drownings both rise in hot weather.
- **Reverse causation:** hospitals have more sick people, but hospitals do not cause illness.
- **Selection or collider bias:** conditioning on a common effect creates a spurious link (among admitted students, test scores and grades can appear negatively related).
- **Coincidence and multiple testing:** search enough variable pairs and some will correlate by chance (see 1.46).
- **Simpson's paradox:** a trend in every subgroup reverses in the aggregate (see 32.2).

| | Correlation | Causation |
| --- | --- | --- |
| Question | Do they move together? | What happens if I change X? |
| Evidence | Observational data | Randomised experiments, or causal designs on observational data |
| Use | Prediction, monitoring | Decisions and interventions |

**How to establish causation**

1. **Randomised experiments** (A/B tests): randomisation breaks the link with confounders.
2. When experiments are impossible: difference-in-differences, instrumental variables, regression discontinuity, matching or weighting, each with its own assumptions (see Chapter 32).
3. Supporting evidence: a plausible mechanism, dose-response, temporal order, consistency across settings.

**Why it matters for ML:** predictive models exploit correlation, which is fine for forecasting but not for decisions. A churn model may find that customers who call support churn more; reducing calls will not reduce churn. Feature importance and SHAP values are not causal effects.

### 1.17 What are Type I and Type II errors, and how do they relate to statistical power?

A **Type I error** is rejecting a null hypothesis that is actually true (a false positive); a **Type II error** is failing to reject a null hypothesis that is actually false (a false negative). Their probabilities are $\alpha$ and $\beta$, and **power** $= 1 - \beta$ is the probability of detecting a real effect.

| | $H_0$ true (no effect) | $H_0$ false (real effect) |
| --- | --- | --- |
| Reject $H_0$ | **Type I error** (false positive), probability $\alpha$ | Correct detection, probability $1 - \beta$ (power) |
| Fail to reject $H_0$ | Correct | **Type II error** (false negative), probability $\beta$ |

**Examples**

- Medical test: Type I says a healthy person has the disease; Type II misses a sick person.
- A/B test: Type I ships a feature that does nothing (or harms); Type II abandons a feature that works.
- Classification: a false positive is a Type I error, a false negative is Type II.

**Easy memory aid:** Type I is a false alarm, Type II is a missed detection.

**The trade-off**

- For a fixed sample size, lowering $\alpha$ (being stricter) raises $\beta$.
- The only ways to reduce both are **more data**, **less noise** (variance reduction, better measurement) or a **larger true effect**.
- Power depends on $\alpha$, sample size, effect size and variance (see 1.45).

**Choosing which error to protect against** is a business decision: in fraud screening a missed fraud (Type II) may cost more than a false alarm; in drug approval a false claim of efficacy (Type I) is worse. Set $\alpha$ and the target power accordingly, rather than defaulting to 0.05 and 80 percent without thought.

### 1.18 What is a p-value, what does statistical significance mean, and what are the limitations of p-values?

A **p-value** is the probability of seeing a result at least as extreme as the one observed **if the null hypothesis were true**. A result is **statistically significant** when the p-value is below a significance level $\alpha$ chosen in advance (often 0.05), meaning the data would be surprising under the null.

**How to read it**

- $H_0$: no effect, no difference or no relationship. $H_1$: there is one.
- Small p-value: the data are hard to explain by chance alone under $H_0$, so reject $H_0$.
- Large p-value: the data are compatible with $H_0$; you **fail to reject** it. This is not proof that $H_0$ is true, and it is not "accepting" anything; the study may simply be underpowered.

**What a p-value is not**

- Not the probability that $H_0$ is true.
- Not the probability that the result is a fluke, or that it will replicate.
- Not a measure of effect size or importance: $p = 0.01$ does not mean a 99 percent chance that the effect is real.

**Limitations**

- **Sample size dependence:** with millions of users, trivially small effects become significant; with small samples, important effects are not. Always report the effect size with a confidence interval.
- **Multiple testing:** testing many metrics or segments guarantees some false positives (see 1.46).
- **Peeking and p-hacking:** stopping a test when $p$ dips below 0.05, or trying many analyses and reporting the best, inflates the false positive rate far beyond $\alpha$.
- **Assumption sensitivity:** independence, the correct variance estimate and distributional assumptions all matter; correlated observations (several events per user) make p-values too small.
- **Arbitrary threshold:** $p = 0.049$ and $p = 0.051$ are practically the same evidence.

**Good practice:** pre-register the hypothesis, metric, sample size and $\alpha$; report the effect estimate, its confidence interval and the p-value together; consider practical significance (is the effect worth shipping?) separately from statistical significance.

```python
from scipy import stats
t, p = stats.ttest_ind(treatment, control, equal_var=False)   # Welch's t-test
```

### 1.19 What is hypothesis testing, and when is it used in ML?

##### Hypothesis Testing

- **Hypothesis testing** is a statistical method used to determine whether there is enough evidence in sample data to support a claim about a population.
- It starts with two hypotheses:
  - **Null hypothesis ($H_0$):** No significant effect or difference exists.
  - **Alternative hypothesis ($H_1$):** A significant effect or difference exists.
- A statistical test produces a **p-value**, which is compared with a significance level such as **$\alpha = 0.05$**.
- If **$p \lt \alpha$**, reject $H_0$.
- If **$p \geq \alpha$**, fail to reject $H_0$.

##### When is it used in ML?

- **Feature selection:** Test whether a feature has a statistically significant relationship with the target.
- **Model comparison:** Determine whether one model significantly outperforms another.
- **A/B testing:** Test whether a new model or feature improves performance compared with the existing version.
- **Model evaluation:** Determine whether observed performance differences are likely due to chance.
- **Experimentation:** Test whether a treatment, intervention, or ML system produces a meaningful effect.

### 1.20 What statistical tests would you use to compare two models?

##### Statistical Tests to Compare Two ML Models

It depends on **what you are comparing** and the type of predictions.

- **Paired t-test**
  - Compare the mean performance of two models across multiple folds/runs.
  - Example: Compare accuracy or RMSE from cross-validation.
  - Assumes approximately normally distributed differences.
- **Wilcoxon signed-rank test**
  - Non-parametric alternative to the paired t-test.
  - Useful when performance differences are not normally distributed.
- **McNemar's test**
  - Used for **two classifiers on the same test samples**.
  - Compares their classification errors.
  - Particularly useful for binary classification.
- **Paired bootstrap test**
  - Resample test examples and compare model performance.
  - Useful for metrics such as accuracy, F1, AUC, or RMSE without strong distributional assumptions.
- **Permutation test**
  - Randomly permutes model labels and evaluates whether the observed performance difference is likely due to chance.
  - Flexible and useful for model comparison.

### 1.21 How do you assess if a feature is statistically significant?

##### Assessing Whether a Feature Is Statistically Significant

- **Fit a statistical model**, such as linear or logistic regression, including the feature.
- Examine the feature's **coefficient** and its **p-value**.
- **p-value $\lt \alpha$** (commonly 0.05) → feature is statistically significant.
- **p-value $\geq \alpha$** → insufficient evidence that the feature has a statistically significant effect, given the model and assumptions.
- Use a **confidence interval** for the coefficient:
  - If the interval **does not include 0**, the coefficient is statistically significant at the corresponding confidence level.
  - If it includes 0, it is not.

##### In ML

Statistical significance alone does **not** mean a feature improves the model.

Also check:

- **Cross-validation performance**
- **Feature importance / SHAP**
- **Effect size**
- **Multicollinearity**
- **Out-of-sample performance**

### 1.22 What is a confidence interval, and how is it used?

##### Confidence Interval

- A **confidence interval (CI)** is a range of values used to estimate an unknown population parameter, such as a **mean, proportion, or regression coefficient**.
- It gives an estimate along with the **uncertainty** around that estimate.
- A **95% confidence interval** means that if we repeatedly collected samples and constructed intervals using the same method, about **95% of those intervals would contain the true parameter**.

##### Example

Suppose a model's estimated accuracy improvement is **5%**, with a **95% CI of \[2%, 8%\]**.

- Estimated effect = **5%**
- Plausible range = **2% to 8%**
- Since the interval does **not include 0**, the improvement is statistically significant at the 5% level.

##### How it is used

- Estimate population parameters.
- Measure **uncertainty and precision**.
- Compare effects between models or groups.
- Assess statistical significance.
- In regression, check whether a coefficient's CI includes **0**.

**Short:**

**A confidence interval gives a range of plausible values for a population parameter and shows how uncertain the estimate is.**

### 1.23 What are z-score and t-score? When do you use each?

##### Z-score

- Measures how many **standard deviations** a value is from the population mean.
- Used when the **population standard deviation ($\sigma$) is known** or when working with a standardized population.
- Follows the **standard normal distribution**.

##### T-score

- Measures how many standard errors a sample estimate is from the hypothesized population value.
- Used when the **population standard deviation is unknown** and must be estimated from the sample.
- Follows a **t-distribution**, which has heavier tails than the normal distribution.
- Especially useful for **small samples**.

##### Z-score vs T-score

|  | Z-score | T-score |
| --- | --- | --- |
| Standard deviation | Population $\sigma$ known | Population $\sigma$ unknown |
| Distribution | Normal | t-distribution |
| Small samples | Less appropriate | Appropriate |
| Large samples | Common | Also approaches normal |

**Short:**

**Use Z when $\sigma$ is known; use T when $\sigma$ is unknown and estimated from the sample.**

### 1.24 Explain Bayes' theorem. How is it relevant to Naive Bayes and Bayesian methods?

Bayes' theorem tells you how to update the probability of a hypothesis $A$ after observing evidence $B$:

$$
P(A \mid B) = \frac{P(B \mid A)\thinspace P(A)}{P(B)}, \qquad P(B) = \sum_{a} P(B \mid a)\thinspace P(a)
$$

- **Prior** $P(A)$: belief before the evidence.
- **Likelihood** $P(B \mid A)$: how probable the evidence is if $A$ holds.
- **Evidence** $P(B)$: total probability of the evidence, a normalising constant.
- **Posterior** $P(A \mid B)$: updated belief.

**Worked example (fraud alerts).** 0.5 percent of transactions are fraudulent. A detector flags 90 percent of fraud and 2 percent of legitimate transactions. For a flagged transaction:

$$
P(\text{fraud} \mid \text{flag}) = \frac{0.9 \times 0.005}{0.9 \times 0.005 + 0.02 \times 0.995} \approx 0.18
$$

Only about 18 percent of alerts are real fraud. Ignoring the prior (**base-rate neglect**) is one of the most common reasoning errors in business and medicine.

**Relevance to Naive Bayes:** the classifier picks the class $C$ maximising $P(C)\prod_j P(x_j \mid C)$, applying Bayes' theorem with the assumption that features are conditionally independent given the class (see 9.17).

**Relevance to Bayesian methods**

- **Parameter inference:** treat parameters as random, $p(\theta \mid D) \propto p(D \mid \theta)\thinspace p(\theta)$, and report the full posterior (see 1.26).
- **Regularisation as a prior:** MAP estimation with a Gaussian prior is ridge regression (see 1.25).
- **Sequential updating:** yesterday's posterior is today's prior, used in Bayesian A/B testing and Thompson sampling for bandits.
- **Bayesian optimisation** of hyperparameters and **probabilistic graphical models** (see 9.26).

**What interviewers look for:** the formula, a base-rate example worked through, and the link to precision: in classification, $P(\text{positive} \mid \text{flagged})$ is precision, which collapses when the positive class is rare.

### 1.25 What are maximum likelihood estimation (MLE) and maximum a posteriori (MAP) estimation, and how do they differ?

**MLE** picks the parameters that make the observed data most probable. **MAP** picks the parameters that are most probable given the data **and a prior**, i.e. it maximises the posterior. MAP is MLE plus a penalty from the prior, which is exactly what regularisation is.

$$
\hat\theta_{\text{MLE}} = \arg\max_\theta \sum_i \log p(x_i \mid \theta)
$$

$$
\hat\theta_{\text{MAP}} = \arg\max_\theta \left[\sum_i \log p(x_i \mid \theta) + \log p(\theta)\right]
$$

Logs turn products into sums, which is numerically stable and easier to differentiate.

**Example (coin):** 7 heads in 10 flips. MLE gives $\hat p = 7/10 = 0.7$. With a Beta(2, 2) prior (a mild belief that the coin is fair), MAP gives $(7 + 1)/(10 + 2) \approx 0.67$, pulled towards 0.5. With 7,000 heads in 10,000 flips both give about 0.7: the data overwhelm the prior.

**Losses you already know are MLE**

| Model assumption | Negative log-likelihood |
| --- | --- |
| Gaussian noise | Mean squared error (linear regression) |
| Bernoulli outcome | Binary cross-entropy (logistic regression) |
| Categorical outcome | Categorical cross-entropy (softmax classifiers, LLM pre-training) |
| Poisson counts | Poisson deviance |

**Priors you already know are regularisers**

- Gaussian prior on weights gives an L2 penalty (ridge, weight decay).
- Laplace prior gives an L1 penalty (lasso), which encourages sparsity.
- A uniform prior gives MAP equal to MLE.

| | MLE | MAP |
| --- | --- | --- |
| Uses a prior | No | Yes |
| Small data | Can overfit (a coin with 3 heads in 3 flips gives $\hat p = 1$) | More stable |
| Large data | Same as MAP | Prior matters little |
| Output | Point estimate | Point estimate (the posterior mode), not the full posterior |

**Properties of MLE:** consistent and asymptotically efficient under regularity conditions, invariant to reparameterisation, but biased in small samples (the MLE of variance divides by $n$, see 1.13).

**Limitation of MAP:** it is still a point estimate and ignores posterior uncertainty; full Bayesian inference keeps the whole posterior (see 1.26). See 1.38 for the distinction between probability and likelihood.

### 1.26 How do the Bayesian and frequentist approaches differ, in statistics and in machine learning practice?

The two schools differ in **what probability means**. Frequentists treat probability as long-run frequency and parameters as fixed unknown constants; Bayesians treat probability as a degree of belief and parameters as random variables with distributions that are updated by data.

| | Frequentist | Bayesian |
| --- | --- | --- |
| Probability | Long-run frequency of repeated events | Degree of belief, updated with evidence |
| Parameters | Fixed but unknown | Random variables with a prior $p(\theta)$ |
| Output | Point estimate (MLE), confidence interval, p-value | Posterior $p(\theta \mid D) \propto p(D \mid \theta)\thinspace p(\theta)$, credible interval |
| Interval meaning | 95 percent of intervals built this way would contain the true value | 95 percent probability the parameter lies in this interval, given model and prior |
| Typical ML | MLE-trained models, hypothesis tests, bootstrap | Bayesian regression, Gaussian processes, Bayesian optimisation, MCMC, variational inference |

**Coin example:** a frequentist estimates $\hat p$ from the flips and builds a confidence interval; a Bayesian starts with a Beta prior, updates it to a Beta posterior and reads off any probability statement directly.

**In practice**

- **MAP links them:** L2 regularisation is a Gaussian prior, L1 a Laplace prior (see 1.25). Most regularised ML is Bayesian in flavour even when no one calls it that.
- **With lots of data** the likelihood dominates and both give nearly the same answers; the choice matters most with small data, rare events or strong prior knowledge.
- **A/B testing:** frequentist tests need a fixed sample size and careful handling of peeking; Bayesian analysis reports "probability that B beats A is 94 percent" and expected loss, which stakeholders find easier, but it does not remove the risk of stopping early on noise, and the prior must be justified.
- **Hierarchical (multilevel) models** borrow strength across groups, e.g. estimating conversion for thousands of small segments or stores; this is a major practical Bayesian win.
- **Uncertainty for decisions:** Bayesian posteriors feed naturally into expected-value calculations, bandits (Thompson sampling) and forecasting with uncertainty.

**Trade-offs**

- **Bayesian strengths:** direct probability statements, natural use of prior knowledge, good with small data, sequential updating.
- **Bayesian weaknesses:** priors can be contested; exact posteriors are usually intractable, so MCMC is slow and variational inference is approximate; harder to explain the machinery.
- **Frequentist strengths:** standard, fast, well-understood procedures with known error rates; regulators and journals expect them.
- **Frequentist weaknesses:** p-values and confidence intervals are routinely misinterpreted; no direct probability statements about parameters.

**What interviewers look for:** you can state the philosophical difference in one sentence, interpret a confidence interval correctly, and choose pragmatically: frequentist for standard, high-volume experiments; Bayesian for small data, hierarchical structure, sequential decisions or when stakeholders need probability statements.

### 1.27 What is the Central Limit Theorem(CLT)? Why is it important?

##### Central Limit Theorem (CLT)

- The **Central Limit Theorem** states that when we take sufficiently large random samples from a population, the **sampling distribution of the sample mean approaches a normal distribution**, regardless of the population's original distribution.
- As sample size increases, the sample mean becomes more normally distributed.
- The mean of the sampling distribution is approximately the **population mean**.
- The standard error decreases as sample size increases.

##### Why is it important?

- Allows us to use the **normal distribution** for statistical inference even when the population is not normally distributed.
- Forms the foundation for:
  - **Confidence intervals**
  - **Hypothesis testing**
  - **Estimating population parameters**
  - **A/B testing**
  - Many statistical and ML methods

##### Example

Even if individual customer purchase amounts are highly skewed, the **average purchase amount across many sufficiently large random samples** will tend to follow a normal distribution.

##### Caveats

- The CLT needs independent observations and a **finite variance**. Correlated data (several events per user, time series) need cluster-aware or time-series methods.
- "Sufficiently large" depends on skew: 30 is a myth for heavy-tailed data such as revenue, where thousands of observations may be needed and a few extreme values still dominate (see 1.47).
- It describes the sampling distribution of the **mean**, not the data: the data themselves do not become normal.

**Short:**

**CLT says that the distribution of sample means becomes approximately normal as sample size increases, making statistical inference possible for many real-world problems.**

### 1.28 What are sampling techniques?

##### Sampling Techniques

**Sampling** is the process of selecting a subset of a population to study, instead of collecting data from the entire population.

##### 1. Probability Sampling

Every member has a known chance of being selected.

- **Simple Random Sampling:** Every member has an equal chance of selection.
- **Systematic Sampling:** Select every $`k`$th member after a random starting point.
- **Stratified Sampling:** Divide the population into groups (strata) and randomly sample from each group.
- **Cluster Sampling:** Divide the population into clusters and randomly select entire clusters.
- **Multistage Sampling:** Sampling is performed in multiple stages, often combining different techniques.

##### 2. Non-Probability Sampling

Not every member has a known or equal chance of selection.

- **Convenience Sampling:** Select participants who are easily available.
- **Purposive/Judgment Sampling:** Select participants based on specific criteria.
- **Quota Sampling:** Select a predetermined number from different groups.
- **Snowball Sampling:** Existing participants recruit additional participants.

##### Short

**Probability sampling → random selection and better generalizability.**

**Non-probability sampling → selection based on convenience or judgment and may introduce sampling bias.**

### 1.29 What is the bootstrap, and how do you build bootstrap confidence intervals?

The bootstrap estimates the sampling distribution of a statistic by **resampling the observed data with replacement** many times and recomputing the statistic each time. It gives standard errors and confidence intervals for almost any statistic (median, AUC, a ratio, a model's accuracy) without a closed-form formula.

**Procedure**

1. From a sample of size $n$, draw $n$ rows with replacement.
2. Compute the statistic on the resample.
3. Repeat $B$ times (1,000 for standard errors, 5,000 to 10,000 for interval endpoints).
4. Use the spread of the $B$ values as the estimate of uncertainty.

**Types of bootstrap confidence interval**

| Method | How | Notes |
| --- | --- | --- |
| Percentile | 2.5th and 97.5th percentiles of the bootstrap statistics | Simple; can be off for skewed or biased statistics |
| Basic (reverse percentile) | Reflect the percentiles around the estimate | Corrects some bias, can give impossible values |
| Normal | Estimate plus or minus 1.96 bootstrap standard errors | Assumes a roughly normal sampling distribution |
| BCa (bias-corrected and accelerated) | Adjusts percentiles for bias and skew | Usually the most accurate; default in `scipy.stats.bootstrap` |
| Studentised (bootstrap-t) | Bootstraps a t-like statistic | Accurate but needs a standard error inside each resample |

```python
import numpy as np
from scipy.stats import bootstrap

res = bootstrap((latencies,), np.median, n_resamples=10_000, confidence_level=0.95, method="BCa")
print(res.confidence_interval)

# paired bootstrap for the AUC difference between two models on the same test set
rng = np.random.default_rng(0)
diffs = []
for _ in range(2000):
    idx = rng.integers(0, len(y), len(y))
    diffs.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
lo, hi = np.percentile(diffs, [2.5, 97.5])
```

**Where it is used in ML**

- Confidence intervals for evaluation metrics (AUC, F1, NDCG) and for differences between models, using a **paired** bootstrap on the same test rows.
- A/B test metrics that are medians, percentiles or ratios.
- Bagging and random forests train each model on a bootstrap sample (see 9.5).

**Pitfalls**

- **Resample the independent unit:** if users have many sessions, resample users, not sessions (cluster bootstrap); otherwise intervals are too narrow.
- **Time series:** ordinary bootstrap destroys autocorrelation; use block bootstrap.
- **Extremes:** the bootstrap is unreliable for the maximum, extreme quantiles and heavy-tailed data with infinite variance.
- **Small samples:** the bootstrap cannot create information the sample does not contain; with 15 points intervals are rough whatever the method.
- **Leakage in model evaluation:** when bootstrapping a training procedure, rows that appear in the training resample must not appear in its evaluation set (use the out-of-bag rows).

### 1.30 What are eigenvalues and eigenvectors?

**Eigenvalues and Eigenvectors**

- **Eigenvector:** A non-zero vector whose direction does not change when a matrix transformation is applied to it. Only its magnitude may change.
- **Eigenvalue:** The scalar that tells how much the corresponding eigenvector is stretched or compressed by the transformation.
- They are defined by: $Av = \lambda v$
  - $A$ = square matrix
  - $v$ = eigenvector
  - $\lambda$ = eigenvalue
- **Eigenvalues** are found by solving the characteristic equation: $\det(A - \lambda I) = 0$
- **Eigenvectors** are then found by solving: $(A - \lambda I)v = 0$
- **In ML**, eigenvalues and eigenvectors are important in:
  - PCA and dimensionality reduction
  - Covariance matrix analysis
  - Spectral clustering
  - Graph neural networks
  - Stability analysis
  - Optimization and numerical methods

### 1.31 What is Selection Bias?

#### Selection Bias

- **Selection bias** occurs when the data selected for a study or model is **not representative of the target population**.
- It happens when certain groups are **systematically overrepresented or underrepresented**.
- This can lead to **biased conclusions and poor generalization**.

**Example:**

If you survey customer satisfaction only among customers who voluntarily respond online, the results may not represent all customers.

**How to reduce it:**

- Use **random sampling** where possible.
- Ensure the sample represents the target population.
- Monitor for **underrepresented groups**.
- Use appropriate sampling or weighting techniques.

### 1.32 What is collinearity, and why does it matter?

Collinearity means two predictors are strongly linearly related; **multicollinearity** extends this to one predictor being close to a linear combination of several others. It does not usually hurt predictions, but it makes individual coefficients unstable and hard to interpret.

**Example:** in a salary model, age and years of experience are highly correlated. The model cannot tell whether salary rises with age or with experience, so it may give a large positive weight to one and a negative weight to the other, and the split changes from sample to sample.

**Consequences**

- Inflated standard errors and wide confidence intervals for coefficients.
- Coefficients that flip sign or change a lot when a feature or a few rows are added.
- Individually non-significant coefficients even though the features are jointly significant.
- With **perfect** collinearity (e.g. including all dummy columns plus an intercept, or a feature that is the sum of two others) the least squares solution is not unique.

**Detection:** pairwise correlation matrix, variance inflation factors (above 5 to 10 is a warning), condition number of the scaled design matrix.

**Remedies:** drop or combine redundant features, use ridge or elastic net, use PCA or PLS, or accept it if you only need predictions and the correlation is stable in production.

See 9.13 for detection and handling in regression models and 10.36 for the feature-engineering view.

### 1.33 What is a time series, and what makes time-series data different?

A time series is a sequence of observations indexed by time, usually at regular intervals (sales per day, CPU load per minute). What makes it different from ordinary tabular data is that **observations are not independent**: today's value depends on yesterday's, which changes how you model, validate and test.

**Components**

- **Trend:** long-term increase or decrease.
- **Seasonality:** fixed-period patterns (daily, weekly, yearly).
- **Cycles:** longer fluctuations without a fixed period (business cycles).
- **Noise:** the remaining irregular variation.

Additive decomposition writes $y_t = T_t + S_t + R_t$; multiplicative decomposition, $y_t = T_t \times S_t \times R_t$, suits seasonal swings that grow with the level (often handled with a log transform).

**Key concepts**

- **Autocorrelation:** correlation of the series with its own lags; ACF and PACF plots guide model choice.
- **Stationarity:** constant mean, variance and autocorrelation over time. Many classical models assume it; differencing and transforms help achieve it (see 32.25).
- **Structural breaks:** sudden changes in level or behaviour from launches, policy changes or shocks such as the pandemic (see 32.34).

**Practical consequences**

- **Validation must respect time:** train on the past and test on the future with rolling-origin backtests; random K-fold leaks the future (see 12.23).
- **Statistical tests that assume independence** (t-tests, naive confidence intervals) understate uncertainty on autocorrelated data.
- **Features:** lags, rolling statistics, calendar effects, holidays; all computed only from information available at prediction time.
- **Spurious correlation:** two trending series correlate strongly even when unrelated; difference them before correlating.

**Models:** seasonal naive and exponential smoothing baselines, ARIMA, gradient boosting with lag features, and deep or foundation models for many series. Chapter 32 (32.25 to 32.36) covers forecasting in depth.

### 1.34 What is the Fourier transform, and where is it used in data science and ML?

The Fourier transform rewrites a signal as a sum of sine and cosine waves, converting it from the **time (or space) domain** to the **frequency domain**. It shows which frequencies are present and how strong they are.

For a sampled signal $x_0 \ldots x_{N-1}$, the discrete Fourier transform is

$$
X_k = \sum_{n=0}^{N-1} x_n \thinspace e^{-2\pi i k n / N}, \qquad k = 0, \ldots, N-1
$$

The magnitude $\lvert X_k\rvert$ is the strength of frequency $k$, and the phase gives its shift. The **fast Fourier transform (FFT)** computes this in $O(N \log N)$ instead of $O(N^2)$, which is what makes it practical.

**Key properties**

- **Convolution theorem:** convolution in the time domain is multiplication in the frequency domain, so large convolutions and filters are computed quickly via the FFT.
- **Sampling (Nyquist):** you can only resolve frequencies up to half the sampling rate; higher frequencies alias into lower ones.
- **Spectral leakage:** a finite window smears frequencies; windowing functions (Hann, Hamming) reduce it.

**Uses in data science and ML**

- **Time series:** detect dominant seasonal periods (a peak at 1/7 per day reveals weekly seasonality) and build Fourier features (sine and cosine terms) for regression or forecasting models, as Prophet does for seasonality.
- **Audio and speech:** spectrograms and mel-frequency features via the short-time Fourier transform are the input to many speech models.
- **Images:** compression (JPEG uses the related discrete cosine transform), filtering, and frequency-domain augmentation.
- **Sensor and vibration data:** predictive maintenance looks for new frequency peaks in machine vibrations.
- **Deep learning:** FFT-based convolutions, Fourier neural operators for PDEs, and the sinusoidal positional encodings in Transformers use the same idea.

```python
import numpy as np
spectrum = np.abs(np.fft.rfft(y - y.mean()))
freqs = np.fft.rfftfreq(len(y), d=1.0)            # d = sampling interval (e.g. 1 day)
dominant_period = 1 / freqs[np.argmax(spectrum[1:]) + 1]
```

### 1.35 How can you check whether a data set is normally distributed, and when does it matter?

Use visual checks first and formal tests second, and remember that what usually matters is not the raw data but the **residuals** or the **sampling distribution** of the statistic you are testing.

**Visual checks**

- **Histogram or density plot:** roughly symmetric, single-peaked, bell shape.
- **Q-Q plot:** sample quantiles against normal quantiles; points on a straight line indicate normality. Curvature shows skew; S-shapes show heavy or light tails. This is the most informative single check.
- **Skewness and excess kurtosis:** both near 0 for a normal distribution.

**Formal tests**

| Test | Notes |
| --- | --- |
| Shapiro-Wilk | Most powerful general test for small to medium samples |
| Anderson-Darling | Gives more weight to the tails |
| D'Agostino-Pearson | Combines skewness and kurtosis |
| Kolmogorov-Smirnov | Weak for normality; requires known parameters (use Lilliefors if estimated) |

```python
from scipy import stats
import statsmodels.api as sm
stat, p = stats.shapiro(residuals)                 # small p suggests non-normality
sm.qqplot(residuals, line="s")
```

**The large-sample trap:** with thousands of rows every test rejects normality because of tiny, harmless deviations; with 20 rows they rarely reject even clear non-normality. Use tests as a supplement to plots, not a gate.

**When normality matters**

- Linear regression inference: the **residuals** should be roughly normal for small-sample confidence intervals and p-values; the predictors and target do not need to be normal.
- t-tests with small samples. With large samples the central limit theorem makes the sample mean approximately normal anyway, unless the data are heavy-tailed (see 1.27).
- Methods that assume Gaussian data explicitly: Gaussian Naive Bayes, LDA, z-score anomaly thresholds, Gaussian process noise.

**When it does not matter:** tree ensembles and most ML models make no normality assumption.

**If data are not normal:** log or Box-Cox transforms for right skew (see 10.15), non-parametric tests (Mann-Whitney, Wilcoxon), bootstrap confidence intervals (see 1.29), or a model with a suitable distribution (Poisson, gamma).

### 1.36 You can roll two dice for \$4 and win \$50 if the sum is 7. Would you play, and what is the probability of making money if you play six times?

**Yes: the game has positive expected value, and you make money in six plays about two-thirds of the time.**

**Single roll**

- 36 equally likely outcomes; a sum of 7 occurs in 6 of them, so $P(\text{win}) = 1/6$.
- You pay the \$4 fee on every roll and receive \$50 on a win, so the net outcome of one roll is +\$46 with probability 1/6 and -\$4 with probability 5/6.
- Expected value per roll: $50/6 - 4 \approx 4.33$ dollars, so the game favours the player by about \$4.33 per play.

**Six plays**

- Total cost is \$24. Let $W$ be the number of wins, $W \sim \text{Binomial}(6, 1/6)$.
- Net result is $50W - 24$, which is positive whenever $W \ge 1$.

$$
P(W \ge 1) = 1 - \left(\frac{5}{6}\right)^6 \approx 1 - 0.335 = 0.665
$$

So there is about a 66.5 percent chance of finishing ahead, and the expected profit over six plays is $6 \times 4.33 \approx 26$ dollars.

**Variance matters too:** about one time in three you lose all \$24. A positive expected value is a good bet for someone who can play many times or absorb the loss; with a small bankroll, the risk of ruin matters. This is the same reasoning used for any business decision with uncertain payoffs: compute the expected value, then look at the spread of outcomes.

**What interviewers look for:** setting up the sample space correctly, using the complement for "at least one", stating the expected value, and noticing the interpretation question (is the \$4 fee deducted from the \$50 prize or not).

### 1.37 Give an example where the median is a better measure than the mean

The **median is better when the distribution is skewed or has outliers**, because the mean is pulled toward extreme values while the median depends only on the middle observation.

**Classic example — income:** salaries in a team of ten are 40k–60k, plus a CEO at 5M. The mean is ~550k, which describes nobody; the median (~50k) represents a "typical" employee. That is why governments report **median household income** and **median house prices**.

**Other examples**
- **Latency / response times:** a few slow requests inflate the mean; teams report p50 (the median) alongside p95/p99.
- **Time-on-site, order values, insurance claims, hospital stays** — all long-tailed.
- **Imputing missing values** in a skewed feature: median imputation is more robust than mean imputation.
- **Data with recording errors** (e.g., an age of 999).

**When the mean is still preferred:** roughly symmetric data without outliers; when you need totals ($\text{total revenue} = \text{mean} \times \text{count}$); or when extremes genuinely matter (expected cost in insurance).

**Practice:** look at the histogram or box plot, report both mean and median when they differ, and consider a log transform for heavily skewed features.

### 1.38 What’s the difference between probability and likelihood?

They use the same function $p(x \mid \theta)$, read in two different directions.

- **Probability:** fix the parameters $\theta$ and ask how likely different *data* outcomes are. "Given a fair coin ($p = 0.5$), what is the chance of 7 heads in 10 flips?" Probabilities over outcomes sum or integrate to 1.
- **Likelihood:** fix the observed *data* and treat it as a function of the parameters: $L(\theta \mid x) = p(x \mid \theta)$. "Given I saw 7 heads in 10 flips, how plausible is $p = 0.5$ vs $p = 0.7$?" Likelihood is **not** a probability distribution over $\theta$ and need not sum to 1.

**In ML:**
- **Maximum Likelihood Estimation:** $\hat\theta = \arg\max_\theta \prod_i p(x_i \mid \theta)$, in practice by maximizing the **log-likelihood** (sums are numerically stable). Minimizing cross-entropy or MSE equals MLE under Bernoulli or Gaussian noise assumptions.
- For a probability over parameters, use Bayes: posterior $\propto$ likelihood $\times$ prior (MAP / Bayesian inference).

**Example:** 7 heads in 10 flips gives $L(0.7) = \binom{10}{7}0.7^7 0.3^3 \approx 0.267$ and $L(0.5) \approx 0.117$, so $p = 0.7$ is more likely given the data. The MLE is $\hat p = 0.7$.

### 1.39 How will you find the correlation between a categorical variable and a continuous variable?

It depends on whether the categorical variable is binary, nominal or ordinal:

- **Binary categorical (2 levels):** use the **point-biserial correlation**, which is Pearson correlation with the category coded 0/1. Ranges from -1 to 1.
- **Nominal with k levels:** use the **correlation ratio $\eta$ (eta)**, derived from ANOVA: the share of variance in the continuous variable explained by group membership.

  $\eta^2 = \frac{SS_{\text{between}}}{SS_{\text{total}}}$, ranging 0–1. Test significance with a one-way **ANOVA F-test** (or **Kruskal-Wallis** if the data is non-normal).
- **Ordinal categorical:** use **Spearman's rank correlation** or **Kendall's tau**, which respect order without assuming equal spacing.
- **Model-based alternatives:** mutual information (captures nonlinear dependence), or the AUC of predicting the binary category from the continuous variable.

```python
import pandas as pd
def correlation_ratio(cat, num):
    df = pd.DataFrame({"c": cat, "y": num})
    grand = df.y.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for _, g in df.groupby("c").y)
    ss_total = ((df.y - grand) ** 2).sum()
    return (ss_between / ss_total) ** 0.5
```

**Interview caveats:** don't just label-encode a nominal variable and compute Pearson, since the result depends on the arbitrary codes. Association isn't causation, and with large samples tiny effects become statistically significant, so report the effect size ($\eta$), not just the p-value.

### 1.40 Describe the differences between and use cases for box plots and histograms

Both show the distribution of a numeric variable, at different levels of detail.

**Histogram**

- Bins the values and shows the count (or density) in each bin.
- Reveals the **shape**: skewness, multiple modes (bimodality), gaps, heavy tails.
- Sensitive to bin width choice; awkward for comparing many groups.
- **Use when:** exploring one variable in depth, checking normality before modeling, spotting bimodal populations (e.g. two customer types), choosing transformations (log for right skew).

**Box plot**

- Five-number summary: median, Q1, Q3 (the box = IQR), whiskers (typically to $1.5 \times \text{IQR}$) and individual **outliers** beyond them.
- Compact and robust; makes **comparing many groups side by side** easy.
- Hides shape: a bimodal and a unimodal distribution can produce identical boxes.
- **Use when:** comparing a metric across categories (latency per region, salary per department), quickly flagging outliers, dashboards with limited space.

**Practical tip:** violin plots or box plots overlaid with strip/jitter points combine both views. In EDA I'd use histograms per feature to understand shape and box plots of the feature by target class to see which features separate classes.

### 1.41 What is KL divergence, and how would you define its use case in ML?

**KL divergence** measures how much one probability distribution $P$ differs from a reference distribution $Q$:

$$
D_{\text{KL}}(P \parallel Q) = \sum_x P(x) \log \frac{P(x)}{Q(x)}
$$

Interpretation: the expected extra bits (nats) needed to encode samples from $P$ using a code optimized for $Q$.

**Properties:** always $\ge 0$, zero only if $P = Q$; **not symmetric** ($`D_{\text{KL}}(P \parallel Q) \neq D_{\text{KL}}(Q \parallel P)`$), so it's not a true distance; infinite if $Q(x) = 0$ where $P(x) \gt 0$. Forward KL is "mean-seeking" (covers all modes); reverse KL is "mode-seeking".

**Use cases in ML:**

- **Cross-entropy loss:** $H(P, Q) = H(P) + D_{\text{KL}}(P \parallel Q)$, so minimizing cross-entropy against fixed labels minimizes KL.
- **VAEs:** the KL term pushes the encoder's latent distribution toward the prior $\mathcal{N}(0, I)$.
- **Knowledge distillation:** KL between teacher and student softened output distributions.
- **RLHF / PPO / DPO:** a KL penalty keeps the fine-tuned LLM close to the reference model, preventing reward hacking and drift.
- **Variational inference:** minimize $D_{\text{KL}}(q \parallel p)$ to approximate posteriors.
- **Drift monitoring:** compare feature or prediction distributions between training and production (often with the symmetric, bounded Jensen-Shannon divergence or PSI instead).
- **t-SNE:** minimizes KL between high- and low-dimensional neighbour distributions.

```python
import numpy as np
def kl(p, q, eps=1e-12):
    p, q = np.asarray(p) + eps, np.asarray(q) + eps
    return float(np.sum(p * np.log(p / q)))
```

### 1.42 Which metrics can be used to measure correlation of categorical data?

**Categorical vs. categorical (nominal):**

- **Chi-square test of independence:** tests whether an association exists (gives a p-value, not strength).
- **Cramér's V:** effect size from chi-square, range 0–1, works for any table size (use the bias-corrected version for small samples):

$$
V = \sqrt{\frac{\chi^2/n}{\min(r-1, c-1)}}
$$

- **Phi coefficient ($\phi$):** for 2×2 tables; equals Pearson on two binary variables.
- **Contingency coefficient** and **Tschuprow's T:** older alternatives to Cramér's V.
- **Theil's U (uncertainty coefficient):** asymmetric, based on entropy: how much knowing X reduces uncertainty about Y. Useful because association can be directional.
- **Mutual information:** general, captures any dependence; normalized MI for comparability.
- **Fisher's exact test:** instead of chi-square when expected cell counts are small (< 5).

**Ordinal vs. ordinal:** Spearman's rho, Kendall's tau-b, Goodman-Kruskal gamma.

**Categorical vs. continuous:** point-biserial (binary), correlation ratio $\eta$ / ANOVA.

```python
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency
def cramers_v(x, y):
    t = pd.crosstab(x, y)
    chi2 = chi2_contingency(t)[0]
    n = t.values.sum()
    return np.sqrt(chi2 / n / (min(t.shape) - 1))
```

**Caveat:** with large samples chi-square is almost always significant, so report an effect size like Cramér's V. Label-encoding nominal categories and computing Pearson is meaningless.

### 1.43 Where do linear algebra, probability and statistics actually show up in day-to-day LLM and computer vision engineering work?

They show up constantly, mostly as practical judgement rather than derivations: reasoning about vectors and matrices when working with embeddings and model internals, and about uncertainty and variance when evaluating and shipping changes.

**Linear algebra**

- **Embeddings and retrieval:** text and images become vectors; similarity is a dot product or cosine; normalising vectors makes the two equivalent. Approximate nearest neighbour indexes (HNSW, IVF) and quantisation are geometry problems.
- **Attention:** $\mathrm{softmax}(QK^\top / \sqrt{d})V$ is matrix multiplication; the $\sqrt{d}$ scaling keeps dot products from growing with dimension.
- **Low-rank structure:** LoRA fine-tuning adds a low-rank update $BA$ to a weight matrix; SVD-based compression and PCA for inspecting embedding spaces rely on the same idea (see 1.44).
- **Shapes and memory:** estimating parameter counts, activation memory and FLOPs from matrix dimensions to plan GPU budgets.
- **Computer vision:** convolutions, camera projections and homographies, and image transforms are all linear maps.

**Probability**

- **Generation:** the model outputs a categorical distribution over tokens; temperature, top-k and top-p reshape it. Log-probabilities support confidence estimates and perplexity.
- **Calibration:** whether a classifier's 0.9 score is right 90 percent of the time decides whether you can threshold it.
- **Loss functions:** cross-entropy is a negative log-likelihood; KL divergence appears in distillation and RLHF (see 1.41).

**Statistics**

- **Evaluation with uncertainty:** an eval set of 200 questions gives an accuracy confidence interval of roughly plus or minus 7 points, so a 2-point gain between prompts is noise. Use bootstrap intervals and paired comparisons (see 1.29 and 1.20).
- **A/B tests** of a RAG pipeline or prompt change: power, sample size and multiple metrics (see 1.45 and 1.46).
- **LLM-as-judge agreement** with humans: correlation, Cohen's kappa and position-bias checks.
- **Monitoring:** detecting drift in input or embedding distributions with statistical distances.

**Calculus and optimisation:** backpropagation and learning-rate behaviour during fine-tuning, diagnosing divergence and loss spikes (see Chapter 11).

**What interviewers look for:** concrete examples from your own work, especially catching a false improvement by quantifying evaluation noise.

### 1.44 What is Singular Value Decomposition (SVD)?

> **See also:** [Question 17.72 — What is SVD (singular value decomposition)?](17-large-language-model-foundations.md#1772-what-is-svd-singular-value-decomposition), which covers the same question from another angle.

**Singular Value Decomposition (SVD)** is a matrix factorization technique that decomposes a matrix into three matrices:

$$
A = U\Sigma V^T
$$

Where:

- **$A$** = original matrix
- **$U$** = left singular vectors
- **$\Sigma$** = diagonal matrix containing **singular values**
- **$V^T$** = transpose of the right singular vectors

##### Why SVD is useful in AI/ML

1. **Dimensionality Reduction**
   - Keeps the largest singular values and corresponding vectors.
   - Reduces high-dimensional data while preserving important information.
   - Used in PCA and latent semantic analysis.
2. **Data Compression**
   - Approximates a large matrix using only its top $k$ singular values: $A \approx U_k \Sigma_k V_k^T$
3. **Recommendation Systems**
   - Factorizes user-item matrices to discover latent user preferences and item characteristics.
4. **NLP**
   - Used in **Latent Semantic Analysis (LSA)** to identify latent relationships between words and documents.
5. **Computer Vision**
   - Can compress images and extract important visual features.
6. **ML Model Compression**
   - Large weight matrices can be approximated with lower-rank matrices, reducing parameters and computation.

##### Simple intuition

Think of SVD as finding the **most important directions/features in a matrix**.

The singular values tell you how important each direction is. Large singular values represent more significant information, while very small ones can often be discarded.

Let's do a **complete SVD calculation** from start to finish using:

$$
A= \begin{bmatrix} 3&2\cr 1&4 \end{bmatrix}
$$

We want: $\boxed{A=U\Sigma V^T}$

##### 1. Calculate $A^T$

$$
A^T= \begin{bmatrix} 3&1\cr 2&4 \end{bmatrix}
$$

##### 2. Calculate $AA^T$

$$
AA^T= \begin{bmatrix} 3&2\cr 1&4 \end{bmatrix} \begin{bmatrix} 3&1\cr 2&4 \end{bmatrix} = \begin{bmatrix} 13&11\cr 11&17 \end{bmatrix}
$$

Find its eigenvalues:

$$
\det \begin{bmatrix} 13-\lambda&11\cr 11&17-\lambda \end{bmatrix}=0
$$

$$
(13-\lambda)(17-\lambda)-121=0
$$

$$
\lambda^2-30\lambda+100=0
$$

Therefore:

$$
\lambda_1=15+5\sqrt5\approx26.180
$$

$$
\lambda_2=15-5\sqrt5\approx3.820
$$

---

##### 3. Calculate singular values

Singular values are: $\sigma_i=\sqrt{\lambda_i}$

Therefore:

$$
\sigma_1=\sqrt{26.180}\approx5.117
$$

$$
\sigma_2=\sqrt{3.820}\approx1.955
$$

So:

$$
\boxed{ \Sigma= \begin{bmatrix} 5.117&0\cr 0&1.955 \end{bmatrix}}
$$

---

##### 4. Find $U$

The columns of $U$ are the **normalized eigenvectors of $AA^T$**.

For $\lambda_1$:

$$
\begin{bmatrix} 13-26.180&11\cr 11&17-26.180 \end{bmatrix} \begin{bmatrix} x\cr y \end{bmatrix}=0
$$

This gives approximately: $y=1.198x$

After normalization:

$$
u_1= \begin{bmatrix} 0.641\cr 0.768 \end{bmatrix}
$$

For $\lambda_2$:

$$
u_2= \begin{bmatrix} 0.768\cr -0.641 \end{bmatrix}
$$

Therefore:

$$
\boxed{ U= \begin{bmatrix} 0.641&0.768\cr 0.768&-0.641 \end{bmatrix}}
$$

---

##### 5. Find $V$

Now calculate:

$$
A^TA= \begin{bmatrix} 3&1\cr 2&4 \end{bmatrix} \begin{bmatrix} 3&2\cr 1&4 \end{bmatrix} = \begin{bmatrix} 10&10\cr 10&20 \end{bmatrix}
$$

The eigenvalues are the same: $26.180,\quad3.820$

For $\lambda_1=26.180$:

$$
(10-26.180)x+10y=0
$$

$$
y=1.618x
$$

After normalization:

$$
v_1= \begin{bmatrix} 0.526\cr 0.851 \end{bmatrix}
$$

For $\lambda_2=3.820$:

$$
v_2= \begin{bmatrix} 0.851\cr -0.526 \end{bmatrix}
$$

Thus:

$$
\boxed{ V= \begin{bmatrix} 0.526&0.851\cr 0.851&-0.526 \end{bmatrix}}
$$

Therefore:

$$
\boxed{ V^T= \begin{bmatrix} 0.526&0.851\cr 0.851&-0.526 \end{bmatrix}}
$$

---

#### 6. Final SVD

Putting everything together: $\boxed{ A=U\Sigma V^T }$

$$
\boxed{ \begin{bmatrix} 3&2\cr 1&4 \end{bmatrix} \approx \begin{bmatrix} 0.641&0.768\cr 0.768&-0.641 \end{bmatrix} \begin{bmatrix} 5.117&0\cr 0&1.955 \end{bmatrix} \begin{bmatrix} 0.526&0.851\cr 0.851&-0.526 \end{bmatrix} }
$$

If you multiply these three matrices, you recover approximately:

$$
\begin{bmatrix} 3&2\cr 1&4 \end{bmatrix}
$$

##### The whole process to memorize

$$
\boxed{A\rightarrow AA^T\rightarrow \text{eigenvectors}\rightarrow U}
$$

$$
\boxed{A\rightarrow A^TA\rightarrow \text{eigenvectors}\rightarrow V}
$$

$$
\boxed{\text{eigenvalues}\rightarrow\sqrt{\text{eigenvalues}}\rightarrow\Sigma}
$$

So the key relationship is: $\boxed{A=U\Sigma V^T}$

**AI connection:** Once you have $U, \Sigma, V^T$, you can keep only the largest $k$ singular values to create a low-rank approximation: $A\approx U_k\Sigma_kV_k^T$

This is the core idea behind **SVD-based dimensionality reduction, compression, LSA, recommendation systems, and low-rank neural-network compression**.

### 1.45 What is statistical power, and how do you calculate the sample size for an experiment?

**Power** is the probability that a test detects an effect of a given size when that effect really exists, $1 - \beta$. A sample size calculation chooses $n$ so that the smallest effect worth acting on, the **minimum detectable effect (MDE)**, would be detected with the desired power (usually 80 percent) at the chosen significance level (usually 5 percent).

**The four linked quantities:** significance level $\alpha$, power $1 - \beta$, effect size $\delta$, and noise $\sigma$. Fix any three and the fourth follows; together they set $n$.

**Formula for comparing two means** (per group, two-sided test):

$$
n = \frac{2\left(z_{1-\alpha/2} + z_{1-\beta}\right)^2 \sigma^2}{\delta^2}
$$

With $\alpha = 0.05$ and 80 percent power, $(1.96 + 0.84)^2 \approx 7.84$, giving the handy rule $n \approx 16\sigma^2/\delta^2$ per group. For a conversion rate, $\sigma^2 = p(1 - p)$.

**Worked example:** baseline conversion 5 percent, and you want to detect a 5 percent relative lift (5.00 to 5.25 percent, so $\delta = 0.0025$). Then $\sigma^2 = 0.0475$ and $n \approx 16 \times 0.0475 / 0.0025^2$, about 121,600 users per group. Halving the MDE quadruples the sample size, which is why small lifts on low base rates need very large experiments.

```python
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

es = proportion_effectsize(0.0525, 0.05)          # Cohen's h
n = NormalIndPower().solve_power(effect_size=es, alpha=0.05, power=0.8, ratio=1.0)
print(round(n))                                    # about 122,000 per group
```

**How to get more power without more users**

- **Variance reduction:** CUPED uses a pre-experiment covariate (last month's spend) to reduce variance by a factor of $1 - \rho^2$, where $\rho$ is its correlation with the metric; stratification and regression adjustment do similar things.
- **More sensitive metrics:** a proxy closer to the change (clicks on the new widget) moves more than revenue.
- **Cap or transform heavy-tailed metrics** (see 1.47).
- **Run longer**, or use a unit with less noise.
- **One-sided tests** only when you genuinely would not act on a negative result.

**Pitfalls**

- **Underpowered tests** mostly return "not significant", and the significant results they do find overestimate the true effect (the winner's curse or Type M error).
- **Post-hoc power** computed from the observed effect adds nothing beyond the p-value; plan power before the test.
- **Wrong unit of analysis:** if you randomise users but analyse page views, the variance is underestimated and the planned sample size is wrong (see 1.49).
- **Peeking** at results and stopping early changes the error rates; use a fixed horizon or a sequential design.
- **Choose the MDE from the business case** (the smallest lift that pays for the change), not from what makes the sample size convenient.

**What interviewers look for:** the four quantities and their trade-off, a quick estimate with $16\sigma^2/\delta^2$, and practical levers such as CUPED when traffic is limited.

### 1.46 What is the multiple testing problem, and how do you control the false discovery rate?

If you run many hypothesis tests at $\alpha = 0.05$, some will be significant by chance even when nothing is going on. With $m$ independent true-null tests, the chance of at least one false positive is $1 - 0.95^m$: about 40 percent for 10 tests and 64 percent for 20. Correction methods control either the probability of any false positive or the expected share of false positives among discoveries.

**Where it happens in practice**

- An A/B test with 20 metrics, or the same test sliced by 15 segments ("it worked for Android users in Germany").
- Feature screening across thousands of candidate features, genomics, or monitoring many dashboards for anomalies.
- Repeatedly checking an experiment and stopping when $p$ dips below 0.05 (peeking), which is multiple testing over time.
- Trying many model variants and reporting the best on the same test set.

**Two error rates**

| Error rate | Definition | Methods | Use when |
| --- | --- | --- | --- |
| Family-wise error rate (FWER) | Probability of at least one false positive | Bonferroni, Holm | Few tests, any false claim is costly (primary metrics, regulatory decisions) |
| False discovery rate (FDR) | Expected proportion of false positives among the rejected hypotheses | Benjamini-Hochberg, Benjamini-Yekutieli | Many tests, exploratory screening where some false leads are acceptable |

**Methods**

- **Bonferroni:** test each at $\alpha/m$. Simple and valid under any dependence, but very conservative.
- **Holm (step-down):** sort p-values ascending; compare the $k$-th smallest with $\alpha/(m - k + 1)$ and stop at the first failure. Same guarantee as Bonferroni, uniformly more powerful.
- **Benjamini-Hochberg:** sort p-values $p_{(1)} \le \ldots \le p_{(m)}$, find the largest $k$ with $p_{(k)} \le (k/m)\thinspace q$ and reject hypotheses 1 to $k$. Controls FDR at level $q$ under independence or positive dependence; Benjamini-Yekutieli handles arbitrary dependence at a cost in power.

```python
from statsmodels.stats.multitest import multipletests
reject, p_adj, _, _ = multipletests(p_values, alpha=0.05, method="fdr_bh")   # or "holm", "bonferroni"
```

**Practical approach for experiments**

1. Pre-register **one primary metric** (or a small set) and its analysis; secondary and guardrail metrics are reported but interpreted more cautiously.
2. Treat segment analyses as hypothesis-generating; confirm surprising segment effects in a follow-up test.
3. For peeking, use sequential methods designed for it (group sequential designs with alpha spending, or always-valid p-values) rather than repeated fixed-horizon tests.
4. Keep a final untouched test set for model selection, or account for the number of variants tried.

**Pitfalls:** corrections reduce power, so required sample sizes grow; correcting for metrics you would never act on wastes power; and no correction fixes undisclosed analyses (the "garden of forking paths"). Transparency about how many things were tried matters as much as the method.

### 1.47 What are heavy-tailed distributions, and why can the mean mislead?

A distribution is heavy-tailed when extreme values are far more likely than under a normal distribution, so a few observations can dominate totals and averages. Revenue per customer, insurance claims, file sizes, request latency, city sizes and item popularity are typical. For such data the sample mean is unstable, slow to converge and often unrepresentative.

**Examples and degrees of heaviness**

- **Log-normal:** all moments finite, but strongly skewed; the mean sits well above the median.
- **Power law (Pareto):** $P(X \gt x) \propto x^{-\alpha}$. If $\alpha \le 2$ the variance is infinite; if $\alpha \le 1$ even the mean is infinite. Word frequencies (Zipf), wealth and network degrees look like this.
- **Student's t** with few degrees of freedom, **Cauchy** (no mean at all).

**Why the mean misleads**

- **Dominated by a few points:** if 1 percent of customers produce 50 percent of revenue, average revenue per user mainly measures whether a few "whales" landed in your sample.
- **Slow convergence:** the central limit theorem still applies when the variance is finite, but may need enormous samples before the mean looks normal; with infinite variance it does not apply in its usual form, and the sample mean keeps jumping as new extremes arrive.
- **High variance in experiments:** one big spender in the treatment group can create a "significant" revenue lift or hide a real one.
- **The mean describes no one:** "average session length is 40 minutes" when the median is 4.

**What to use instead or as well**

| Need | Tool |
| --- | --- |
| Typical value | Median, other quantiles (p90, p99 for latency) |
| Robust average | Trimmed or winsorised mean, Hodges-Lehmann estimator |
| Modelling | Log transform; Tweedie, gamma or log-normal models; quantile regression |
| Concentration | Share of total from the top 1 or 10 percent, Lorenz curve, Gini coefficient |
| Tail risk | Extreme value theory, tail index estimates (Hill estimator), expected shortfall |
| Experiments | Cap (winsorise) at a pre-agreed percentile, CUPED, bootstrap intervals, or test on a transformed metric |

**Business reality:** totals still matter (total revenue is mean times count), so you cannot ignore the mean, but you should report it with its uncertainty and alongside the median and concentration. When you cap a metric in an A/B test you change the question from "effect on revenue" to "effect on revenue excluding the extreme tail"; say so explicitly.

**Diagnose:** plot on log-log axes (a straight tail suggests a power law), compare mean and median, check how much the mean moves when you remove the top 0.1 percent, and look at the maximum relative to the sum.

**What interviewers look for:** recognising heavy tails in common business metrics, explaining why the average is unstable, and choosing robust summaries and experiment designs. See 1.37 for the median versus mean basics.

### 1.48 What are the most common statistical mistakes in business analysis, and how do you avoid them?

Most wrong conclusions in analytics come from a small set of recurring mistakes: comparing the wrong groups, ignoring randomness, misreading aggregates and confusing correlation with cause. A senior analyst is expected to spot them in other people's work as well as their own.

| Mistake | What happens | Example | Guard |
| --- | --- | --- | --- |
| Simpson's paradox | A trend in every subgroup reverses when groups are combined | Overall conversion falls while it rises in every channel, because the mix shifted to a low-converting channel | Break results down by key segments and mix (see 32.2) |
| Selection bias | The analysed group differs systematically from the population | Users who opted into a new feature are already more engaged | Randomise, or compare like with like |
| Survivorship bias | Only the "survivors" are analysed | Studying current customers to learn why customers stay | Include churned and failed cases |
| Regression to the mean | Extreme values move towards average on their own | Stores with the worst month "improve" after a coaching programme | Use a control group |
| Before-and-after comparisons | Seasonality, trends or other launches explain the change | Sales up after a redesign launched in December | Experiments, or difference-in-differences (see 32.6) |
| Base-rate neglect | Ignoring how rare the event is | A 95 percent accurate fraud model where most alerts are false | Compute precision at the real base rate (see 1.24) |
| Multiple comparisons | Slicing until something is significant | "Worked for iOS users aged 25 to 34 in Spain" | Pre-register, correct, replicate (see 1.46) |
| Peeking | Stopping a test the moment it looks significant | False positive rate several times the nominal 5 percent | Fixed horizon or sequential design |
| Wrong unit of analysis | Analysing page views when users were randomised | Confidence intervals far too narrow | Analyse at the randomisation unit, delta method (see 1.49) |
| Averaging averages | Unweighted mean of ratios | Mean of per-store conversion rates treats a 10-visit store like a 10,000-visit store | Ratio of totals, or weight properly |
| Relative versus absolute | "Risk doubled" from 0.01 to 0.02 percent | Overreaction to a tiny absolute change | Report both |
| Ignoring uncertainty | Point estimates without intervals | Ranking regions by a noisy metric each month | Confidence intervals, shrinkage for small groups |
| Small denominators | Extreme rates from tiny samples | The "best" store has 3 sales from 3 visits | Minimum sample thresholds, Bayesian shrinkage |
| Correlation as causation | Acting on an association | "Users who use feature X retain better, so push X" | Experiments or causal methods (see 1.16 and Chapter 32) |
| Novelty and primacy effects | Short-term reaction differs from long-term | A new UI gets a spike of curious clicks | Run longer, look at effect over time |
| Sample ratio mismatch | Groups have different sizes than designed | 50/50 split shows 52/48 because of a logging bug | Check SRM with a chi-square test before reading results |
| Goodhart's law | The metric becomes the target and stops measuring the goal | Optimising clicks increases clickbait | Guardrail metrics, long-term outcomes |

**A useful habit (Twyman's law):** any figure that looks surprisingly interesting is probably wrong. Check data quality, joins, filters, time windows and definitions before celebrating.

**Checklist before presenting a result**

1. What is the comparison, and are the groups comparable?
2. How big is the effect, with what uncertainty, at what unit of analysis?
3. How many things were tried before this one?
4. Does it hold across segments and time periods, and could mix shifts explain it?
5. Is there a plausible mechanism, and what would falsify it?

**What interviewers look for:** concrete examples from your own experience, especially a time you caught a wrong conclusion before it drove a decision, and a habit of quantifying uncertainty.

### 1.49 How do you calculate confidence intervals for ratio metrics and clustered data, and what is the delta method?

Many business metrics are **ratios of two random quantities** measured on a different unit from the one that was randomised: click-through rate (clicks per page view), revenue per session, average order value. If users are randomised but you treat every page view as independent, the standard error is too small, sometimes by a factor of two or more, and you get false positives. The fix is to compute variance at the randomisation unit, with the **delta method**, a cluster-robust estimator or a cluster bootstrap.

**Why naive formulas fail**

- Page views from the same user are correlated (heavy users click more), so they are not independent Bernoulli trials.
- The denominator (page views) is itself random and differs between groups.
- The effective sample size is closer to the number of users than the number of events.

**The delta method:** for per-user totals $Y_i$ (clicks) and $X_i$ (views) over $n$ users, the metric is $R = \bar Y / \bar X$. A first-order Taylor expansion gives

$$
\mathrm{Var}(R) \approx \frac{1}{\mu_X^2}\left[\mathrm{Var}(\bar Y) - 2\frac{\mu_Y}{\mu_X}\mathrm{Cov}(\bar Y, \bar X) + \frac{\mu_Y^2}{\mu_X^2}\mathrm{Var}(\bar X)\right]
$$

where $\mathrm{Var}(\bar Y) = s_Y^2/n$ and so on, all computed from **per-user** values. A confidence interval is then $R \pm 1.96\sqrt{\mathrm{Var}(R)}$, and the difference between two independent groups has variance equal to the sum of their variances.

```python
import numpy as np

def ratio_var(y, x):
    """Delta-method variance of sum(y)/sum(x) with per-user arrays y and x."""
    n = len(y)
    mx, my = x.mean(), y.mean()
    vy, vx = y.var(ddof=1) / n, x.var(ddof=1) / n
    cov = np.cov(y, x, ddof=1)[0, 1] / n
    return (vy - 2 * (my / mx) * cov + (my / mx) ** 2 * vx) / mx ** 2

r_t, r_c = y_t.sum() / x_t.sum(), y_c.sum() / x_c.sum()
se = np.sqrt(ratio_var(y_t, x_t) + ratio_var(y_c, x_c))
ci = (r_t - r_c - 1.96 * se, r_t - r_c + 1.96 * se)
```

**Alternatives**

- **Cluster bootstrap:** resample users (with all their events), recompute the ratio; simple and flexible for medians and percentiles too (see 1.29).
- **Regression with cluster-robust standard errors:** regress the event-level outcome on the treatment indicator with errors clustered by user; this also allows covariate adjustment.
- **Change the metric to the randomisation unit:** e.g. average clicks per user, which is a simple mean with a standard t-test, if it answers the business question.

**Other clustered situations:** students within schools, patients within hospitals, stores within regions, and switchback or geo experiments where whole cities are randomised. The rule is the same: the effective sample size is driven by the number of independent clusters, not the number of rows, and with few clusters (under about 30 to 50) even cluster-robust methods need small-sample corrections.

**Pitfalls**

- The delta method is a large-sample approximation; with very few users or a denominator near zero, use the bootstrap.
- Mean of per-user ratios and ratio of totals are different metrics with different answers; choose deliberately and keep the definition fixed.
- Heavy-tailed numerators (revenue) make any variance estimate noisy (see 1.47).

**What interviewers look for:** recognising the mismatch between analysis unit and randomisation unit, knowing the delta method exists and roughly what it does, and checking this before trusting an experiment's p-value.

### 1.50 What is a t-test, and when do you use the one-sample, two-sample (Student's vs Welch's) and paired versions?

**A t-test checks whether a mean, or a difference between means, is far enough from a hypothesised value given the noise in the data.** It uses the t-distribution rather than the normal because the standard deviation is estimated from the sample, which adds uncertainty that matters most for small samples.

**The general form:** every t-statistic is (estimate minus hypothesised value) divided by its standard error (see 1.57):

$$
t = \frac{\bar{x} - \mu_0}{s / \sqrt{n}}
$$

The p-value comes from a t-distribution with the appropriate degrees of freedom (see 1.18). As $n$ grows the t-distribution approaches the normal, so for large samples a t-test and a z-test give almost the same answer (see 1.23).

**The three versions**

- **One-sample:** compare one mean with a fixed value. Example: is the average response time different from the 200 ms target? Degrees of freedom $n - 1$.
- **Two-sample (independent):** compare the means of two separate groups, such as control and treatment in an A/B test.
  - **Student's t-test** pools the variances and assumes both groups have the same variance.
  - **Welch's t-test** estimates each variance separately and adjusts the degrees of freedom. It loses almost nothing when variances are equal and stays correct when they are not, so it is the sensible default.
- **Paired:** the same units are measured twice (before and after, or model A and model B on the same folds). Take the differences $d_i$ and run a one-sample test on them. Pairing removes the variation between units, so it is usually far more powerful than treating the samples as independent (see 1.20).

**Assumptions:** independent observations; means that are roughly normal, which the CLT gives you for moderate samples unless the data is heavily skewed (see 1.27, 1.47); for Student's version, equal variances. Independence is the one that matters most: clustered data (several sessions per user) understates the standard error (see 1.49).

**When not to use it:** small, clearly non-normal samples (use Mann-Whitney U or Wilcoxon signed-rank, or a bootstrap, see 1.29); three or more groups (use ANOVA, see 1.51); proportions with large samples (a two-proportion z-test is standard, though a t-test gives nearly the same result).

```python
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
a = rng.normal(10.0, 2.0, 200)
b = rng.normal(10.5, 3.0, 180)

print(stats.ttest_1samp(a, popmean=10))          # one-sample
print(stats.ttest_ind(a, b, equal_var=False))    # Welch's two-sample
before, after = a[:50], a[:50] + rng.normal(0.3, 0.5, 50)
print(stats.ttest_rel(before, after))            # paired
```

**Report more than the p-value:** give the estimated difference and its confidence interval (see 1.22), plus an effect size such as Cohen's $d$.

**What interviewers look for:** the statistic as signal over standard error, defaulting to Welch's test, recognising paired designs, and knowing that independence violations matter more than non-normality.

### 1.51 What is ANOVA, how does the F-test work, and what do you do after a significant result?

**Analysis of variance (ANOVA) tests whether three or more group means are all equal, by comparing how much the group means vary with how much individual observations vary within groups.** Running every pairwise t-test instead would inflate the false positive rate (see 1.46); ANOVA asks one joint question first.

**Hypotheses:** $`H_0: \mu_1 = \mu_2 = \cdots = \mu_k`$ against $H_1$: at least one mean differs.

**Splitting the variance:** the total sum of squares splits into a between-group part and a within-group part:

$$
SS_{\mathrm{total}} = \sum_{g}\sum_{i}(x_{gi} - \bar{x})^2 = \underbrace{\sum_g n_g(\bar{x}_g - \bar{x})^2}_{SS_{\mathrm{between}}} + \underbrace{\sum_g\sum_i (x_{gi} - \bar{x}_g)^2}_{SS_{\mathrm{within}}}
$$

**The F-statistic** divides each by its degrees of freedom and takes the ratio:

$$
F = \frac{SS_{\mathrm{between}} / (k - 1)}{SS_{\mathrm{within}} / (N - k)}
$$

Under $H_0$ both mean squares estimate the same noise variance, so $F$ is near 1. A large $F$ means the group means are further apart than the noise explains. The p-value comes from the F-distribution with $(k-1, N-k)$ degrees of freedom. With two groups, $F = t^2$ and ANOVA is the same as the Student's t-test (see 1.50).

**Assumptions:** independent observations, roughly normal residuals, and equal variances across groups. If variances differ, use **Welch's ANOVA**; if the data is skewed or ordinal, use **Kruskal-Wallis**.

**After a significant result:** the F-test only says some mean differs, not which.

- **Post-hoc pairwise comparisons:** Tukey's HSD compares all pairs while controlling the family-wise error rate; Dunnett's test compares each treatment with a single control; Games-Howell when variances are unequal.
- **Planned contrasts:** if you decided in advance which comparisons matter (each new variant against control), test only those, which keeps more power.
- **Effect size:** $`\eta^2 = SS_{\mathrm{between}} / SS_{\mathrm{total}}`$, the share of variance explained by the groups (the same correlation ratio as in 1.39). A significant $F$ with a tiny $\eta^2$ is usually not worth acting on.

**Extensions:** two-way ANOVA tests two factors and their interaction (does the price effect depend on region?); repeated-measures ANOVA handles the same units measured several times; ANCOVA adds a continuous covariate. All are special cases of a linear regression with categorical predictors.

```python
import numpy as np
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

rng = np.random.default_rng(1)
g1, g2, g3 = rng.normal(5, 1, 40), rng.normal(5.2, 1, 40), rng.normal(5.8, 1, 40)
print(stats.f_oneway(g1, g2, g3))

values = np.concatenate([g1, g2, g3])
labels = ["A"] * 40 + ["B"] * 40 + ["C"] * 40
print(pairwise_tukeyhsd(values, labels))
```

**What interviewers look for:** why one F-test beats many t-tests, the between versus within variance intuition, and the post-hoc step with error control.

### 1.52 What is the chi-square test, and when do you use the goodness-of-fit test versus the test of independence?

**The chi-square test compares observed counts in categories with the counts expected under a null hypothesis.** It works on frequencies, not means, so it is the standard test for categorical data.

**The statistic:** for each cell, square the gap between observed $O$ and expected $E$ counts, scale by $E$, and sum:

$$
\chi^2 = \sum_{\mathrm{cells}} \frac{(O - E)^2}{E}
$$

Large values mean the observed counts are far from what the null predicts. Under the null, the statistic follows a chi-square distribution with the appropriate degrees of freedom.

**Goodness-of-fit test (one variable):** do observed category counts match a specified distribution?

- Example: are support tickets spread evenly across the five weekdays? Is a die fair? Does the traffic split in an A/B test match the intended 50/50 (a **sample ratio mismatch** check)?
- Expected counts come from the hypothesised proportions: $`E_i = n p_i`$.
- Degrees of freedom: $k - 1$, minus one more for each parameter estimated from the data.

**Test of independence (two variables):** are two categorical variables associated?

- Example: does the choice of plan (basic, pro) depend on the acquisition channel?
- Expected count for each cell assumes independence: $`E_{ij} = (\mathrm{row}_i \times \mathrm{col}_j) / n`$.
- Degrees of freedom: $(r - 1)(c - 1)$.

**Worked example:** 140 users in a 2x2 table, with Yes counts A = 50, B = 30 and No counts A = 20, B = 40. Row totals are 80 and 60, column totals 70 and 70. Expected counts are 40, 40, 30, 30. Then $\chi^2 = 10^2/40 + 10^2/40 + 10^2/30 + 10^2/30 \approx 11.7$ with 1 degree of freedom, giving $p \approx 0.0006$: group and answer are associated.

```python
from scipy import stats

table = [[50, 30],
         [20, 40]]
chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
print(chi2, p, dof)

print(stats.chisquare([48, 52, 61, 39, 50]))   # goodness of fit, uniform expected
```

**Pitfalls**

- **Small expected counts:** the approximation breaks down when expected counts fall below about 5. Merge sparse categories or use Fisher's exact test (see 1.42).
- **Counts, not percentages:** the test needs raw frequencies, and each unit must appear in exactly one cell.
- **Significance is not strength:** with large samples, trivial associations become significant. Report Cramér's V as an effect size (see 1.42).
- **Yates' continuity correction** for 2x2 tables is conservative; with reasonable counts it is often turned off.
- **Paired categorical data** (the same users before and after) needs McNemar's test, not chi-square (see 1.20).

**What interviewers look for:** the observed versus expected logic, choosing between goodness-of-fit and independence, the expected-count rule, and pairing the test with an effect size.

### 1.53 What are the axioms of probability, and how are conditional probability and independence defined?

**Probability is a function that assigns a number to events, and Kolmogorov's three axioms are the only rules it must obey; everything else, including conditional probability and Bayes' theorem, follows from them.**

**The setup:** a sample space $\Omega$ of all possible outcomes, and events, which are subsets of $\Omega$. In the simple case of equally likely outcomes, $P(A) = |A| / |\Omega|$ (favourable over total), but the axioms also cover unequal and continuous cases.

**Kolmogorov's axioms**

1. **Non-negativity:** $P(A) \ge 0$ for every event $A$.
2. **Normalisation:** $P(\Omega) = 1$.
3. **Countable additivity:** for disjoint events $`A_1, A_2, \ldots`$, the probability of their union is the sum of their probabilities.

**Consequences:** $P(\emptyset) = 0$; the complement rule $P(A^c) = 1 - P(A)$; $P(A) \le 1$; and inclusion-exclusion, $P(A \cup B) = P(A) + P(B) - P(A \cap B)$. The complement rule is the standard trick for "at least one" questions (see 1.36).

**Conditional probability:** the probability of $A$ given that $B$ happened, defined when $P(B) \gt 0$:

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)}
$$

Conditioning shrinks the sample space to $B$ and rescales. Rearranging gives the **multiplication rule** $P(A \cap B) = P(A \mid B)P(B)$, and summing over a partition $`B_1, \ldots, B_k`$ gives the **law of total probability**, $`P(A) = \sum_i P(A \mid B_i)P(B_i)`$. Combining the two gives Bayes' theorem (see 1.24).

**Independence:** $A$ and $B$ are independent when

$$
P(A \cap B) = P(A)\thinspace P(B)
$$

which is equivalent to $P(A \mid B) = P(A)$: knowing $B$ tells you nothing about $A$.

**Subtleties interviewers probe**

- **Independent is not disjoint.** Disjoint events with positive probability are strongly dependent: if one happens, the other cannot.
- **Pairwise independence does not imply mutual independence.** Mutual independence of three events also requires $P(A \cap B \cap C) = P(A)P(B)P(C)$.
- **Conditional independence** ($A$ and $B$ independent given $`C`$) neither implies nor is implied by independence. Naive Bayes assumes features are conditionally independent given the class, which is rarely true but often works.
- **Confusing $P(A \mid B)$ with $P(B \mid A)$** is the prosecutor's fallacy; a positive test for a rare disease still usually means no disease (see 1.24).

**Worked example:** draw two cards without replacement. $P(\text{second is an ace} \mid \text{first is an ace}) = 3/51$, while unconditionally $P(\text{second is an ace}) = 4/52$ by symmetry. The draws are dependent; with replacement they would be independent.

**What interviewers look for:** the three axioms stated cleanly, conditional probability as a renormalised sample space, and the classic traps: disjoint versus independent and reversing the conditional.

### 1.54 What is a random variable, and what are expectation and its key properties?

**A random variable is a function that maps each outcome of a random experiment to a number, and its expectation is the probability-weighted average of those numbers, the long-run mean.** Random variables let you do arithmetic on uncertainty: sums, averages and losses are all random variables.

**Discrete versus continuous**

- **Discrete:** countable values, described by a probability mass function $p(x) = P(X = x)$. Examples: clicks per session, number of defects.
- **Continuous:** values on an interval, described by a probability density $f(x)$; probabilities are areas, $P(a \le X \le b) = \int_a^b f(x)\thinspace dx$, and any single value has probability zero.
- Both have a cumulative distribution function $F(x) = P(X \le x)$ (see 1.2, 1.3).

**Expectation**

$$
E[X] = \sum_x x\thinspace p(x) \qquad \text{or} \qquad E[X] = \int x\thinspace f(x)\thinspace dx
$$

and for a function of $X$, $E[g(X)] = \sum_x g(x)p(x)$ (the law of the unconscious statistician).

**Key properties**

- **Linearity:** $E[aX + bY + c] = aE[X] + bE[Y] + c$, always, even when $X$ and $Y$ are dependent. This is the most useful fact in probability puzzles.
- **Products:** $E[XY] = E[X]E[Y]$ only when $X$ and $Y$ are uncorrelated (for example independent).
- **Variance:** $\mathrm{Var}(X) = E[X^2] - (E[X])^2$, and $\mathrm{Var}(aX + b) = a^2\mathrm{Var}(X)$.
- **Variance of a sum:** $\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\mathrm{Cov}(X, Y)$; the covariance term vanishes for independent variables (see 1.15).
- **Law of total expectation:** $E[X] = E[E[X \mid Y]]$; average the conditional means, weighted by how often each condition occurs.
- **Jensen's inequality:** for convex $g$, $E[g(X)] \ge g(E[X])$. This is why the log of an average is not the average of the logs, and why KL divergence is non-negative (see 1.41).

**Worked example with indicators:** the expected number of fixed points in a random shuffle of $n$ items. Let $I_k = 1$ if item $k$ stays put; $E[I_k] = 1/n$. By linearity the expected count is $n \times 1/n = 1$, without needing the distribution of the count.

**The expectation may not exist:** the Cauchy distribution has no mean, and heavy-tailed data can have an infinite variance, so sample means never settle down (see 1.47).

**Where it shows up in ML:** risk is an expected loss, $E[L(y, f(x))]$, and training minimises its sample average; the bias-variance decomposition is an expectation over training sets (see 1.1); reinforcement learning maximises expected return.

**What interviewers look for:** a clear definition, linearity of expectation used confidently (indicator tricks), the variance-of-a-sum formula with covariance, and awareness that expectations can fail to exist.

### 1.55 What is the law of large numbers, and how does it differ from the Central Limit Theorem?

**The law of large numbers (LLN) says the sample average converges to the true mean as the sample grows; the Central Limit Theorem (CLT) says how the remaining error is distributed: approximately normal, with a spread that shrinks like $1/\sqrt{n}$.** The LLN gives the destination; the CLT describes the fluctuations around it.

**Statement:** for independent, identically distributed $`X_1, \ldots, X_n`$ with mean $\mu$,

$$
\bar{X}_n = \frac{1}{n}\sum_{i=1}^{n} X_i \thickspace\longrightarrow\thickspace \mu \quad \text{as } n \to \infty
$$

- **Weak law:** convergence in probability. For any tolerance $\varepsilon \gt 0$, $P(|\bar{X}_n - \mu| \gt \varepsilon) \to 0$. If the variance $\sigma^2$ is finite, Chebyshev's inequality gives a quick proof: that probability is at most $\sigma^2/(n\varepsilon^2)$.
- **Strong law:** almost sure convergence. With probability 1, the sequence of averages actually reaches $\mu$ in the limit. It only needs a finite mean.

**The CLT adds the shape and the rate:**

$$
\sqrt{n}\thinspace\frac{\bar{X}_n - \mu}{\sigma} \thickspace\longrightarrow\thickspace N(0, 1)
$$

so $\bar{X}_n$ is approximately $N(\mu, \sigma^2/n)$ (see 1.27).

**Side by side**

| | Law of large numbers | Central Limit Theorem |
|---|---|---|
| Says | The average converges to the mean | The error is approximately normal |
| Needs | Finite mean | Finite variance |
| Gives | Consistency | Confidence intervals, p-values, rates |
| Scale | $\bar{X}_n - \mu \to 0$ | $\bar{X}_n - \mu$ is of order $\sigma/\sqrt{n}$ |

**Common misreadings**

- **The gambler's fallacy:** the LLN does not mean outcomes "balance out". After ten heads, the next flip is still 50/50; early deviations are diluted by later data, not corrected.
- **It needs a finite mean:** for the Cauchy distribution the average of $n$ draws has the same distribution as a single draw, so it never converges. Heavy-tailed revenue data converges slowly (see 1.47).
- **Independence matters:** strongly correlated observations (time series, clustered users) converge more slowly, and the effective sample size is smaller than $n$.

**Why it matters in practice**

- Monte Carlo estimation (see 1.87) and the empirical risk minimised in training both rely on the LLN: averages over samples approximate expectations.
- Insurance, A/B testing and capacity planning rely on pooled averages being predictable even when individuals are not.
- Stochastic gradient descent works because the mini-batch gradient is an unbiased average whose noise falls as the batch grows.

```python
import numpy as np
rng = np.random.default_rng(0)
x = rng.exponential(scale=2.0, size=100_000)          # true mean 2
running_mean = np.cumsum(x) / np.arange(1, x.size + 1)
print(running_mean[[9, 99, 9_999, 99_999]])          # approaches 2
```

**What interviewers look for:** a clean statement, the distinction between convergence (LLN) and the error distribution (CLT), the $1/\sqrt{n}$ rate, and the gambler's fallacy and heavy-tail caveats.

### 1.56 What is measure theory, and why does probability theory need it?

**Measure theory is the mathematics of assigning sizes (length, area, probability) to sets in a consistent way, and modern probability is built on it: a probability is simply a measure whose total size is 1.** You rarely compute with it as an engineer, but it explains why densities, expectations and conditioning behave as they do.

**Why naive probability is not enough**

- With finitely many outcomes, you can assign a probability to every subset. On the real line you cannot: there exist pathological sets (Vitali sets) that cannot be given a consistent "length". So probability must be defined only on a well-behaved collection of events.
- Discrete variables use sums and continuous variables use integrals; many real variables are mixed (a purchase amount that is exactly 0 with probability 0.9, otherwise continuous). Measure theory handles all three with one integral.
- Limits of random variables (the laws of large numbers, convergence of estimators) need precise definitions of convergence.

**The core objects**

- **Sigma-algebra $\mathcal{F}$:** the collection of events you are allowed to measure. It contains $\Omega$ and is closed under complements and countable unions. On the real line the standard choice is the **Borel sigma-algebra**, generated by intervals.
- **Measure $\mu$:** a non-negative function on $\mathcal{F}$ that is countably additive. Lebesgue measure gives intervals their length; counting measure counts points.
- **Probability space $(\Omega, \mathcal{F}, P)$:** a measure space with $P(\Omega) = 1$. Kolmogorov's axioms (see 1.53) are exactly this definition.
- **Random variable:** a **measurable function** $X: \Omega \to \mathbb{R}$, meaning every event of the form $\lbrace X \le x\rbrace$ is in $\mathcal{F}$, so it has a probability.
- **Expectation:** the Lebesgue integral $E[X] = \int_\Omega X\thinspace dP$. It covers discrete, continuous and mixed cases at once.

**Ideas that come straight from it**

- **"Almost surely":** an event of probability 1 can still have exceptions, as long as they form a set of measure zero. A continuous variable never equals exactly 0.5, yet 0.5 is a possible value.
- **Densities as Radon-Nikodym derivatives:** a density exists when the distribution is absolutely continuous with respect to a reference measure; a pmf is a density with respect to counting measure. The same theorem gives likelihood ratios and importance-sampling weights, $dP/dQ$.
- **KL divergence is infinite** when $P$ puts mass where $Q$ has none, which is the absolute continuity condition (see 1.41).
- **Convergence theorems** (monotone and dominated convergence) justify swapping limits with expectations, for example moving a gradient inside an expectation, as in policy gradients and the reparameterisation trick.
- **Conditional expectation** given a sigma-algebra is the rigorous way to condition on events of probability zero, and it underlies martingales and stochastic calculus (see 1.73, 1.75).

**What interviewers look for:** for quant and research roles, the probability space triple, why not every set can be measured, and how measure theory unifies discrete and continuous cases. For most ML roles, a clear intuitive explanation and an example such as "almost surely" or densities is enough.

### 1.57 What is a sampling distribution, and what is the standard error?

**A sampling distribution is the distribution a statistic (a mean, a proportion, a model's accuracy) would have across many repeated samples of the same size from the same population; the standard error is the standard deviation of that distribution.** It measures how much an estimate would move if you collected the data again, and it drives every confidence interval and hypothesis test.

**Data distribution versus sampling distribution**

- The **data distribution** describes individual observations, with spread $\sigma$.
- The **sampling distribution** describes a statistic computed from $n$ observations, with spread equal to the standard error.
- For the mean they are linked:

$$
\mathrm{SE}(\bar{X}) = \frac{\sigma}{\sqrt{n}} \approx \frac{s}{\sqrt{n}}
$$

Quadrupling the sample halves the standard error. By the CLT the sampling distribution of the mean is approximately normal even when the data is not (see 1.27).

**Standard errors for common statistics**

- **Proportion:** $\mathrm{SE}(\hat{p}) = \sqrt{\hat{p}(1 - \hat{p}) / n}$.
- **Difference of two independent means:** $`\sqrt{s_1^2/n_1 + s_2^2/n_2}`$, which is the denominator of Welch's t-test (see 1.50).
- **Regression coefficient:** reported by every regression package; it grows with collinearity (see 1.32).
- **Ratio metrics or clustered data:** use the delta method or cluster-robust errors (see 1.49).
- **Anything else** (a median, an AUC, a percentile): estimate it with the bootstrap, which simulates the sampling distribution by resampling (see 1.29).

**How it is used**

- **Confidence intervals:** estimate plus or minus a critical value times the standard error, $\bar{x} \pm 1.96\thinspace\mathrm{SE}$ for 95 percent (see 1.22).
- **Test statistics:** (estimate minus null value) divided by SE (see 1.19).
- **Sample size planning:** choose $n$ so that the SE is small enough to detect the effect you care about (see 1.45).

**Worked example:** 400 users have mean spend \$50 with standard deviation \$40. The standard error is $40/\sqrt{400} = 2$, so a 95 percent interval for the true mean is about \$46 to \$54. The individual spends vary by \$40, but the mean is known to within about \$4.

```python
import numpy as np
rng = np.random.default_rng(0)
population = rng.lognormal(mean=3.5, sigma=0.8, size=1_000_000)

means = [rng.choice(population, 400).mean() for _ in range(5_000)]
print(np.std(means))                          # simulated standard error
print(population.std() / np.sqrt(400))        # sigma / sqrt(n)
```

**Pitfalls**

- **Standard deviation versus standard error:** SD describes the spread of the data; SE describes the precision of an estimate. Error bars must say which.
- **Non-independent data** makes the formula SE too small (users with many sessions, time series).
- **Small samples from skewed data:** the normal approximation to the sampling distribution can be poor.

**What interviewers look for:** the repeated-sampling idea, the $\sigma/\sqrt{n}$ formula and its implications, the SD versus SE distinction, and the bootstrap when no formula exists.

### 1.58 What properties make a good estimator: bias, variance, consistency and efficiency?

**An estimator is a rule for turning data into a guess of an unknown quantity, and it is judged by how its errors behave across repeated samples: whether it is centred on the truth (bias), how much it scatters (variance), whether it improves with more data (consistency), and whether it uses the data as well as possible (efficiency).**

**Bias:** the average error of the estimator $\hat\theta$:

$$
\mathrm{Bias}(\hat\theta) = E[\hat\theta] - \theta
$$

- The sample mean is unbiased for $\mu$.
- The variance estimator that divides by $n$ is biased low; dividing by $n - 1$ (Bessel's correction) removes the bias (see 1.13).
- The MLE of a normal variance is biased in small samples but the bias vanishes as $n$ grows (see 1.25).

**Variance:** how much $\hat\theta$ changes from sample to sample; its square root is the standard error (see 1.57).

**Mean squared error ties them together:**

$$
\mathrm{MSE}(\hat\theta) = E\left[(\hat\theta - \theta)^2\right] = \mathrm{Bias}(\hat\theta)^2 + \mathrm{Var}(\hat\theta)
$$

This is the estimator version of the bias-variance trade-off (see 1.1). An unbiased estimator is not automatically best: **shrinkage** estimators (ridge regression, James-Stein, Bayesian priors) accept a little bias for a large cut in variance and often have lower MSE.

**Consistency:** $\hat\theta_n$ converges in probability to $\theta$ as $n \to \infty$. A sufficient condition is that bias and variance both go to zero. Consistency is the minimum requirement; an inconsistent estimator stays wrong no matter how much data you collect, for example a regression coefficient with omitted-variable bias.

**Efficiency:** among unbiased estimators, the one with the smallest variance. The **Cramér-Rao lower bound** sets the floor:

$$
\mathrm{Var}(\hat\theta) \ge \frac{1}{n\thinspace I(\theta)}
$$

where $I(\theta)$ is the Fisher information. The MLE is asymptotically efficient: in large samples it reaches this bound. For normal data the mean is more efficient than the median (the median's variance is about 57 percent larger); for heavy-tailed data the median wins.

**Other properties**

- **Robustness:** sensitivity to outliers or model violations (median, trimmed mean, Huber loss).
- **Asymptotic normality:** the estimator is approximately normal in large samples, which allows standard errors and intervals.
- **Sufficiency:** the estimator uses a statistic that captures all the information in the data about $\theta$.

```python
import numpy as np
rng = np.random.default_rng(0)
true_var, n = 4.0, 10
samples = rng.normal(0, 2, size=(100_000, n))
for ddof in (0, 1):
    est = samples.var(axis=1, ddof=ddof)
    print(ddof, est.mean() - true_var, est.var(), ((est - true_var) ** 2).mean())
```

The $n$ version is biased but has lower variance; here its MSE is actually lower than the unbiased version's.

**What interviewers look for:** the MSE decomposition, the point that unbiased is not the same as best (shrinkage), consistency as the minimum bar, and the Cramér-Rao bound and MLE efficiency for senior or research roles.

### 1.59 How does Bayesian inference work in practice: priors, posteriors, conjugate priors, credible intervals and MCMC?

**Bayesian inference treats unknown parameters as random variables: you start with a prior distribution, update it with the likelihood of the observed data using Bayes' theorem, and get a posterior distribution that represents everything you now believe.** Every answer (estimates, intervals, decisions) comes from that posterior (see 1.24, 1.26).

**The update rule:**

$$
p(\theta \mid D) = \frac{p(D \mid \theta)\thinspace p(\theta)}{p(D)} \propto p(D \mid \theta)\thinspace p(\theta)
$$

The evidence $p(D)$ only normalises; it matters when comparing models.

**Choosing a prior**

- **Informative priors** encode real knowledge, such as previous experiments showing conversion lifts are rarely above 10 percent.
- **Weakly informative priors** rule out absurd values without dominating the data, such as $N(0, 2.5^2)$ on standardised regression coefficients.
- **Flat priors** are not truly uninformative and can be improper; with little data the prior matters, so run a sensitivity check.
- As data grows, the likelihood dominates and the posterior concentrates around the MLE (see 1.25).

**Conjugate priors:** when the prior and posterior belong to the same family, the update has a closed form.

| Likelihood | Conjugate prior | Posterior |
|---|---|---|
| Bernoulli or binomial | $`\mathrm{Beta}(\alpha, \beta)`$ | $`\mathrm{Beta}(\alpha + \text{successes}, \beta + \text{failures})`$ |
| Poisson | Gamma | Gamma |
| Normal (known variance) | Normal | Normal |
| Multinomial | Dirichlet | Dirichlet |

**Worked example:** conversion rate with a Beta(1, 1) prior; you see 40 conversions in 1,000 visits. The posterior is Beta(41, 961), with mean $41/1002 \approx 0.041$. The prior acts like pseudo-counts.

**Summarising the posterior**

- **Point estimates:** posterior mean, median, or mode (the mode is the MAP estimate).
- **Credible interval:** a 95 percent credible interval contains the parameter with 95 percent posterior probability, which is the statement people wrongly attach to frequentist confidence intervals (see 1.22). Use equal-tailed or highest-density intervals.
- **Decision quantities:** $P(\text{B better than A})$, expected loss of shipping, posterior predictive distribution of new data.

```python
import numpy as np
from scipy import stats

post_a = stats.beta(1 + 40, 1 + 960)
post_b = stats.beta(1 + 52, 1 + 948)
print(post_b.ppf([0.025, 0.975]))                       # 95% credible interval
draws_a, draws_b = post_a.rvs(100_000), post_b.rvs(100_000)
print((draws_b > draws_a).mean())                       # P(B > A)
```

**When there is no closed form:** most realistic models (hierarchical models, logistic regression) have posteriors that cannot be computed analytically.

- **MCMC** builds a Markov chain whose stationary distribution is the posterior and uses its samples (see 1.71, 1.87). Metropolis-Hastings proposes moves and accepts them by a probability ratio; **Hamiltonian Monte Carlo** and its adaptive version **NUTS** use gradients and are the default in PyMC and Stan.
- **Diagnostics:** run several chains and check $\hat{R}$ near 1.0, effective sample size, divergences, and trace plots.
- **Variational inference** fits an approximate distribution by optimisation; faster and scalable but tends to underestimate uncertainty.
- **Laplace approximation** fits a Gaussian at the MAP.

**Where it pays off:** small data, hierarchical pooling across many groups (stores, regions, segments), A/B tests reported as probabilities of improvement, Bayesian optimisation for hyperparameters, and uncertainty estimates for decisions.

**What interviewers look for:** the prior-times-likelihood update, a conjugate example done by hand, the credible versus confidence interval distinction, and knowing when to reach for MCMC or variational inference and how to check convergence.

### 1.60 What are vectors and vector spaces, and what do span, basis, linear independence and dimension mean?

**A vector space is a set of objects (vectors) that you can add together and multiply by scalars while staying inside the set.** In machine learning a vector is usually a list of numbers in $\mathbb{R}^n$: a feature row, an embedding or a parameter vector. The same rules also apply to polynomials, functions and matrices.

**The axioms in practice:** adding two vectors, or scaling one, gives another vector in the space. There is a zero vector. Addition is commutative and associative, and scalar multiplication distributes over addition.

**Key ideas**

- **Linear combination:** $`a_1 v_1 + a_2 v_2 + \cdots + a_k v_k`$ for scalars $a_i$.
- **Span:** the set of all linear combinations of some vectors. Two non-parallel vectors in $\mathbb{R}^3$ span a plane through the origin.
- **Linear independence:** no vector in the set can be written as a combination of the others. Equivalently, $`a_1 v_1 + \cdots + a_k v_k = 0`$ only when every $a_i = 0$.
- **Basis:** a linearly independent set that spans the whole space. Every vector then has exactly one set of coordinates in that basis.
- **Dimension:** the number of vectors in any basis. Every basis of a space has the same size, so $\mathbb{R}^n$ has dimension $n$.
- **Subspace:** a subset that is itself a vector space. It must contain the zero vector, so a plane not through the origin is not a subspace.

**Worked example:** $v_1 = (1, 2)$ and $v_2 = (2, 4)$ are dependent, because $`v_2 = 2v_1`$. Their span is a line, so dimension 1. Adding $v_3 = (0, 1)$ gives a basis of $\mathbb{R}^2$.

**Checking independence numerically:** stack the vectors as columns. They are independent exactly when the matrix rank equals the number of vectors.

```python
import numpy as np

V = np.array([[1, 2], [2, 4], [0, 1]]).T   # vectors as columns
print(np.linalg.matrix_rank(V))             # 2: only two independent directions
```

**Why it matters in ML**

- **Collinear features** (see 1.32) are linearly dependent columns of the design matrix. The least-squares solution is then not unique and the coefficients become unstable.
- **Embeddings** live in a vector space. Similarity search, analogies ("king minus man plus woman") and averaging all depend on linear structure.
- **PCA** (see 9.19) finds a new orthonormal basis in which the first few directions capture most of the variance, so the data effectively lives in a lower-dimensional subspace.
- **Low-rank adaptation (LoRA)** assumes the weight update lies in a low-dimensional subspace.

**What interviewers look for:** precise definitions of span, independence and basis, the link between rank and independence, and examples such as collinearity and PCA that show why the ideas matter.

### 1.61 How is a matrix a linear transformation, and what do rank, determinant and inverse tell you?

**Every $m \times n$ matrix $A$ defines a linear map from $\mathbb{R}^n$ to $\mathbb{R}^m$, $x \mapsto Ax$, and every linear map between finite-dimensional spaces can be written as a matrix once you choose bases.** A map is linear when $T(ax + by) = aT(x) + bT(y)$. Linear maps include rotations, scalings, shears and projections, but not translations.

**Reading a matrix geometrically:** the columns of $A$ are where the basis vectors land. $Ax$ is a combination of the columns, weighted by the entries of $x$. A product $AB$ means "apply $B$, then $A$", so matrix multiplication is composition of maps.

**Rank**

- The rank is the dimension of the **column space** (the image of the map), which always equals the dimension of the row space.
- **Rank-nullity theorem:** $\mathrm{rank}(A) + \dim \mathrm{null}(A) = n$. Every lost dimension of output corresponds to a direction in the input that is sent to zero.
- **Full rank** means no information is lost. A **rank-deficient** design matrix means collinear features (see 1.32).
- **Low-rank** matrices compress well: an $m \times n$ matrix of rank $r$ needs only $r(m + n)$ numbers (the idea behind LoRA and truncated SVD in 1.44).

**Determinant** (square matrices only)

- $|\det A|$ is the factor by which the map scales volume. Its sign says whether orientation is flipped.
- $\det A = 0$ means the map squashes space into a lower dimension: the matrix is singular, and its rank is less than $n$.
- $\det(AB) = \det A \det B$, and $\det A$ equals the product of the eigenvalues (see 1.30).
- In ML it appears in the multivariate Gaussian density and in normalising flows, where $\log |\det J|$ corrects the density for the change of variables.

**Inverse**

- $A^{-1}$ exists only when $A$ is square and full rank (equivalently $`\det A \ne 0`$). It undoes the map: $A^{-1}Ax = x$.
- $(AB)^{-1} = B^{-1}A^{-1}$, since undoing a composition reverses the order.
- **In practice, do not compute inverses.** To solve $Ax = b$, use `np.linalg.solve` (an LU factorisation), which is faster and more accurate. For non-square or singular matrices, the **pseudoinverse** $A^{+}$ from the SVD gives the least-squares, minimum-norm solution.

```python
import numpy as np

A = np.array([[2.0, 1.0], [1.0, 3.0]])
b = np.array([1.0, 2.0])
x = np.linalg.solve(A, b)                 # preferred over inv(A) @ b
print(np.linalg.det(A), np.linalg.matrix_rank(A), x)
```

**Near-singularity matters more than exact singularity.** A determinant close to zero is not a reliable warning, because it depends on scale. The **condition number** (ratio of largest to smallest singular value, see 11.33 and 1.91) measures how much errors are amplified when solving with $A$.

**What interviewers look for:** the geometric view (columns are images of basis vectors, products are composition), rank-nullity, determinant as volume scaling, and knowing to use `solve` or the pseudoinverse instead of an explicit inverse.

### 1.62 What are orthogonality and projections, and how do they relate to least squares?

**Two vectors are orthogonal when their dot product is zero, and projecting a vector onto a subspace finds the closest point in that subspace.** Least squares is exactly this projection: the fitted values are the projection of the target onto the column space of the design matrix.

**Orthogonality**

- $u \cdot v = \Vert u\Vert\Vert v\Vert\cos\theta$, so $u \cdot v = 0$ means a 90 degree angle.
- An **orthonormal** set has mutually orthogonal unit vectors. In an orthonormal basis, coordinates are just dot products, which makes computation simple and stable.
- An **orthogonal matrix** $Q$ has orthonormal columns, so $Q^\top Q = I$ and $Q^{-1} = Q^\top$. It preserves lengths and angles (rotations and reflections), and its condition number is 1.

**Projection onto a vector:** the projection of $b$ onto direction $a$ is

$$
\mathrm{proj}_a(b) = \frac{a^\top b}{a^\top a}\thinspace a
$$

The residual $b - \mathrm{proj}_a(b)$ is orthogonal to $a$.

**Projection onto a subspace:** for the column space of a full-rank matrix $X$, the projection matrix is

$$
P = X(X^\top X)^{-1}X^\top
$$

$P$ is symmetric and idempotent ($P^2 = P$: projecting twice changes nothing). If the columns of $Q$ are orthonormal, it simplifies to $P = QQ^\top$.

**Link to least squares:** to minimise $\Vert y - X\beta\Vert^2$, the residual must be orthogonal to every column of $X$:

$$
X^\top(y - X\hat\beta) = 0 \quad \Rightarrow \quad X^\top X \hat\beta = X^\top y
$$

These are the **normal equations**. The fitted values $\hat y = X\hat\beta = Py$ are the projection of $y$ onto the column space, and $P$ is called the **hat matrix**. Its diagonal entries are the **leverages** used in regression diagnostics.

**Worked example:** project $b = (2, 3)$ onto $a = (1, 0)$. Then $a^\top b = 2$ and $a^\top a = 1$, so the projection is $(2, 0)$. The residual $(0, 3)$ is orthogonal to $a$.

**Computing it well:** forming $X^\top X$ squares the condition number. Solvers instead use a **QR decomposition** ($X = QR$, then solve $`R\beta = Q^\top y`$) or the SVD (see 1.64).

```python
import numpy as np

X = np.c_[np.ones(5), np.arange(5.0)]
y = np.array([1.0, 2.9, 5.1, 7.0, 9.2])
beta, *_ = np.linalg.lstsq(X, y, rcond=None)   # SVD-based, stable
resid = y - X @ beta
print(beta, X.T @ resid)                        # second output is about zero
```

**Other uses:** Gram-Schmidt builds orthonormal bases; PCA projects onto the top principal components (see 9.19); orthogonal weight initialisation keeps signal norms stable in deep networks; and attention heads project inputs into query, key and value subspaces.

**What interviewers look for:** the geometric picture of least squares as projection, deriving the normal equations from the orthogonality condition, the properties of $P$, and knowing why QR or SVD beats forming $X^\top X$.

### 1.63 What is a positive definite matrix, and why does it matter in machine learning?

**A symmetric matrix $A$ is positive definite (PD) if $x^\top A x \gt 0$ for every non-zero vector $x$, and positive semi-definite (PSD) if $x^\top A x \ge 0$.** Geometrically, the quadratic form $x^\top A x$ is a bowl that curves upwards in every direction.

**Equivalent tests** (for symmetric $`A`$)

- All eigenvalues are positive (PD) or non-negative (PSD).
- A **Cholesky factorisation** $A = LL^\top$ exists with positive diagonal (PD). This is the fastest practical test.
- All leading principal minors are positive (Sylvester's criterion), useful by hand for small matrices.
- $A = B^\top B$ for some matrix $B$ (PSD always; PD if $B$ has full column rank).

**Where they appear**

- **Covariance matrices** are always PSD, since $x^\top \Sigma x$ is the variance of $x^\top X$, which cannot be negative. They are PD unless some feature is an exact linear combination of others.
- **Optimisation:** a stationary point is a strict local minimum when the Hessian is PD (see 1.67). A twice-differentiable function is convex exactly when its Hessian is PSD everywhere. Newton's method needs a PD Hessian to guarantee a descent direction (see 11.35).
- **Least squares:** $X^\top X$ is PSD, and PD when $X$ has full column rank. Ridge regression solves $(X^\top X + \lambda I)\beta = X^\top y$, and adding $\lambda I$ makes the matrix PD and better conditioned.
- **Kernels:** a valid kernel (Mercer's condition) gives a PSD Gram matrix. In Gaussian processes the kernel matrix must be PD to be inverted and factorised.
- **Multivariate Gaussian:** the density needs a PD covariance so that $\Sigma^{-1}$ and $\det \Sigma$ exist. Sampling uses $x = \mu + Lz$ with the Cholesky factor $L$.
- **Mahalanobis distance** $\sqrt{(x - \mu)^\top \Sigma^{-1}(x - \mu)}$ is a proper distance only when $\Sigma$ is PD.

**Worked example:** compare these two symmetric matrices.

```math
A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}, \qquad B = \begin{pmatrix} 1 & 2 \\ 2 & 1 \end{pmatrix}
```

$A$ has eigenvalues 3 and 1, so it is PD. $B$ has eigenvalues 3 and $-1$, so it is indefinite: its quadratic form is a saddle.

**Practical fixes when a matrix "should" be PD but is not:** sample covariances with more features than rows, or estimated correlation matrices with missing data, can be PSD or slightly indefinite because of rounding.

- Add **jitter**: $A + \epsilon I$ with a small $\epsilon$ (standard in Gaussian process code).
- Use **shrinkage estimators** such as Ledoit-Wolf for covariance.
- Clip negative eigenvalues to zero and reconstruct (nearest PSD matrix).

```python
import numpy as np

def is_pd(A):
    try:
        np.linalg.cholesky(A)
        return True
    except np.linalg.LinAlgError:
        return False

print(is_pd(np.array([[2.0, 1.0], [1.0, 2.0]])), is_pd(np.array([[1.0, 2.0], [2.0, 1.0]])))
```

**What interviewers look for:** the definition and the eigenvalue test, Cholesky as the practical check, and concrete roles: covariance, Hessians and convexity, ridge, kernels and Gaussian processes, plus the jitter fix.

### 1.64 What are the main matrix decompositions (LU, QR, Cholesky, eigendecomposition and SVD), and when is each used?

**A matrix decomposition rewrites a matrix as a product of simpler matrices (triangular, orthogonal or diagonal) so that solving, inverting or analysing it becomes cheap and stable.** Choosing the right one is about the matrix's shape and structure and what you need from it.

| Decomposition | Form | Applies to | Main uses |
|---|---|---|---|
| **LU** | $PA = LU$ | Square, non-singular | Solving $Ax = b$, determinants |
| **Cholesky** | $A = LL^\top$ | Symmetric positive definite | Fast solves, Gaussian sampling, GPs |
| **QR** | $A = QR$ | Any $m \times n$ | Least squares, eigenvalue algorithms |
| **Eigendecomposition** | $A = V\Lambda V^{-1}$ | Square, diagonalisable | Dynamics, PCA on covariance, Markov chains |
| **SVD** | $A = U\Sigma V^\top$ | Any matrix | Rank, pseudoinverse, low-rank approximation |

**LU** ($L$ lower triangular, $U$ upper triangular, $P$ a row permutation for stability). It is Gaussian elimination stored for reuse: factor once in $O(n^3)$, then solve for each new right-hand side in $O(n^2)$ by forward and back substitution. $\det A$ is the product of $U$'s diagonal (up to sign). This is what `np.linalg.solve` uses.

**Cholesky:** for symmetric PD matrices (see 1.63), about twice as fast as LU and numerically very stable. It is used for covariance matrices: sampling $x = \mu + Lz$, Gaussian process inference, and as the quickest test of positive definiteness.

**QR** ($Q$ with orthonormal columns, $R$ upper triangular). It is the standard stable way to solve least squares: $R\beta = Q^\top y$ avoids forming $X^\top X$, which would square the condition number (see 1.62). Repeated QR steps are also the basis of the QR algorithm for computing eigenvalues.

**Eigendecomposition** (see 1.30): $V$ holds the eigenvectors and $\Lambda$ the eigenvalues. For symmetric matrices it becomes $A = Q\Lambda Q^\top$ with orthonormal $Q$ (the spectral theorem). It makes powers easy, $A^k = V\Lambda^k V^{-1}$, which explains Markov chain convergence, the stability of linear dynamics, and exploding or vanishing gradients in RNNs. PCA is the eigendecomposition of the covariance matrix.

**SVD** (see 1.44): works for any matrix, with orthonormal $U$ and $V$ and non-negative singular values in $\Sigma$. Truncating to the top $k$ singular values gives the best rank-$`k`$ approximation (Eckart-Young). It gives the rank, the condition number $`\sigma_{\max}/\sigma_{\min}`$, and the pseudoinverse, and it is the most robust but most expensive choice.

**Choosing in practice**

- Square system, general matrix: LU.
- Symmetric PD (covariance, kernel, normal equations): Cholesky.
- Least squares, tall matrix: QR, or SVD if the matrix may be rank-deficient.
- Spectrum of a symmetric matrix: `eigh`, not the general `eig`.
- Compression, denoising, recommender embeddings, PCA on data: (truncated or randomised) SVD.

```python
import numpy as np, scipy.linalg as sla

A = np.array([[4.0, 2.0], [2.0, 3.0]])
P, L, U = sla.lu(A)
C = np.linalg.cholesky(A)
Q, R = np.linalg.qr(A)
w, V = np.linalg.eigh(A)
Uu, s, Vt = np.linalg.svd(A)
```

**What interviewers look for:** knowing the form and preconditions of each decomposition, the cost and stability trade-offs, and matching each to an ML use: Cholesky for covariances and GPs, QR for regression, SVD for low-rank structure and PCA.

### 1.65 What are limits and continuity, and why do they matter for differentiability in machine learning?

**A limit describes the value a function approaches as its input approaches a point, and a function is continuous at a point when the limit exists and equals the function's value there.** Differentiability is a stronger condition built on limits, and it is what gradient-based training relies on.

**Limit:** $\lim_{x \to a} f(x) = L$ means $f(x)$ can be made as close to $L$ as you like by taking $x$ close enough to $a$. Formally, for every $\epsilon \gt 0$ there is a $\delta \gt 0$ with $|f(x) - L| \lt \epsilon$ whenever $0 \lt |x - a| \lt \delta$. The left and right limits must agree.

**Continuity at $a$:** $f(a)$ is defined, the limit exists, and $\lim_{x \to a} f(x) = f(a)$. Intuitively, no jumps, gaps or blow-ups.

**Differentiability at $a$:** the limit

$$
f'(a) = \lim_{h \to 0} \frac{f(a + h) - f(a)}{h}
$$

exists. Differentiable implies continuous, but not the other way round: $|x|$ is continuous at 0 but has a corner, so the left slope ($`-1`$) and right slope ($`+1`$) differ.

**Why this matters in ML**

- **Gradient descent needs derivatives.** Losses built from smooth parts (MSE, cross-entropy, sigmoid, softmax) are differentiable everywhere.
- **ReLU is not differentiable at 0.** Frameworks simply use a **subgradient** (0 or 1) there. This works because the exact point 0 is hit with probability near zero, and the function is still continuous. GELU and SiLU are smooth alternatives.
- **L1 regularisation** has a kink at 0, which is why it produces exact zeros. It is handled with subgradients or proximal methods (soft-thresholding).
- **Discontinuous objectives** such as accuracy, argmax or rounding have zero or undefined gradients almost everywhere. They need smooth surrogates (cross-entropy instead of accuracy), straight-through estimators, or gradient-free methods (see 11.40).
- **Smoothness and step size:** convergence guarantees assume the gradient is **Lipschitz continuous** ($L$-smooth), meaning it cannot change faster than $L$ times the distance moved. That gives the safe learning rate $1/L$ (see 11.33).
- **Numerical limits:** derivatives approximated with a small $h$ trade truncation error against round-off error (see 1.85).

**Useful limits to know:** $\lim_{x \to 0} \sin x / x = 1$, $\lim_{n \to \infty}(1 + 1/n)^n = e$ (continuous compounding), and $\lim_{x \to 0^+} x \log x = 0$, which is why $0 \log 0$ is treated as 0 in entropy.

**What interviewers look for:** clear definitions, the fact that differentiable implies continuous but not conversely, the ReLU and L1 examples with subgradients, and why non-differentiable metrics need surrogate losses.

### 1.66 What are derivatives, the chain rule and partial derivatives in multivariable calculus?

**A derivative measures how fast a function's output changes as its input changes; the chain rule differentiates compositions of functions; and a partial derivative measures change in one input while holding the others fixed.** Together they are the mathematics of backpropagation.

**Derivative:** $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$, the slope of the tangent line. It gives the best linear approximation $f(x + h) \approx f(x) + f'(x)h$.

**Rules to know**

- Power: $(x^n)' = nx^{n-1}$. Exponential and log: $(e^x)' = e^x$, $(\ln x)' = 1/x$.
- Sum and product: $(fg)' = f'g + fg'$. Quotient: $(f/g)' = (f'g - fg')/g^2$.
- **Sigmoid:** $\sigma'(x) = \sigma(x)(1 - \sigma(x))$, at most 0.25, one cause of vanishing gradients.

**Chain rule:** if $y = f(g(x))$, then

$$
\frac{dy}{dx} = f'(g(x))\thinspace g'(x)
$$

For a deep network $`L = \ell(f_n(\cdots f_1(x)))`$, the gradient is a product of local derivatives, one per layer. **Backpropagation** applies the chain rule from the output backwards, reusing intermediate results so the full gradient costs about the same as one forward pass (reverse-mode automatic differentiation). Long products of factors below or above 1 cause vanishing or exploding gradients (see 11.2).

**Partial derivatives:** for $`f(x_1, \ldots, x_n)`$, $\frac{\partial f}{\partial x_i}$ treats every other variable as a constant. Example: $f(x, y) = x^2 y + \sin y$ gives $\partial f/\partial x = 2xy$ and $\partial f/\partial y = x^2 + \cos y$.

**Multivariable chain rule:** if $z$ depends on $x$ and $y$, which both depend on $t$,

$$
\frac{dz}{dt} = \frac{\partial z}{\partial x}\frac{dx}{dt} + \frac{\partial z}{\partial y}\frac{dy}{dt}
$$

Contributions along every path are added. This is why gradients accumulate (are summed) when a tensor is used in several places in a network.

**Other multivariable ideas**

- The **gradient** collects all partial derivatives (see 1.67).
- The **directional derivative** in unit direction $u$ is $\nabla f \cdot u$. It is largest when $u$ points along the gradient, which is why steepest descent steps along $-\nabla f$.
- **Total differential:** $`df = \sum_i \frac{\partial f}{\partial x_i} dx_i`$, the basis of error propagation and the delta method (see 1.49).
- Mixed partial derivatives are equal ($`\partial^2 f/\partial x \partial y = \partial^2 f/\partial y \partial x`$) when they are continuous.

```python
import torch

x = torch.tensor(1.5, requires_grad=True)
y = torch.tensor(0.5, requires_grad=True)
f = x**2 * y + torch.sin(y)
f.backward()
print(x.grad, y.grad)        # 2xy = 1.5, x^2 + cos(y) = 3.1276
```

**What interviewers look for:** fluent use of the rules, the chain rule as the core of backpropagation, summing over paths in the multivariable case, and the link from directional derivatives to why gradient descent follows $-\nabla f$.

### 1.67 What are the gradient, the Jacobian and the Hessian?

**They are the first- and second-order derivatives of multivariable functions.** The gradient is the vector of first derivatives of a scalar function, the Jacobian is the matrix of first derivatives of a vector-valued function, and the Hessian is the matrix of second derivatives of a scalar function.

**Gradient:** for $f: \mathbb{R}^n \to \mathbb{R}$,

$$
\nabla f(x) = \left(\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n}\right)
$$

It points in the direction of steepest increase, its length is the rate of increase, and it is perpendicular to level sets. Gradient descent updates $\theta \leftarrow \theta - \eta \nabla L(\theta)$. At a minimum, $\nabla f = 0$.

**Jacobian:** for $F: \mathbb{R}^n \to \mathbb{R}^m$, the $m \times n$ matrix $`J_{ij} = \partial F_i / \partial x_j`$. It is the best linear approximation of $F$ near a point: $F(x + h) \approx F(x) + Jh$.

- **Backpropagation** multiplies Jacobians layer by layer. Frameworks never build them fully; they compute **vector-Jacobian products** $v^\top J$ (reverse mode), which is cheap when there is one scalar loss and many parameters. Forward mode computes Jacobian-vector products $Jv$, cheap when inputs are few.
- **Change of variables:** densities transform with $|\det J|$, which is central to normalising flows.
- **Stability:** the norms of layer Jacobians determine whether gradients vanish or explode; Lipschitz constraints and spectral normalisation in GANs control them.

**Hessian:** for scalar $f$, the $n \times n$ symmetric matrix $`H_{ij} = \partial^2 f / \partial x_i \partial x_j`$, the Jacobian of the gradient. It describes curvature.

- **Second-order test** at a point where $\nabla f = 0$: $H$ positive definite means local minimum, negative definite means local maximum, mixed-sign eigenvalues mean a **saddle point** (see 1.63 and 11.24).
- The ratio of largest to smallest eigenvalue is the **condition number**, which governs gradient descent's speed (see 11.33). The largest eigenvalue measures **sharpness** (see 11.26) and caps the stable learning rate at about $2/\lambda_{\max}$.
- **Newton's method** uses $\theta \leftarrow \theta - H^{-1}\nabla f$ (see 11.35). For a model with $n$ parameters the Hessian has $n^2$ entries, which is impossible for billions of parameters, so practice uses **Hessian-vector products** (computable at about twice the cost of a gradient), diagonal or Kronecker approximations (K-FAC, Shampoo), or quasi-Newton methods (L-BFGS).
- For a negative log-likelihood, the Hessian at the optimum is the **observed Fisher information**; its inverse approximates the covariance of the parameter estimates, giving standard errors.

**Worked example:** $f(x, y) = x^2 + 3xy + y^2$. Gradient $(2x + 3y,\ 3x + 2y)$, which is zero at the origin. The Hessian is

```math
H = \begin{pmatrix} 2 & 3 \\ 3 & 2 \end{pmatrix}
```

with eigenvalues 5 and $-1$, so the origin is a saddle point.

```python
import torch
from torch.autograd.functional import hessian, jacobian

f = lambda v: v[0]**2 + 3*v[0]*v[1] + v[1]**2
x = torch.tensor([1.0, 2.0])
print(jacobian(f, x), hessian(f, x))   # gradient (8, 7); Hessian [[2, 3], [3, 2]]
```

**What interviewers look for:** shapes and definitions of all three, how autodiff uses vector-Jacobian products instead of full Jacobians, the Hessian's role in classifying stationary points and conditioning, and why full Hessians are impractical for large models.

### 1.68 What is a Taylor expansion, and where is it used in machine learning?

**A Taylor expansion approximates a smooth function near a point by a polynomial built from its derivatives at that point.** Near $a$,

$$
f(x) = f(a) + f'(a)(x - a) + \frac{f''(a)}{2!}(x - a)^2 + \cdots + \frac{f^{(n)}(a)}{n!}(x - a)^n + R_n(x)
$$

The remainder $R_n$ shrinks like $(x - a)^{n+1}$, so the approximation is good when $x$ is close to $a$. With $a = 0$ it is called a Maclaurin series.

**Multivariable form** (second order), with gradient $g$ and Hessian $H$ at $x$ (see 1.67):

$$
f(x + h) \approx f(x) + g^\top h + \tfrac{1}{2} h^\top H h
$$

**Series worth knowing**

- $e^x = 1 + x + x^2/2! + x^3/3! + \cdots$
- $\ln(1 + x) = x - x^2/2 + x^3/3 - \cdots$ for $|x| \lt 1$, which is why small log returns are close to percentage returns.
- $\sin x \approx x$ and $\cos x \approx 1 - x^2/2$ for small $x$.
- $\sqrt{1 + x} \approx 1 + x/2$.

**Where it appears in ML**

- **Gradient descent:** the first-order expansion says a small step along $-\nabla f$ reduces $f$ by about $\eta\Vert\nabla f\Vert^2$. The second-order term explains why a step that is too large can increase the loss: the step must satisfy $\eta \lt 2/\lambda_{\max}$ (see 11.22 and 11.33).
- **Newton's method:** minimise the quadratic model exactly, giving the step $h = -H^{-1}g$ (see 11.35 and 1.82).
- **Gradient boosting (XGBoost, LightGBM):** each tree is fitted to a second-order Taylor expansion of the loss in terms of the current predictions, using the gradients $g_i$ and Hessians $h_i$ of each example. The optimal leaf value is $`-\sum g_i / (\sum h_i + \lambda)`$.
- **The delta method** (see 1.49): a first-order expansion gives the variance of a function of an estimator, $\mathrm{Var}(f(\hat\theta)) \approx f'(\theta)^2 \mathrm{Var}(\hat\theta)$.
- **Laplace approximation:** a second-order expansion of the log posterior around its mode gives a Gaussian approximation to the posterior.
- **Itô's lemma** is a second-order Taylor expansion with an extra term, because $(dW)^2 = dt$ for Brownian motion (see 1.75).
- **Numerical methods:** finite-difference formulas and their error orders come from Taylor expansions (see 1.85 and 1.88).
- **Activation approximations:** the tanh-based formula for GELU, and the reasoning that neural networks behave linearly near initialisation (the neural tangent kernel).

**Worked example:** approximate $\sqrt{1.1}$. With $f(x) = \sqrt{x}$ around $a = 1$: $f(1) = 1$, $f'(1) = 1/2$, $f''(1) = -1/4$. Then $\sqrt{1.1} \approx 1 + 0.05 - 0.00125 = 1.04875$, against the true value 1.048809.

**Limits:** the expansion is local. It can be poor far from $a$, and some smooth functions (such as $e^{-1/x^2}$ at 0) are not equal to their Taylor series.

**What interviewers look for:** the formula including the multivariable quadratic form, and concrete uses: justifying gradient descent and step-size limits, Newton's method, second-order boosting and the delta method.

### 1.69 What are ordinary and partial differential equations, and how are they solved?

**A differential equation relates a function to its derivatives.** An **ordinary differential equation (ODE)** has one independent variable, usually time. A **partial differential equation (PDE)** has several, such as space and time, and involves partial derivatives.

**ODEs**

- Example: exponential growth or decay $\frac{dy}{dt} = ky$, with solution $y(t) = y_0 e^{kt}$. The logistic equation $\frac{dy}{dt} = ry(1 - y/K)$ models growth that saturates.
- The **order** is the highest derivative. A higher-order ODE can be rewritten as a first-order system $\dot{x} = f(x, t)$, which is the form solvers expect.
- An **initial value problem** gives the state at $t = 0$; a **boundary value problem** fixes conditions at both ends.
- Linear systems $\dot{x} = Ax$ are solved with eigenvalues (see 1.30): the solution decays when all eigenvalues have negative real parts.

**PDEs**

- **Heat (diffusion) equation:** $`u_t = \alpha u_{xx}`$. Heat spreads and smooths out. Diffusion models in generative AI borrow the same idea.
- **Wave equation:** $`u_{tt} = c^2 u_{xx}`$.
- **Laplace and Poisson equations:** $\nabla^2 u = f$, describing steady states such as electrostatics or pressure.
- **Black-Scholes:** a PDE for option prices, derived with Itô's lemma (see 1.75).
- PDEs need **initial and boundary conditions**, and the type (elliptic, parabolic, hyperbolic) determines which methods work.

**How they are solved**

- **Analytically:** separation of variables, integrating factors, Fourier and Laplace transforms. Possible only for simple, usually linear equations.
- **Numerical ODE solvers:** **Euler's method** $`y_{n+1} = y_n + h f(y_n, t_n)`$ is first-order accurate and can be unstable. **Runge-Kutta** methods (RK4, adaptive RK45) are the workhorses. **Implicit methods** (backward Euler, BDF) are needed for **stiff** systems, where processes on very different time scales would force explicit methods to take tiny steps (see 1.91).
- **Numerical PDE solvers:** **finite differences** replace derivatives with differences on a grid (see 1.88); **finite elements** handle complex geometry using a mesh and a weak formulation (see 1.89); finite volumes conserve quantities such as mass; spectral methods use Fourier bases.
- **Learned solvers:** physics-informed neural networks (PINNs) put the PDE residual into the loss, and neural operators (FNO, DeepONet) learn the map from inputs to solutions. See 13.100 for when these beat classical solvers.

```python
from scipy.integrate import solve_ivp

sol = solve_ivp(lambda t, y: 0.5 * y * (1 - y / 10), t_span=(0, 20), y0=[0.5])
print(sol.y[0, -1])          # logistic growth approaching K = 10
```

**Where they appear in ML:** neural ODEs treat a ResNet as Euler steps of $\dot{h} = f(h, t)$; gradient descent with a small step approximates the gradient-flow ODE $\dot\theta = -\nabla L(\theta)$; diffusion and score-based models are defined by stochastic differential equations and solved with ODE or SDE samplers (see 1.75); and scientific ML fits PDE-based physical models.

**What interviewers look for:** the ODE versus PDE distinction with standard examples, the role of initial and boundary conditions, the main numerical families (Runge-Kutta, implicit methods for stiff problems, finite differences and finite elements), and the links to neural ODEs, diffusion models and PINNs.

### 1.70 What is a stochastic process, and what is a random walk?

**A stochastic process is a collection of random variables indexed by time, $\lbrace X_t\rbrace$, and a random walk is the simplest one: a running sum of independent random steps.** It is the discrete-time ancestor of Brownian motion and the standard model for "today's value plus noise".

**Ways to classify a stochastic process**

- **Time:** discrete ($`t = 0, 1, 2, \ldots`$) or continuous ($`t \ge 0`$).
- **State space:** discrete (counts, states of a chain) or continuous (prices, positions).
- **Dependence structure:** independent increments (random walk, Brownian motion, Poisson process), the Markov property (1.71), or the martingale property (1.73).
- **Stationarity:** whether the joint distribution is unchanged by shifting time (see 1.33).

**The simple random walk**

$$
S_n = S_0 + \sum_{i=1}^{n} \xi_i, \qquad \xi_i \in \lbrace +1, -1\rbrace  \text{ with probability } \tfrac{1}{2} \text{ each}
$$

**Key properties**

- **Mean and variance:** $`E[S_n] = S_0`$ and $\mathrm{Var}(S_n) = n$, so the typical distance from the start grows like $\sqrt{n}$, not $n$.
- **Independent, stationary increments:** $`S_{n+m} - S_n`$ depends only on $m$ and is independent of the past.
- **Markov and martingale:** the next value depends only on the current one, and the expected next value equals the current one.
- **Recurrence:** a symmetric walk in one or two dimensions returns to its start with probability 1; in three or more dimensions it may wander off for ever (Pólya's theorem).
- **Gambler's ruin:** starting at $k$ with absorbing barriers at 0 and $N$, a fair walk hits $N$ first with probability $k/N$.
- **Scaling limit:** shrinking steps by $1/\sqrt{n}$ and speeding up time gives Brownian motion (Donsker's theorem, the functional version of the CLT in 1.27).

```python
import numpy as np

rng = np.random.default_rng(0)
steps = rng.choice([-1, 1], size=(10_000, 1_000))   # 10k walks, 1,000 steps each
paths = steps.cumsum(axis=1)
print(paths[:, -1].mean(), paths[:, -1].std())       # about 0 and sqrt(1000) = 31.6
```

**Where it appears**

- **Finance:** the random-walk hypothesis for log prices; the null model that a trading signal must beat.
- **Forecasting:** the naive forecast "tomorrow equals today" is optimal for a random walk, which is why it is a hard baseline (see 32.25 on unit roots).
- **ML and graphs:** random walks on graphs power PageRank, DeepWalk and node2vec embeddings, and random-walk Metropolis is a basic MCMC sampler (1.59).

**What interviewers look for:** the definition as an indexed family of random variables, the $\sqrt{n}$ growth of a random walk, its Markov and martingale properties, and a practical link such as the naive forecast baseline or graph embeddings.

### 1.71 What is a Markov chain, and what is a stationary distribution?

**A Markov chain is a stochastic process whose next state depends only on the current state, not on how it got there; a stationary distribution is a distribution over states that the chain leaves unchanged.** Under mild conditions the chain converges to it from any starting point.

**The Markov property**

$$
P(X_{t+1} = j \mid X_t = i, X_{t-1}, \ldots, X_0) = P(X_{t+1} = j \mid X_t = i) = P_{ij}
$$

The transition matrix $P$ has non-negative entries and rows that sum to 1. The distribution after $n$ steps is $\pi_0 P^n$ (a row vector times a matrix power), which follows directly from conditional probability (1.53).

**Stationary distribution**

$$
\pi P = \pi, \qquad \sum_i \pi_i = 1
$$

So $\pi$ is a left eigenvector of $P$ with eigenvalue 1 (see 1.30).

**When does the chain converge to a unique $\pi$?**

- **Irreducible:** every state can reach every other state.
- **Aperiodic:** the chain does not cycle with a fixed period.
- **Positive recurrent:** automatic for a finite irreducible chain.
- If all three hold (an ergodic chain), $\pi_0 P^n \to \pi$ for any $\pi_0$, and time averages along one path converge to averages under $\pi$ (an ergodic law of large numbers, 1.55).
- **Speed of convergence** is governed by the second-largest eigenvalue modulus of $P$: the spectral gap.

**Detailed balance:** if $`\pi_i P_{ij} = \pi_j P_{ji}`$ for all pairs, then $\pi$ is stationary and the chain is reversible. This is the condition MCMC methods such as Metropolis-Hastings are built to satisfy, so that their stationary distribution is the target posterior (1.59).

**Worked example:** a two-state weather chain with $P(\text{sun} \to \text{rain}) = 0.1$ and $P(\text{rain} \to \text{sun}) = 0.5$. Balance of flows gives $`0.1\,\pi_{\text{sun}} = 0.5\,\pi_{\text{rain}}`$, so $\pi = (5/6, 1/6)$.

```python
import numpy as np

P = np.array([[0.9, 0.1],
              [0.5, 0.5]])
vals, vecs = np.linalg.eig(P.T)               # left eigenvectors of P
pi = np.real(vecs[:, np.isclose(vals, 1)]).ravel()
print(pi / pi.sum())                           # [0.833, 0.167]
```

**Where it appears in ML and data work**

- **MCMC** for Bayesian inference (1.59).
- **PageRank:** the stationary distribution of a random surfer on the web graph.
- **Hidden Markov models** for sequence labelling (14.32) and **Markov decision processes** in reinforcement learning (16.3).
- **Customer journeys and churn:** transition matrices between lifecycle states, attribution models, and credit-rating migration matrices.
- **n-gram language models** are Markov chains over tokens.

**What interviewers look for:** the memoryless property, $\pi P = \pi$ as an eigenvector problem, the conditions for convergence (irreducible and aperiodic), detailed balance as the link to MCMC, and a concrete application.

### 1.72 What is a Poisson process?

**A Poisson process is the standard model for events that occur randomly and independently in continuous time at a constant average rate $\lambda$.** Counts in any interval are Poisson-distributed, and the gaps between events are exponential.

**Definition** (a counting process $N(t)$ with):

- $N(0) = 0$.
- **Independent increments:** counts in non-overlapping intervals are independent.
- **Stationary increments:** the count in an interval depends only on its length.
- **No simultaneous events:** in a tiny interval $h$, $P(\text{one event}) \approx \lambda h$ and $P(\text{two or more}) = o(h)$.

**Consequences**

$$
P(N(t) = k) = \frac{(\lambda t)^k e^{-\lambda t}}{k!}
$$

- **Counts:** $N(t) \sim \mathrm{Poisson}(\lambda t)$, so mean and variance are both $\lambda t$ (see 1.11).
- **Inter-arrival times** are independent $\mathrm{Exponential}(\lambda)$ with mean $1/\lambda$ (see 1.4), and the process is memoryless.
- **Superposition:** merging independent Poisson processes with rates $`\lambda_1, \lambda_2`$ gives a Poisson process with rate $`\lambda_1 + \lambda_2`$.
- **Thinning:** keeping each event independently with probability $p$ gives a Poisson process with rate $p\lambda$.
- **Conditional uniformity:** given $n$ events in $[0, T]$, their times are distributed like $n$ sorted uniform points.

**Extensions**

- **Non-homogeneous:** a time-varying rate $\lambda(t)$, for daily and weekly seasonality in traffic.
- **Compound Poisson:** each event carries a random size (insurance claims, order values, jumps in jump-diffusion price models).
- **Cox and Hawkes processes:** the rate itself is random, or events excite further events (trade clustering, viral cascades, retweets).

**Worked example:** a service receives on average 120 requests per minute. The probability of a 1-second gap with no request is $e^{-2} \approx 0.135$, and the number in a 10-second window has mean and variance 20.

```python
import numpy as np

rng = np.random.default_rng(0)
lam, T = 2.0, 1_000.0                                  # events per second, horizon
gaps = rng.exponential(1 / lam, size=int(lam * T * 1.2))
times = np.cumsum(gaps)
times = times[times < T]
counts = np.histogram(times, bins=np.arange(0, T + 1, 10))[0]
print(counts.mean(), counts.var())                     # both about 20
```

**Checking the assumption in data:** if the variance of counts is much larger than the mean (overdispersion), the rate is not constant or events cluster; use a negative binomial or a Hawkes process instead.

**What interviewers look for:** the link between Poisson counts and exponential gaps, independence and stationarity of increments, superposition and thinning, and knowing when real data breaks the assumptions.

### 1.73 What is a martingale, and why does it matter?

**A martingale is a stochastic process whose expected next value, given everything known so far, equals its current value: a mathematical model of a fair game.** It is the central object in derivative pricing and a powerful tool in probability proofs.

**Definition:** $M_t$ is a martingale with respect to the information available up to time $t$ (the filtration $`\mathcal{F}_t`$) if $E|M_t| \lt \infty$ and

$$
E[M_{t+1} \mid \mathcal{F}_t] = M_t
$$

- **Submartingale:** $`E[M_{t+1} \mid \mathcal{F}_t] \ge M_t`$ (a favourable game).
- **Supermartingale:** $`E[M_{t+1} \mid \mathcal{F}_t] \le M_t`$ (an unfavourable game, such as a casino from the player's side).

**Examples**

- A symmetric random walk (1.70) and Brownian motion $W_t$ (1.74).
- $W_t^2 - t$ and $\exp(\sigma W_t - \tfrac{1}{2}\sigma^2 t)$.
- **Doob martingale:** $E[X \mid \mathcal{F}_t]$ for any fixed random variable $X$, a sequence of improving forecasts. A well-calibrated forecast of a fixed future outcome should itself behave like a martingale: its expected revision is zero.
- **Likelihood ratios** under the null hypothesis, the basis of sequential testing.

**Key results**

- **Constant expectation:** $`E[M_t] = E[M_0]`$ for all $t$.
- **Optional stopping theorem:** under conditions such as a bounded stopping time, $`E[M_\tau] = E[M_0]`$. No betting strategy or stopping rule can turn a fair game into a profitable one; the "doubling" strategy only seems to work because it needs unbounded capital.
- **Martingale convergence theorem:** a martingale with bounded expectation converges almost surely.
- **Concentration (Azuma-Hoeffding):** martingales with bounded differences concentrate around their mean, used in learning-theory bounds.

**Worked example (gambler's ruin):** a fair walk starts at $k$ and stops at 0 or $N$. Optional stopping gives $k = N \cdot P(\text{hit } N)$, so $P(\text{hit } N) = k/N$ without solving any recurrence.

**Why it matters**

- **Asset pricing:** in a market without arbitrage, discounted prices are martingales under the risk-neutral measure, so an option price is the discounted expected payoff under that measure (the fundamental theorem of asset pricing).
- **Efficient markets:** the weak-form efficient-market hypothesis says price changes are unpredictable from past prices, which is martingale-like behaviour.
- **Always-valid A/B tests:** mixture sequential probability ratio tests and e-values use martingales so that experimenters can peek at results continuously without inflating the false positive rate (contrast with the peeking problem in 1.45).
- **Stochastic calculus:** Itô integrals are martingales (1.75), and stochastic gradient noise is a martingale difference sequence in convergence proofs for SGD.

**What interviewers look for:** the conditional-expectation definition, the "fair game" intuition, the optional stopping theorem and why no strategy beats a fair game, and at least one application such as risk-neutral pricing or sequential testing.

### 1.74 What is Brownian motion, and what are its key properties?

**Brownian motion (the Wiener process) $W_t$ is the continuous-time limit of a random walk: a continuous path with independent, normally distributed increments whose variance grows linearly with time.** It is the basic source of noise in continuous-time finance, physics and diffusion models.

**Definition**

- $W_0 = 0$.
- **Independent increments:** $`W_t - W_s`$ is independent of the path up to time $s$.
- **Gaussian increments:** $`W_t - W_s \sim \mathcal{N}(0, t - s)`$ for $s \lt t$.
- **Continuous paths** with probability 1.

**Key properties**

- **Moments:** $E[W_t] = 0$, $\mathrm{Var}(W_t) = t$, $`\mathrm{Cov}(W_s, W_t) = \min(s, t)`$.
- **Martingale:** $W_t$, $W_t^2 - t$ and $\exp(\sigma W_t - \tfrac{1}{2}\sigma^2 t)$ are all martingales (1.73). It is also Markov.
- **Rough paths:** continuous everywhere but differentiable nowhere, with infinite total variation on any interval. This is why ordinary calculus fails and Itô calculus is needed (1.75).
- **Quadratic variation:** summed squared increments over $[0, t]$ converge to $t$, informally $(dW_t)^2 = dt$.
- **Scaling and symmetry:** $c^{-1/2} W_{ct}$ and $-W_t$ are also Brownian motions; the path is self-similar (a random fractal).
- **Reflection principle:** $`P(\max_{s \le t} W_s \ge a) = 2 P(W_t \ge a)`$, used to price barrier options.

**Geometric Brownian motion (GBM)**, the Black-Scholes model for stock prices:

$$
dS_t = \mu S_t \thinspace dt + \sigma S_t \thinspace dW_t, \qquad S_t = S_0 \exp\left( \left(\mu - \tfrac{1}{2}\sigma^2\right) t + \sigma W_t \right)
$$

Prices stay positive, log returns are normal, and prices are lognormal (see 1.8). The $-\tfrac{1}{2}\sigma^2$ term comes from Itô's lemma.

```python
import numpy as np

rng = np.random.default_rng(0)
S0, mu, sigma, T, n, paths = 100.0, 0.05, 0.2, 1.0, 252, 10_000
dt = T / n
dW = rng.normal(0.0, np.sqrt(dt), size=(paths, n))
logS = np.log(S0) + np.cumsum((mu - 0.5 * sigma**2) * dt + sigma * dW, axis=1)
S_T = np.exp(logS[:, -1])
print(S_T.mean(), S0 * np.exp(mu * T))      # both about 105.1
```

**Where it appears**

- **Quant finance:** Black-Scholes, GBM price simulation, and Monte Carlo pricing of path-dependent options (1.87).
- **Diffusion models:** the forward noising process is an SDE driven by Brownian motion, and sampling solves the reverse-time SDE (13.93).
- **Langevin dynamics and SGD:** stochastic gradient Langevin dynamics adds Brownian noise to gradient steps to sample from a posterior; SGD noise is often analysed as a diffusion.
- **Gaussian processes:** Brownian motion is a Gaussian process with kernel $\min(s, t)$.

**Limitations as a market model:** real returns have fat tails, volatility clustering and jumps (see 1.47), so practitioners extend GBM with stochastic volatility (Heston), jumps (Merton) or GARCH-type dynamics.

**What interviewers look for:** the four defining properties, $\mathrm{Var}(W_t) = t$, nowhere-differentiable paths and quadratic variation, GBM and its lognormal solution, and an awareness of where the model breaks down.

### 1.75 What is Itô's lemma, and what are stochastic differential equations?

**A stochastic differential equation (SDE) describes a quantity driven by a deterministic drift plus random Brownian shocks, and Itô's lemma is the chain rule for functions of such processes, with an extra second-order term because Brownian motion is so rough.** Together they form stochastic calculus.

**An Itô process (SDE)**

$$
dX_t = \mu(X_t, t)\thinspace dt + \sigma(X_t, t)\thinspace dW_t
$$

- $\mu$ is the **drift** (expected change per unit time) and $\sigma$ the **diffusion** or volatility coefficient.
- It is shorthand for the integral equation $`X_t = X_0 + \int_0^t \mu \, ds + \int_0^t \sigma \, dW_s`$.
- The **Itô integral** evaluates the integrand at the left end of each interval, so it does not look into the future; this makes it a martingale with zero mean.
- **Itô isometry:** $`E\left[\left(\int_0^t f \, dW\right)^2\right] = E\left[\int_0^t f^2 \, ds\right]`$.

**Itô's lemma:** for a smooth function $f(X_t, t)$,

$$
df = \left( \frac{\partial f}{\partial t} + \mu \frac{\partial f}{\partial x} + \frac{1}{2} \sigma^2 \frac{\partial^2 f}{\partial x^2} \right) dt + \sigma \frac{\partial f}{\partial x} \thinspace dW_t
$$

**Why the extra term:** a second-order Taylor expansion (1.68) normally drops $(dX)^2$, but for Brownian motion $(dW_t)^2 = dt$ is first order, so the curvature term survives. The multiplication rules are $dt \cdot dt = 0$, $dt \cdot dW = 0$ and $dW \cdot dW = dt$.

**Worked example (solving GBM):** with $dS = \mu S \thinspace dt + \sigma S \thinspace dW$ and $f = \ln S$, we have $f_S = 1/S$ and $f_{SS} = -1/S^2$, so

$$
d(\ln S_t) = \left( \mu - \tfrac{1}{2}\sigma^2 \right) dt + \sigma \thinspace dW_t
$$

The $-\tfrac{1}{2}\sigma^2$ correction is why the median growth rate of a volatile asset is below its mean growth rate (volatility drag).

**Solving SDEs in practice**

- **Closed form** for linear SDEs such as GBM and Ornstein-Uhlenbeck (1.76).
- **Euler-Maruyama simulation:** $`X_{t+\Delta t} = X_t + \mu \Delta t + \sigma \sqrt{\Delta t}\, Z`$ with $Z \sim \mathcal{N}(0, 1)$; Milstein's scheme adds a correction term for higher accuracy.
- **Fokker-Planck equation:** the probability density of $X_t$ satisfies a PDE (1.69), and the Feynman-Kac formula links expectations of SDEs to PDE solutions, which is how Black-Scholes becomes a PDE.

**Itô versus Stratonovich:** the Stratonovich integral evaluates at the midpoint and obeys the ordinary chain rule; it is common in physics, while Itô is standard in finance because it does not anticipate the future.

**Where it appears**

- **Option pricing:** applying Itô's lemma to the option value and hedging away $dW$ gives the Black-Scholes PDE.
- **Diffusion models:** score-based generative models define a forward SDE that turns data into noise and learn the score $`\nabla_x \log p_t(x)`$ to run the reverse-time SDE or the equivalent probability-flow ODE (13.93, 13.94).
- **Stochastic optimisation and sampling:** Langevin dynamics and continuous-time analyses of SGD and Adam.

**What interviewers look for:** the drift-plus-diffusion form, the $\tfrac{1}{2}\sigma^2 f''$ term and why it appears ($`(dW)^2 = dt`$), the GBM derivation, Euler-Maruyama for simulation, and links to Black-Scholes or diffusion models.

### 1.76 What are mean-reversion models such as the Ornstein-Uhlenbeck process?

**A mean-reverting process is pulled back towards a long-run level, so deviations fade over time; the Ornstein-Uhlenbeck (OU) process is the canonical continuous-time version.** It is the opposite of a random walk, whose shocks are permanent.

**The OU process**

$$
dX_t = \theta (\mu - X_t)\thinspace dt + \sigma \thinspace dW_t
$$

- $\mu$: long-run mean. $\theta \gt 0$: speed of reversion. $\sigma$: volatility of shocks.
- **Half-life** of a deviation: $\ln 2 / \theta$.
- **Solution** (via Itô's lemma on $e^{\theta t} X_t$, see 1.75): $X_t$ is Gaussian with mean $\mu + (X_0 - \mu)e^{-\theta t}$ and variance $\frac{\sigma^2}{2\theta}\left(1 - e^{-2\theta t}\right)$.
- **Stationary distribution:** $\mathcal{N}\left(\mu, \frac{\sigma^2}{2\theta}\right)$, so unlike Brownian motion its variance does not grow for ever.
- It is Gaussian and Markov, the continuous-time analogue of an AR(1) model.

**Link to AR(1):** sampling the OU process at interval $\Delta t$ gives $`X_{t+1} = c + \phi X_t + \varepsilon_t`$ with $\phi = e^{-\theta \Delta t}$. Mean reversion means $|\phi| \lt 1$; $\phi = 1$ is a random walk (unit root). So $\theta$ can be estimated by regressing $X_{t+1}$ on $X_t$, and the half-life is $-\ln 2 / \ln \phi$ periods.

**Related models**

- **Vasicek model** for interest rates is an OU process; it allows negative rates.
- **Cox-Ingersoll-Ross (CIR):** $dr = \theta(\mu - r)\thinspace dt + \sigma \sqrt{r}\thinspace dW$ keeps rates non-negative.
- **Heston model:** volatility itself follows a CIR process.

```python
import numpy as np

rng = np.random.default_rng(0)
theta, mu, sigma, dt, n = 2.0, 1.0, 0.3, 1 / 252, 5_000
x = np.empty(n)
x[0] = 2.0
for t in range(1, n):                                   # Euler-Maruyama
    x[t] = x[t-1] + theta * (mu - x[t-1]) * dt + sigma * np.sqrt(dt) * rng.normal()

phi = np.polyfit(x[:-1], x[1:], 1)[0]                   # AR(1) slope
print(-np.log(phi) / dt, np.log(2) / theta * 252)       # theta estimate, half-life in days
```

**Uses**

- **Pairs and statistical-arbitrage trading:** model the spread between two cointegrated assets as OU; trade when the z-score of the spread is large and size positions by the half-life.
- **Interest rates, commodity prices, volatility** and other quantities with a natural equilibrium.
- **ML:** the forward process of variance-preserving diffusion models is an OU process (13.93); OU noise is used for exploration in continuous-control RL (DDPG).

**Testing for mean reversion:** an augmented Dickey-Fuller test (null: unit root) or KPSS (null: stationary), see 32.25; the Engle-Granger or Johansen test for cointegrated pairs.

**Pitfalls**

- **Parameter instability:** the long-run mean and speed drift over time; a regime change can make a "reverting" spread trend.
- **Estimation bias:** OLS estimates of $\phi$ are biased downwards in small samples, so mean reversion looks stronger than it is.
- **Overfitting pair selection:** testing thousands of pairs finds spurious cointegration (the multiple testing problem in 1.46).

**What interviewers look for:** the OU SDE and the role of each parameter, half-life, the bounded stationary variance compared with Brownian motion, the AR(1) link, and a practical use such as pairs trading with its pitfalls.

### 1.77 What is convex optimisation, and why does convexity matter?

**Convex optimisation is minimising a convex function over a convex set, and it matters because every local minimum is a global minimum, so efficient algorithms reliably find the best answer and can certify it.** It is the dividing line between problems that are "solved" and problems that are hard in general.

**Definitions**

- **Convex set:** the line segment between any two points of the set stays inside it.
- **Convex function:**

$$
f(\lambda x + (1 - \lambda) y) \le \lambda f(x) + (1 - \lambda) f(y), \qquad \lambda \in [0, 1]
$$

- Equivalent tests: the function lies above its tangent lines, $f(y) \ge f(x) + \nabla f(x)^\top (y - x)$; for twice-differentiable $f$, the Hessian is positive semi-definite everywhere (1.67, 1.63).
- **Strictly or strongly convex** functions have a unique minimiser; strong convexity also gives fast, linear convergence of gradient descent (11.33).

**Standard form**

$$
\min_x f_0(x) \quad \text{subject to} \quad f_i(x) \le 0, \quad Ax = b
$$

with $`f_0, f_i`$ convex and equality constraints affine.

**Why convexity matters**

- **Local is global:** no spurious local minima or saddle points to get stuck in (compare 11.14 and 11.24).
- **Optimality conditions are sufficient:** $\nabla f(x) = 0$, or the KKT conditions with constraints (1.79), certify the optimum.
- **Strong duality** usually holds, giving lower bounds and certificates of optimality (1.81).
- **Efficient solvers:** interior-point methods solve LPs, QPs and SOCPs with millions of variables in polynomial time.
- **Predictability:** results do not depend on initialisation or random seeds.

**Problem hierarchy:** linear programs (LP) inside quadratic programs (QP), inside second-order cone programs (SOCP), inside semidefinite programs (SDP).

**Convex problems in ML and data work**

- Least squares, ridge and lasso regression; logistic regression; support vector machines (9.15).
- Markowitz portfolio optimisation (a QP), optimal transport, many scheduling and allocation LPs.
- Neural network training is **non-convex**, but convex analysis still drives the theory and many subproblems.

**Recognising convexity:** build from known convex functions with rules that preserve it: non-negative weighted sums, composition with affine maps, pointwise maximum. Disciplined convex programming tools such as CVXPY check these rules automatically.

```python
import cvxpy as cp
import numpy as np

rng = np.random.default_rng(0)
mu = rng.normal(0.08, 0.03, 5)
A = rng.normal(size=(5, 5))
Sigma = A @ A.T / 5 + 0.01 * np.eye(5)          # positive definite covariance

w = cp.Variable(5)
risk = cp.quad_form(w, Sigma)
prob = cp.Problem(cp.Minimize(risk), [mu @ w >= 0.08, cp.sum(w) == 1, w >= 0])
prob.solve()
print(w.value.round(3), prob.status)            # global optimum, certified
```

**What interviewers look for:** the definitions of convex sets and functions, the Hessian test, "local equals global" as the key consequence, examples of convex ML problems, and a clear statement that deep learning is non-convex.

### 1.78 What are Lagrange multipliers, and how do they solve equality-constrained problems?

**Lagrange multipliers turn a constrained optimisation problem into an unconstrained one by adding each constraint to the objective with a weight, the multiplier; at the optimum the gradient of the objective is a combination of the constraint gradients.** Each multiplier also measures how much the optimal value would change if its constraint were relaxed.

**The problem and the Lagrangian**

$$
\min_x f(x) \quad \text{subject to} \quad g_i(x) = 0, \quad i = 1, \ldots, m
$$

$$
\mathcal{L}(x, \lambda) = f(x) + \sum_{i=1}^{m} \lambda_i g_i(x)
$$

**Necessary conditions:** set all partial derivatives to zero.

$$
\nabla_x \mathcal{L} = \nabla f(x) + \sum_i \lambda_i \nabla g_i(x) = 0, \qquad g_i(x) = 0
$$

This gives $n + m$ equations for $n + m$ unknowns. It requires the constraint gradients to be linearly independent at the solution (a regularity condition).

**Geometric intuition:** move along the constraint surface. If the gradient of $f$ had any component along the surface, you could move that way and decrease $f$. So at the optimum $\nabla f$ is perpendicular to the surface, which means it is a combination of the constraint normals $\nabla g_i$. Equivalently, a level curve of $f$ is tangent to the constraint.

**Interpretation of $\lambda$ (shadow price):** if the constraint is $g(x) = c$, then $\lambda^\ast = -\partial f^\ast / \partial c$ with the sign convention above. It is the marginal value of relaxing the constraint by one unit: in economics, the price of one more unit of budget.

**Worked example:** maximise $xy$ subject to $x + y = 10$. With $\mathcal{L} = xy - \lambda(x + y - 10)$: $y = \lambda$, $x = \lambda$, so $x = y = 5$ and $xy = 25$. Here $\lambda = 5$: raising the budget to 11 raises the optimum by about 5 (to 30.25).

**Second-order check:** stationarity does not distinguish minima from maxima or saddle points. Check the Hessian of the Lagrangian restricted to the tangent space of the constraints (the bordered Hessian), or rely on convexity (1.77).

**Where it appears in ML and statistics**

- **PCA:** maximise $w^\top \Sigma w$ subject to $\Vert w\Vert = 1$. The Lagrange condition is $\Sigma w = \lambda w$, so the principal directions are eigenvectors and $\lambda$ is the variance captured (1.30, 9.19).
- **Maximum entropy distributions:** maximising entropy subject to moment constraints yields the exponential family; with a fixed mean and variance, the Gaussian.
- **Portfolio theory:** minimum-variance weights subject to $\sum w_i = 1$ have the closed form $w \propto \Sigma^{-1}\mathbf{1}$.
- **Ridge regression** as a constrained problem: minimising squared error subject to $\Vert\beta\Vert^2 \le t$ is equivalent to the penalised form, with the penalty weight acting as the multiplier.
- **SVMs and the dual:** inequality constraints need the KKT extension (1.79) and lead to the dual problem (1.81).

**What interviewers look for:** writing the Lagrangian and the stationarity conditions, the geometric "gradients are parallel" picture, the shadow-price meaning of $\lambda$, and the PCA derivation as an ML example.

### 1.79 What are the Karush-Kuhn-Tucker (KKT) conditions?

**The KKT conditions generalise Lagrange multipliers to problems with inequality constraints: they are necessary conditions for optimality (under a mild regularity assumption), and for convex problems they are also sufficient.** The key new idea is complementary slackness: a constraint either binds or its multiplier is zero.

**Problem and Lagrangian**

$$
\min_x f(x) \quad \text{subject to} \quad g_i(x) \le 0, \quad h_j(x) = 0
$$

$$
\mathcal{L}(x, \mu, \lambda) = f(x) + \sum_i \mu_i g_i(x) + \sum_j \lambda_j h_j(x)
$$

**The four KKT conditions**

1. **Stationarity:** $`\nabla f(x^\ast) + \sum_i \mu_i \nabla g_i(x^\ast) + \sum_j \lambda_j \nabla h_j(x^\ast) = 0`$.
2. **Primal feasibility:** $g_i(x^\ast) \le 0$ and $h_j(x^\ast) = 0$.
3. **Dual feasibility:** $\mu_i \ge 0$.
4. **Complementary slackness:** $`\mu_i \, g_i(x^\ast) = 0`$ for every $i$.

**Intuition**

- An **inactive** constraint ($`g_i \lt 0`$) does not affect the solution locally, so its multiplier is 0.
- An **active** constraint ($`g_i = 0`$) can push back on the objective, but only in one direction, which is why $\mu_i \ge 0$: the objective's gradient must point "into the wall", not away from it.
- As with Lagrange multipliers, $\mu_i$ is the shadow price of constraint $i$ (1.78).

**When are they necessary and sufficient?**

- **Necessary** at a local optimum when a constraint qualification holds, such as linear independence of active constraint gradients (LICQ) or, for convex problems, **Slater's condition** (a strictly feasible point exists).
- **Sufficient** when the problem is convex (1.77): any point satisfying KKT is a global optimum, and the multipliers solve the dual problem with zero duality gap (1.81).

**Worked example:** minimise $(x - 3)^2$ subject to $x \le 1$. Stationarity: $2(x - 3) + \mu = 0$. If $\mu = 0$, then $x = 3$, which is infeasible. So the constraint binds: $x = 1$ and $\mu = 4 \ge 0$. All four conditions hold, so $x^\ast = 1$. The multiplier says that relaxing the bound to $x \le 1 + \epsilon$ lowers the objective by about $4\epsilon$.

**Where KKT appears in ML**

- **Support vector machines:** complementary slackness says $`\alpha_i \left[ y_i(w^\top x_i + b) - 1 \right] = 0`$. Only points on or inside the margin have $\alpha_i \gt 0$: these are the **support vectors**, which is why the solution is sparse in training points (9.15). The dual form exposes inner products and enables the kernel trick (9.28).
- **Lasso:** the KKT (subgradient) conditions show why coefficients are exactly zero when $|x_j^\top r| \lt \lambda$, giving sparsity.
- **Non-negative and simplex constraints:** non-negative matrix factorisation, portfolio weights and probability vectors.
- **Interior-point solvers** work by solving a smoothed version of the KKT system with Newton's method; checking KKT residuals is how solvers decide they are done.
- **Constrained and fair ML:** constraints on fairness gaps or resource budgets are handled through their multipliers (see 1.80).

**What interviewers look for:** all four conditions stated precisely, complementary slackness and its "active or zero" meaning, when KKT is sufficient (convexity plus Slater), and the support-vector explanation for SVMs.

### 1.80 What are the main approaches to constrained optimisation?

**Constrained optimisation minimises an objective while forcing the solution to satisfy equality or inequality constraints; the main approaches are to eliminate the constraints, fold them into the objective (penalties, barriers, Lagrangians), project back onto the feasible set, or hand the problem to a specialised solver.**

The general problem is

$$
\min_x f(x) \quad \text{subject to} \quad g_i(x) \le 0, \quad h_j(x) = 0
$$

**Main families**

- **Substitution or reparameterisation:** remove the constraint by construction. A probability vector becomes $\mathrm{softmax}(z)$, a positive scale becomes $e^{s}$, a covariance becomes $LL^\top$. This is the most common trick in deep learning because plain unconstrained gradient descent then works.
- **Lagrange multipliers and KKT conditions:** attach a multiplier to each constraint and solve the stationarity and feasibility conditions (see 1.78 and 1.79). This gives exact optimality conditions and the dual problem (see 1.81).
- **Penalty methods:** add $`\mu \sum_i \max(0, g_i(x))^2 + \mu \sum_j h_j(x)^2`$ and increase $\mu$. Simple, but large $\mu$ makes the problem badly conditioned (see 11.33).
- **Augmented Lagrangian (method of multipliers, ADMM):** combines a multiplier with a moderate penalty, so it converges without $\mu \to \infty$. ADMM splits large problems into pieces and is popular for distributed lasso and consensus problems.
- **Barrier or interior-point methods:** add $`-\frac{1}{t}\sum_i \log(-g_i(x))`$, which blows up at the boundary and keeps iterates strictly feasible. Increasing $t$ traces the "central path" to the optimum. This is how modern LP, QP and SOCP solvers work.
- **Projected gradient descent:** take a gradient step, then project onto the feasible set: $`x_{k+1} = \Pi_C(x_k - \eta \nabla f(x_k))`$. Cheap when the projection is cheap (boxes, balls, the simplex), as in adversarial training with an $L_\infty$ budget.
- **Frank-Wolfe (conditional gradient):** replace the projection with a linear minimisation over the feasible set; useful when projection is expensive but linear oracles are cheap.
- **Active-set and sequential quadratic programming (SQP):** solve a sequence of quadratic sub-problems with a linearised constraint set; the workhorse for smooth non-linear constrained problems.

**Choosing a method**

- Convex with standard structure (LP, QP, SOCP, SDP): use a mature solver such as an interior-point method via CVXPY.
- Huge, smooth, simple constraints: projected or reparameterised gradient methods.
- Smooth non-linear, moderate size: SQP or trust-region methods in `scipy.optimize.minimize`.

```python
from scipy.optimize import minimize

f = lambda x: (x[0] - 1) ** 2 + (x[1] - 2) ** 2
cons = [{"type": "ineq", "fun": lambda x: 1 - x[0] - x[1]}]   # x0 + x1 <= 1
res = minimize(f, x0=[0, 0], method="SLSQP", constraints=cons, bounds=[(0, None), (0, None)])
print(res.x)   # about [0, 1]: the constraint is active
```

**ML examples:** SVMs (margin constraints, see the SVM questions in Chapter 9), constrained decoding, fairness constraints, portfolio optimisation with budget and position limits, and trust-region policy optimisation (TRPO) with a KL constraint.

**What interviewers look for:** naming several families with their trade-offs (penalty conditioning, barrier feasibility, projection cost), knowing that reparameterisation is the usual deep learning answer, and linking constraints to Lagrange multipliers and KKT.

### 1.81 What is duality in optimisation, and why is it useful?

**Every constrained optimisation problem (the primal) has a dual problem built from its Lagrangian; the dual gives a lower bound on the primal optimum, and for convex problems that satisfy mild conditions the two optima are equal, which lets you solve whichever is easier and certify how close a solution is to optimal.**

**Construction.** For $\min_x f(x)$ subject to $g_i(x) \le 0$ and $h_j(x) = 0$, form the Lagrangian

$$
L(x, \lambda, \nu) = f(x) + \sum_i \lambda_i g_i(x) + \sum_j \nu_j h_j(x), \quad \lambda_i \ge 0
$$

The **dual function** is $q(\lambda, \nu) = \inf_x L(x, \lambda, \nu)$, and the **dual problem** is $\max_{\lambda \ge 0, \nu} q(\lambda, \nu)$.

**Key facts**

- **Weak duality** always holds: $d^\ast \le p^\ast$. Any feasible dual point gives a lower bound on the primal optimum.
- **The duality gap** $p^\ast - d^\ast$ is zero under **strong duality**, which holds for convex problems satisfying a constraint qualification such as **Slater's condition** (a strictly feasible point exists).
- The dual function is always **concave**, even when the primal is not convex, so the dual is a convex problem.
- At a strongly dual optimum, the **KKT conditions** hold (see 1.79), and complementary slackness tells you which constraints are active.
- **Multipliers are shadow prices:** $\lambda_i^\ast$ is the rate at which the optimal value improves if constraint $i$ is relaxed. In a resource allocation problem it is the marginal value of one more unit of budget or capacity.

**Why it is useful**

- **Easier problem:** the dual can have fewer variables or simpler constraints. The SVM dual depends on the data only through inner products $`x_i^\top x_j`$, which is what makes the **kernel trick** possible, and most $\alpha_i$ are zero (the non-support vectors).
- **Optimality certificates and stopping rules:** the gap between a primal feasible value and a dual feasible value bounds the sub-optimality, so solvers stop when the gap is small.
- **Decomposition:** dual decomposition and ADMM split coupled problems into independent pieces that can run in parallel.
- **Sensitivity analysis:** multipliers quantify the value of relaxing each constraint.
- **Linear programming:** the dual of an LP is another LP; max-flow/min-cut is a famous primal-dual pair.

**Worked example (LP):** $\min c^\top x$ subject to $Ax \ge b$, $x \ge 0$ has dual $\max b^\top y$ subject to $A^\top y \le c$, $y \ge 0$. In a diet problem, $y$ is the implied price per unit of each nutrient.

**Pitfalls:** for non-convex problems there is usually a non-zero gap, so the dual gives only a bound; recovering a primal solution from a dual solution can need extra work when the Lagrangian minimiser is not unique.

**What interviewers look for:** the Lagrangian construction, weak versus strong duality and Slater's condition, the shadow-price interpretation, and the SVM kernel example.

### 1.82 How do you solve general non-linear optimisation problems: Newton, quasi-Newton and derivative-free methods?

**For smooth non-linear problems, use curvature: Newton's method converges fastest near a solution but needs the Hessian; quasi-Newton methods such as BFGS and L-BFGS build a curvature estimate from gradients and are the default for moderate-sized deterministic problems; derivative-free methods handle objectives with no usable gradient.**

**Newton's method** minimises the local quadratic model from the second-order Taylor expansion (see 1.68):

$$
x_{k+1} = x_k - H(x_k)^{-1} \nabla f(x_k)
$$

- Quadratic convergence near a minimum with a positive definite Hessian: the number of correct digits roughly doubles each step.
- Invariant to linear rescaling of the variables, so poor conditioning (see 11.33) hurts it much less than gradient descent.
- Costs: forming the $d \times d$ Hessian (see 1.67) and solving a linear system, $O(d^3)$. Far from the minimum it can step toward saddle points or maxima, so it is combined with a **line search** or **trust region**, and the Hessian is modified to be positive definite.

**Quasi-Newton methods** replace $H^{-1}$ with an approximation updated from the change in gradients, $`y_k = \nabla f_{k+1} - \nabla f_k`$, along the step $`s_k = x_{k+1} - x_k`$, so that the secant condition $`B_{k+1} s_k = y_k`$ holds.

- **BFGS:** dense $d \times d$ approximation, superlinear convergence, robust with a Wolfe line search.
- **L-BFGS:** stores only the last $m$ (5 to 20) pairs $`(s_k, y_k)`$, so memory is $O(md)$. The default for logistic regression, CRFs and other deterministic full-batch problems with many parameters.
- **Gauss-Newton and Levenberg-Marquardt:** for non-linear least squares, approximate the Hessian by $J^\top J$ (Jacobian product), with damping in Levenberg-Marquardt; standard in curve fitting and camera calibration.
- **Conjugate gradient:** uses only gradients and $O(d)$ memory; also used inside Newton-CG to solve the Newton system with Hessian-vector products.

**Derivative-free methods** for black-box, noisy or non-differentiable objectives:

- **Nelder-Mead simplex:** simple, works in low dimensions, no convergence guarantees in general.
- **Powell's method, COBYLA:** direction-set and linear-approximation methods; COBYLA handles constraints.
- **Evolution strategies (CMA-ES), genetic algorithms:** population-based, handle multimodal landscapes.
- **Bayesian optimisation:** for very expensive evaluations such as hyperparameter tuning (see 11.4 and 11.7).

```python
import numpy as np
from scipy.optimize import minimize, rosen, rosen_der

x0 = np.full(10, 1.3)
for m in ["BFGS", "L-BFGS-B", "Nelder-Mead"]:
    jac = rosen_der if m != "Nelder-Mead" else None
    r = minimize(rosen, x0, jac=jac, method=m, options={"maxiter": 20000})
    print(m, r.nit, round(r.fun, 8))
```

**Why deep learning rarely uses them:** mini-batch noise breaks the curvature estimates and line searches, and $d$ is in the billions, so first-order methods such as Adam dominate (see 11.35 for second-order methods in deep learning, such as K-FAC and Shampoo).

**Global versus local:** all these methods find local optima. For non-convex problems use multiple starts, good initialisation or global methods, and accept that a certificate of global optimality is generally unavailable.

**What interviewers look for:** the Newton update and its cost, how quasi-Newton avoids the Hessian, when L-BFGS is the right default, when derivative-free methods are appropriate, and why stochastic deep learning stays first-order.

### 1.83 What is dynamic programming, and how does Bellman's principle of optimality work?

**Dynamic programming (DP) solves a problem by breaking it into overlapping sub-problems, solving each once and reusing the result; it applies when the problem has optimal substructure, which Bellman's principle of optimality states: whatever the first decision, the remaining decisions must be optimal for the state that decision produces.**

**Two required properties**

- **Optimal substructure:** an optimal solution is built from optimal solutions to sub-problems.
- **Overlapping sub-problems:** the same sub-problems recur, so caching them turns exponential recursion into polynomial work. Without overlap, plain divide and conquer is enough.

**The Bellman equation.** For a sequential decision problem with state $s$, action $a$, reward $r(s, a)$ and next state $s'$:

$$
V(s) = \max_a \left[ r(s, a) + \gamma V(s') \right]
$$

The value of a state equals the best immediate reward plus the discounted value of where you land. Policy iteration and value iteration in reinforcement learning solve exactly this equation for a known model (see 16.81).

**Two implementation styles**

- **Top-down (memoisation):** write the natural recursion and cache results.
- **Bottom-up (tabulation):** fill a table in an order where each entry depends only on entries already computed; avoids recursion depth limits and often allows memory savings.

**Worked example: minimum coins to make an amount.** The sub-problem is "fewest coins for amount $v$", with $\mathrm{dp}[v] = 1 + \min_c \mathrm{dp}[v - c]$.

```python
from functools import lru_cache

def min_coins(coins, amount):
    dp = [0] + [float("inf")] * amount          # bottom-up table
    for v in range(1, amount + 1):
        for c in coins:
            if c <= v:
                dp[v] = min(dp[v], dp[v - c] + 1)
    return dp[amount] if dp[amount] != float("inf") else -1

@lru_cache(maxsize=None)                          # top-down version of Fibonacci
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)

print(min_coins((1, 3, 4), 6), fib(80))           # 2 (3+3), 23416728348467685
```

Greedy (take the largest coin first) gives 4+1+1 = 3 coins here, which is why DP is needed when greedy choice does not have the optimal substructure property.

**Where DP shows up in data and ML work**

- **Sequence models:** Viterbi decoding in HMMs and CRFs (see 14.32), the forward-backward algorithm, CTC loss, beam search variants.
- **Sequence alignment and edit distance:** Levenshtein distance, dynamic time warping for time series.
- **Reinforcement learning:** value and policy iteration; temporal-difference learning is a sampled, model-free version of the Bellman update.
- **Operations problems:** knapsack, inventory control, optimal stopping, option pricing on lattices.

**Limitations:** the **curse of dimensionality**: the state space grows exponentially with the number of state variables, so exact DP is only possible for small or structured state spaces; approximate DP and deep RL replace the table with a function approximator.

**What interviewers look for:** stating both properties, writing the recurrence before the code, knowing memoisation versus tabulation, and connecting the Bellman equation to RL and to Viterbi.

### 1.84 How do root-finding methods such as bisection, Newton-Raphson and the secant method work?

**Root finding solves $f(x) = 0$; bisection repeatedly halves a bracketing interval and is slow but guaranteed, Newton-Raphson follows the tangent line and converges quadratically near a simple root but can diverge, and the secant method approximates the derivative from the last two points; production solvers such as Brent's method combine them.**

**Bisection**

- Needs an interval $[a, b]$ with $f(a)f(b) \lt 0$; by the intermediate value theorem a continuous $f$ has a root inside.
- Evaluate the midpoint, keep the half where the sign changes.
- Linear convergence: the error halves each step, so about 3.3 iterations per decimal digit, and $\log_2((b-a)/\varepsilon)$ iterations in total. Never fails for continuous $f$.

**Newton-Raphson** linearises $f$ with a first-order Taylor expansion (see 1.68) and solves the linear model:

$$
x_{k+1} = x_k - \frac{f(x_k)}{f'(x_k)}
$$

- **Quadratic convergence** near a simple root: $`|e_{k+1}| \approx C |e_k|^2`$, so correct digits roughly double each step.
- Fails or misbehaves when $f'(x_k) \approx 0$ (huge jumps), from a poor starting point (oscillation or divergence), and slows to linear convergence at repeated roots.
- **Optimisation link:** minimising $g$ means finding a root of $g'$, which gives Newton's method for optimisation (see 1.82).

**Secant method** replaces $f'(x_k)$ with the slope through the last two iterates:

$$
x_{k+1} = x_k - f(x_k)\frac{x_k - x_{k-1}}{f(x_k) - f(x_{k-1})}
$$

- No derivative needed; superlinear convergence of order about 1.618 (the golden ratio). Per function evaluation it is often faster than Newton.
- Same lack of guarantees as Newton without a bracket.

**Robust hybrids**

- **Brent's method** keeps a bracket for safety and uses secant or inverse quadratic interpolation steps when they make progress, falling back to bisection otherwise. This is the default in `scipy.optimize.brentq`.
- **Systems of equations** $F(x) = 0$: Newton's method uses the Jacobian, $`x_{k+1} = x_k - J^{-1}F(x_k)`$; Broyden's method is the multi-dimensional secant method.

**Worked example:** find $\sqrt{2}$ as the root of $x^2 - 2$. Newton from $x_0 = 1$: 1.5, 1.41667, 1.4142157, 1.41421356 — four steps for full double precision. Bisection on $[1, 2]$ needs about 50 steps for the same accuracy.

```python
from scipy.optimize import brentq, newton

f = lambda x: x**2 - 2
print(brentq(f, 1, 2))                       # bracketed, guaranteed
print(newton(f, x0=1.0, fprime=lambda x: 2 * x))
```

**Practical uses:** implied volatility in option pricing, internal rate of return, quantiles of distributions without closed-form inverse CDFs, solving for the threshold that hits a target precision, and solving implicit time steps in ODE solvers.

**Stopping criteria:** use both $|f(x_k)|$ small and $`|x_{k+1} - x_k|`$ small relative to $|x_k|$, plus a maximum iteration count (see 1.90 and 1.91).

**What interviewers look for:** the three update rules, their convergence orders and failure modes, the bracketing guarantee, and knowing to use a hybrid such as Brent in practice.

### 1.85 How does numerical differentiation work, and what are its pitfalls?

**Numerical differentiation approximates derivatives from function values at nearby points using finite differences; it is simple and works on black-box functions, but it trades truncation error against round-off error, so the step size must be chosen carefully, and it scales badly with the number of inputs — which is why ML uses automatic differentiation instead.**

**Finite difference formulas** come from the Taylor expansion (see 1.68):

- **Forward difference:** $f'(x) \approx \frac{f(x + h) - f(x)}{h}$, truncation error $O(h)$.
- **Central difference:** $f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}$, truncation error $O(h^2)$, because the even-order terms cancel.
- **Second derivative:** $f''(x) \approx \frac{f(x + h) - 2f(x) + f(x - h)}{h^2}$.

**The step-size trade-off.** Total error is roughly truncation plus round-off:

$$
E(h) \approx C h^p + \frac{\varepsilon_{\text{mach}} |f(x)|}{h}
$$

- Too large $h$: truncation error dominates.
- Too small $h$: subtracting two nearly equal numbers loses significant digits (catastrophic cancellation, see 1.90), and the error grows like $1/h$.
- With double precision ($`\varepsilon \approx 10^{-16}`$), the best $h$ is about $10^{-8}$ for forward differences (giving about 8 correct digits) and about $10^{-5}$ for central differences (about 10 to 11 digits). Scale $h$ with $|x|$.

**Other pitfalls**

- **Cost:** a gradient of $f: \mathbb{R}^d \to \mathbb{R}$ needs $d + 1$ or $2d$ evaluations, impossible for a network with millions of parameters.
- **Noisy or non-smooth functions:** differences amplify noise; at kinks (ReLU at 0) the estimate is meaningless.
- **Higher derivatives** amplify errors further.

**Improvements**

- **Richardson extrapolation:** combine estimates at $h$ and $h/2$ to cancel the leading error term.
- **Complex-step derivative:** $f'(x) \approx \mathrm{Im}(f(x + ih))/h$ has no subtraction, so $h = 10^{-20}$ works and gives machine-precision results for analytic real functions.

**Automatic differentiation (autodiff) versus numerical differentiation**

- Autodiff applies the chain rule to the elementary operations of the program, giving derivatives **exact to floating-point precision**, not approximations.
- **Reverse mode** (backpropagation) computes the full gradient of a scalar loss for about the cost of a few function evaluations, independent of $d$. Forward mode is efficient when there are few inputs and many outputs.
- **Symbolic differentiation** manipulates expressions and can suffer expression swell; autodiff works on the computational trace instead.

**Main legitimate use in ML: gradient checking.** Compare the autodiff gradient with central differences on a small model in double precision to catch bugs in custom backward passes.

```python
import numpy as np

def grad_check(f, grad, x, h=1e-6):
    num = np.array([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(len(x))])
    ana = grad(x)
    return np.linalg.norm(num - ana) / (np.linalg.norm(num) + np.linalg.norm(ana))

f = lambda x: np.sum(np.sin(x) * x**2)
g = lambda x: np.cos(x) * x**2 + 2 * x * np.sin(x)
print(grad_check(f, g, np.random.randn(5)))   # about 1e-10: gradients agree
```

**What interviewers look for:** forward versus central differences and their error orders, the truncation versus round-off trade-off and the optimal $h$, why autodiff is exact and scales, and gradient checking as the practical use.

### 1.86 How does numerical integration (quadrature) work?

**Numerical integration approximates $\int_a^b f(x)\thinspace dx$ by a weighted sum of function values, $`\sum_i w_i f(x_i)`$; Newton-Cotes rules (trapezoid, Simpson) use equally spaced points, Gaussian quadrature chooses points and weights optimally, adaptive methods refine where the function is difficult, and Monte Carlo takes over in high dimensions.**

**Newton-Cotes rules** fit a polynomial through equally spaced points and integrate it exactly:

- **Trapezoidal rule:** linear interpolation on each panel. Composite error $O(h^2)$.

$$
\int_a^b f(x)\thinspace dx \approx \frac{h}{2}\left[f(x_0) + 2f(x_1) + \cdots + 2f(x_{n-1}) + f(x_n)\right]
$$

- **Simpson's rule:** quadratic interpolation over pairs of panels, weights $\frac{h}{3}(1, 4, 2, 4, \ldots, 4, 1)$. Composite error $O(h^4)$, so halving $h$ cuts the error by about 16.
- The trapezoidal rule is surprisingly accurate (exponentially convergent) for smooth periodic functions over a full period.
- High-order Newton-Cotes on many equally spaced points is unstable (Runge's phenomenon); use composite low-order rules instead.

**Gaussian quadrature** chooses both nodes and weights: $n$ points integrate polynomials up to degree $2n - 1$ exactly. Gauss-Legendre suits finite intervals; Gauss-Hermite suits integrals against a Gaussian weight $e^{-x^2}$, which is common in statistics (expectations under normal distributions, random-effects likelihoods); Gauss-Laguerre suits $[0, \infty)$ with $e^{-x}$.

**Adaptive quadrature** estimates the error on each sub-interval (for example by comparing two rules) and subdivides only where needed. `scipy.integrate.quad` (QUADPACK) is adaptive Gauss-Kronrod and handles infinite limits by transformation.

**Difficult integrands**

- **Singularities or discontinuities:** split the interval at the problem point, or use a change of variables.
- **Infinite ranges:** substitute, for example $x = t/(1-t)$, or use Laguerre/Hermite rules.
- **Oscillatory integrands:** use specialised rules (Filon, Levin).

**High dimensions.** Product rules need $n^d$ points (curse of dimensionality). For $d$ above roughly 5, use **Monte Carlo** (error $O(N^{-1/2})$ regardless of $d$, see 1.87), **quasi-Monte Carlo** (low-discrepancy Sobol or Halton points, close to $O(N^{-1})$ for smooth integrands), or sparse grids. Bayesian computation uses MCMC, Laplace approximation or variational inference for the same reason.

**Worked example:** $\int_0^1 e^x\thinspace dx = e - 1 \approx 1.718282$. With 4 panels, the trapezoidal rule gives 1.727222 (error about $`9 \times 10^{-3}`$), Simpson's gives 1.718319 (error about $`4 \times 10^{-5}`$).

```python
import numpy as np
from scipy import integrate

x = np.linspace(0, 1, 5)
print(integrate.trapezoid(np.exp(x), x), integrate.simpson(np.exp(x), x=x))
print(integrate.quad(lambda t: np.exp(-t**2), -np.inf, np.inf))   # (sqrt(pi), error estimate)
```

**Uses in data and ML:** normalising constants and expectations, AUC from a sampled ROC curve (trapezoid rule), survival-curve areas (restricted mean survival time), marginal likelihoods in Gaussian-process and mixed models, and ODE solvers, which are integration schemes for $y' = f(t, y)$ (see 1.69).

**What interviewers look for:** the trapezoid and Simpson rules with their error orders, why Gaussian quadrature is more efficient, adaptive refinement, and the switch to Monte Carlo or quasi-Monte Carlo in high dimensions.

### 1.87 What is Monte Carlo simulation, and how do you reduce its variance?

**Monte Carlo simulation estimates a quantity, usually an expectation $\mathbb{E}[g(X)]$, by averaging $g$ over many random samples of $X$; it works for problems too complex for closed-form answers, its error shrinks like $1/\sqrt{N}$ regardless of dimension, and variance reduction techniques make each sample count for more.**

**The basic estimator**

$$
\hat\mu_N = \frac{1}{N}\sum_{i=1}^N g(X_i), \qquad \mathrm{SE}(\hat\mu_N) = \frac{\sigma_g}{\sqrt{N}}
$$

- Unbiased; consistent by the law of large numbers; approximately normal by the CLT (see 1.27), so a 95 percent interval is $`\hat\mu_N \pm 1.96\,\hat\sigma_g/\sqrt{N}`$.
- One more digit of accuracy costs 100 times more samples, which is why variance reduction matters.
- The rate does not depend on dimension, so Monte Carlo beats grid quadrature in high dimensions (see 1.86).

**Workflow:** define the model and input distributions, generate samples with a seeded random generator, compute the output for each sample, aggregate the estimate and its standard error, and check convergence by plotting the running estimate.

**Variance reduction techniques**

- **Antithetic variates:** pair each draw $U$ with $1 - U$ (or $Z$ with $`-Z`$). If $g$ is monotone, the pair is negatively correlated and the average has lower variance.
- **Control variates:** use a correlated quantity $h(X)$ with known mean: $\hat\mu = \overline{g} - c(\overline{h} - \mathbb{E}[h])$. The optimal $c = \mathrm{Cov}(g, h)/\mathrm{Var}(h)$ reduces variance by a factor $1 - \rho^2$. CUPED in A/B testing is exactly this idea (see 1.45).
- **Importance sampling:** sample from a proposal $q$ that puts more mass where $g \cdot p$ is large, and reweight by $p(x)/q(x)$. Essential for rare events (tail risk, failure probabilities); a poor $q$ with light tails can make variance infinite, so check the effective sample size.
- **Stratified sampling:** split the input space into strata and sample each proportionally, removing between-stratum variance.
- **Quasi-Monte Carlo:** low-discrepancy sequences (Sobol, Halton) fill space more evenly, giving close to $O(1/N)$ error for smooth problems; randomised QMC restores error estimates.
- **Common random numbers:** use the same random draws when comparing two system designs, so the noise cancels in the difference.

**Worked example: estimating $\pi$.** Sample points uniformly in the unit square; the share inside the quarter circle estimates $\pi/4$. With $N = 10^6$ the standard error is about 0.0016.

```python
import numpy as np

rng = np.random.default_rng(0)
u = rng.random((1_000_000, 2))
inside = (u**2).sum(axis=1) <= 1
print(4 * inside.mean(), 4 * inside.std() / np.sqrt(len(inside)))   # about 3.1416, 0.0016

# Antithetic variates for E[exp(U)] = e - 1
x = rng.random(500_000)
plain = np.exp(rng.random(1_000_000))
anti = 0.5 * (np.exp(x) + np.exp(1 - x))
print(plain.std() / np.sqrt(1_000_000), anti.std() / np.sqrt(500_000))   # antithetic is about 6x smaller
```

**Uses:** risk models (value at risk, portfolio loss distributions), pricing path-dependent options, uncertainty propagation through models, simulation of queues and supply chains, power calculations for complex experiments, Bayesian inference via MCMC (dependent samples, so effective sample size matters), dropout-based uncertainty (MC dropout), and value estimation in RL (see 16.12).

**Pitfalls:** reporting an estimate without its standard error, too few samples for tail quantities, poor or unseeded random number generation, ignoring autocorrelation in MCMC samples, and importance weights with huge variance.

**What interviewers look for:** the $1/\sqrt{N}$ rate and its independence of dimension, reporting a standard error, and at least three variance reduction methods with when each helps.

### 1.88 What are finite difference methods for solving differential equations?

**Finite difference methods (FDM) solve ODEs and PDEs by replacing derivatives with difference quotients on a grid, turning the differential equation into a system of algebraic equations; they are simple and fast on regular domains, but explicit schemes must respect stability limits on the time step.**

**Discretisation.** Put the unknown $u$ on grid points $x_i = i\thinspace\Delta x$, $t^n = n\thinspace\Delta t$, and replace derivatives with the formulas from numerical differentiation (see 1.85):

- $`\partial u / \partial t \approx (u_i^{n+1} - u_i^n)/\Delta t`$ (forward in time)
- $`\partial^2 u / \partial x^2 \approx (u_{i+1}^n - 2u_i^n + u_{i-1}^n)/\Delta x^2`$ (central in space)

**Worked example: the heat equation** $`u_t = \alpha u_{xx}`$. The explicit FTCS scheme (forward time, central space) is

$$
u_i^{n+1} = u_i^n + r\left(u_{i+1}^n - 2u_i^n + u_{i-1}^n\right), \qquad r = \frac{\alpha\thinspace\Delta t}{\Delta x^2}
$$

It is stable only if $r \le 1/2$. Halving $\Delta x$ forces $\Delta t$ to shrink by 4, which makes fine grids expensive.

**Explicit versus implicit schemes**

- **Explicit** (forward Euler, FTCS): each new value comes directly from old values. Cheap per step, but conditionally stable.
- **Implicit** (backward Euler): evaluates the spatial derivative at $t^{n+1}$, so each step solves a linear system (tridiagonal in 1D, solved in $`O(n)`$). Unconditionally stable for diffusion, so large time steps are allowed.
- **Crank-Nicolson:** the average of the two; second-order accurate in time and unconditionally stable, though it can produce oscillations with sharp initial data.

**Accuracy, stability and convergence** (see 1.91)

- **Consistency:** the truncation error goes to zero as the grid is refined.
- **Stability:** errors are not amplified from step to step; checked by **von Neumann analysis** (Fourier modes) or the **CFL condition** for advection and waves, $|c|\Delta t/\Delta x \le 1$: information may not travel more than one cell per step.
- **Lax equivalence theorem:** for a consistent linear scheme, stability is equivalent to convergence.

**Boundary conditions:** Dirichlet (fixed value) sets boundary nodes directly; Neumann (fixed flux) uses ghost points or one-sided differences.

```python
import numpy as np

nx, alpha, L, T = 51, 1.0, 1.0, 0.1
dx = L / (nx - 1); dt = 0.4 * dx**2 / alpha          # r = 0.4, stable
x = np.linspace(0, L, nx); u = np.sin(np.pi * x)      # u = 0 at both ends
for _ in range(int(T / dt)):
    u[1:-1] += alpha * dt / dx**2 * (u[2:] - 2 * u[1:-1] + u[:-2])
exact = np.exp(-np.pi**2 * alpha * T) * np.sin(np.pi * x)
print(np.abs(u - exact).max())                        # small, shrinks as dx -> 0
```

**ODEs:** time-stepping methods (Euler, Runge-Kutta, multistep) are finite difference methods in time; stiff ODEs need implicit methods (see 1.69).

**Strengths and limits:** easy to implement and analyse, efficient on structured grids and with FFT-based solvers; awkward for complex geometries, curved boundaries and local mesh refinement, which is where finite elements (see 1.89) and finite volumes are preferred. In finance, the Black-Scholes PDE is routinely solved with Crank-Nicolson; in ML, these are the classical baselines that PINNs and neural operators are compared against (see 13.100).

**What interviewers look for:** how derivatives become difference stencils, explicit versus implicit trade-offs, the stability condition (CFL or $`r \le 1/2`$), and the consistency-plus-stability-gives-convergence argument.

### 1.89 What is the finite element method, and how does it differ from finite differences?

**The finite element method (FEM) splits the domain into small elements (triangles, tetrahedra), approximates the solution by simple piecewise polynomials on them, and requires the PDE to hold in an averaged (weak) sense rather than at every point; this handles complex geometries and boundary conditions naturally, whereas finite differences approximate derivatives pointwise on a structured grid.**

**The steps**

- **Weak formulation:** multiply the PDE by a test function $v$ and integrate by parts. For the Poisson equation $-\nabla^2 u = f$ with $u = 0$ on the boundary, find $u$ such that for all test functions $v$:

$$
\int_\Omega \nabla u \cdot \nabla v \thinspace dx = \int_\Omega f v \thinspace dx
$$

  Only first derivatives appear, so the solution needs less smoothness than the original equation.
- **Mesh:** divide the domain into elements; refine where the solution changes quickly (near corners, cracks, boundary layers).
- **Basis functions:** write $`u \approx \sum_j U_j \phi_j(x)`$ with local "hat" functions $\phi_j$ that equal 1 at node $j$ and 0 at the other nodes.
- **Galerkin method:** use the same basis functions as test functions. This gives a linear system $KU = F$, where $`K_{ij} = \int \nabla\phi_i \cdot \nabla\phi_j`$ is the sparse, symmetric positive definite **stiffness matrix**.
- **Assembly and solve:** compute each element's small matrix, add it into the global matrix, apply boundary conditions, and solve with sparse direct solvers or preconditioned conjugate gradient.

**FEM versus FDM**

| Aspect | Finite differences | Finite elements |
|---|---|---|
| Approximates | Derivatives at grid points | The solution as a piecewise function |
| Mesh | Structured, rectangular grids | Unstructured meshes, any geometry |
| Equation form | Strong form, pointwise | Weak (integral) form |
| Boundaries | Awkward for curved boundaries; Neumann needs care | Neumann conditions enter naturally through boundary integrals |
| Local refinement | Hard | Easy (h-refinement) or higher-order elements (p-refinement) |
| Theory | Taylor-series truncation error | Variational: best approximation in an energy norm, rigorous error bounds |
| Implementation | Simple | More complex (meshing, assembly, quadrature per element) |

**Where each is used:** FEM dominates structural mechanics, heat transfer in complex parts, electromagnetics and biomechanics (ANSYS, Abaqus, FEniCS). FDM suits simple domains, finance PDEs and fast time-stepping on regular grids. **Finite volume methods** conserve fluxes exactly cell by cell and dominate computational fluid dynamics.

**Error and convergence:** with linear elements and a smooth solution, the error is $O(h)$ in the energy norm and $O(h^2)$ in the $L^2$ norm; higher-order elements improve the rate. Badly shaped (very thin) elements hurt accuracy and conditioning (see 1.91).

**Connection to ML**

- PINNs use the strong form residual at collocation points; variational PINNs and the Deep Ritz method use the weak or energy form, borrowing FEM ideas (see 13.100).
- FEM simulations generate the training data for surrogate models and neural operators, and graph neural networks operate directly on FEM meshes (MeshGraphNets).
- The stiffness matrix is a graph Laplacian on the mesh, the same object used in spectral graph methods.

**What interviewers look for:** the weak form and Galerkin idea, the sparse stiffness matrix, a clear comparison with finite differences (geometry, boundaries, refinement, theory), and knowing where each method is used in practice.

### 1.90 What is numerical error analysis: floating-point round-off, truncation error and catastrophic cancellation?

**Numerical error analysis studies how far a computed answer can be from the exact one, and where the error comes from.** The two main sources are **round-off error**, because computers store real numbers with finite precision, and **truncation error**, because an algorithm replaces an infinite or continuous process with a finite one.

**Floating-point round-off**

- A float stores a sign, a mantissa and an exponent. Every operation rounds to the nearest representable number, with relative error at most the **machine epsilon**: about $2.2 \times 10^{-16}$ for float64, $1.2 \times 10^{-7}$ for float32, $9.8 \times 10^{-4}$ for float16 and $7.8 \times 10^{-3}$ for bfloat16.
- Floating-point addition is **not associative**: $(a + b) + c$ can differ from $a + (b + c)$. This is why GPU reductions in a different order give slightly different results, and why bitwise reproducibility needs deterministic kernels.
- **Overflow and underflow:** $e^{1000}$ overflows to infinity; very small probabilities underflow to zero. The fix is to work in log space, as in log-sum-exp.

**Truncation error**

- Comes from approximating a mathematical operation, independent of precision. A forward difference $(f(x+h) - f(x))/h$ has truncation error $O(h)$ from the dropped Taylor terms; a trapezoidal rule has error $O(h^2)$.
- Smaller steps reduce truncation error but increase round-off error, so total error has an optimum step size. For a forward difference in float64 that is about $h \approx 10^{-8}$ (see 1.85).

**Catastrophic cancellation**

Subtracting two nearly equal numbers keeps the absolute error but destroys the leading digits, so the **relative** error explodes. Examples and fixes:

- $1 - \cos x$ for small $x$: use $2\sin^2(x/2)$.
- $\log(1 + x)$ for small $x$: use `np.log1p`; $e^x - 1$: use `np.expm1`.
- Variance via $E[X^2] - (E[X])^2$ on data with a large mean: use Welford's online algorithm or the two-pass formula.
- Quadratic formula when $b^2 \gg 4ac$: compute one root stably and get the other from $`x_1 x_2 = c/a`$.

```python
import numpy as np

x = np.array([1e8 + 1, 1e8 + 2, 1e8 + 3], dtype=np.float32)
naive = np.mean(x**2) - np.mean(x)**2          # garbage, can even be negative
stable = np.var(x.astype(np.float64))          # 0.667
print(naive, stable)

def logsumexp(z):
    m = np.max(z)
    return m + np.log(np.sum(np.exp(z - m)))   # no overflow for z = [1000, 1001]
```

**Why it matters in ML:** softmax and cross-entropy are computed with log-sum-exp; mixed-precision training keeps master weights and reductions in float32 and uses loss scaling to avoid float16 underflow; layer norm and attention logits are frequent sources of overflow (see 17.144).

**What interviewers look for:** the difference between round-off and truncation error, the trade-off in step size, recognising catastrophic cancellation and naming stable rewrites such as log-sum-exp, `log1p` and Welford's algorithm.

### 1.91 What do stability, conditioning and convergence mean for numerical methods?

**Conditioning is a property of the problem, stability is a property of the algorithm, and convergence is whether the algorithm's answer approaches the true one as you refine it.** A good result needs a well-conditioned problem solved by a stable, convergent method.

**Conditioning**

The **condition number** measures how much the output can change for a small relative change in the input:

$$
\kappa = \frac{\lVert \delta y \rVert / \lVert y \rVert}{\lVert \delta x \rVert / \lVert x \rVert}
$$

For solving $Ax = b$, $`\kappa(A) = \sigma_{\max} / \sigma_{\min}`$, the ratio of largest to smallest singular values. A rule of thumb: you lose about $\log_{10} \kappa$ digits of accuracy. With $\kappa = 10^{12}$ in float64, only about 4 correct digits remain. Ill-conditioning comes from nearly collinear features, poorly scaled inputs or near-singular covariance matrices (see 1.32 and 1.63). In optimisation, the condition number of the Hessian controls how slowly gradient descent zig-zags (see 11.33).

**Stability**

- An algorithm is **backward stable** if its computed answer is the exact answer to a slightly perturbed input. Then the error is roughly $\kappa \times$ machine epsilon, the best you can hope for.
- Examples: solving least squares via the **normal equations** $X^\top X \beta = X^\top y$ squares the condition number; **QR** or **SVD** does not. Gaussian elimination without pivoting is unstable; with partial pivoting it is stable in practice.
- For time-stepping ODE and PDE solvers, stability means errors do not grow from step to step. Explicit Euler on a stiff problem blows up unless the step is tiny; implicit methods are stable for larger steps. For finite differences the CFL condition is the stability limit (see 1.88).

**Convergence**

- An iterative method **converges** if its iterates approach the solution. The **rate** matters: linear convergence (error shrinks by a constant factor, gradient descent), superlinear (quasi-Newton), quadratic (Newton's method near the root, where correct digits roughly double each step; see 1.84).
- For discretisations, convergence means the error goes to zero as the step $h \to 0$; the **order** $p$ says error is $O(h^p)$.
- **Lax equivalence theorem:** for a consistent linear scheme, stability is equivalent to convergence. Consistency alone is not enough.

```python
import numpy as np

X = np.vander(np.linspace(0, 1, 50), 12)        # nearly collinear columns
y = np.sin(X[:, -2])
print(np.linalg.cond(X))                         # about 1e8
beta_normal = np.linalg.solve(X.T @ X, X.T @ y)  # condition number squared: 1e16
beta_qr = np.linalg.lstsq(X, y, rcond=None)[0]   # stable, uses SVD
```

**Practical remedies:** standardise features, add regularisation (ridge improves the condition number by adding $\lambda$ to every eigenvalue), use stable factorisations, use preconditioning, and choose step sizes inside the stability region.

**What interviewers look for:** a clean separation of the three ideas, the condition number of a matrix and its digits-lost rule, why normal equations are worse than QR, and the link to optimisation speed and regularisation.

### 1.92 What is mutual information, and how is it used in machine learning?

**Mutual information (MI) measures how much knowing one variable reduces uncertainty about another.** Unlike correlation, it captures any kind of dependence, linear or not, and it is zero if and only if the variables are independent.

**Definition**

$$
I(X; Y) = \sum_{x, y} p(x, y) \log \frac{p(x, y)}{p(x)\thinspace p(y)} = H(Y) - H(Y \mid X)
$$

Equivalently, MI is the KL divergence between the joint distribution and the product of the marginals, $I(X;Y) = D_{KL}(p(x,y) \thinspace\Vert\thinspace p(x)p(y))$ (see 1.41).

**Properties**

- $I(X;Y) \ge 0$, symmetric, and $I(X;X) = H(X)$.
- Measured in bits (log base 2) or nats (natural log). It has no fixed upper bound, so for comparison use **normalised MI**, for example $I / \sqrt{H(X) H(Y)}$, ranging 0 to 1.
- Invariant to invertible transformations of each variable: $I(X;Y) = I(\log X; Y^3)$.
- For a bivariate Gaussian with correlation $\rho$, $I = -\tfrac{1}{2}\log(1 - \rho^2)$.

**Worked example:** a binary feature $X$ and binary label $Y$ with $H(Y) = 1$ bit. If knowing $X$ leaves $H(Y \mid X) = 0.6$ bits, then $I(X;Y) = 0.4$ bits: the feature removes 40 percent of the label uncertainty. In a decision tree this quantity is exactly the **information gain** of splitting on $X$ (see 9.38).

**Estimation**

- Discrete variables: plug-in counts, which are biased upwards for small samples and many categories.
- Continuous variables: binning (sensitive to bin choice) or the **k-nearest-neighbour (Kraskov) estimator**, used by scikit-learn.
- High-dimensional: neural lower bounds such as MINE and InfoNCE.

```python
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import normalized_mutual_info_score

mi = mutual_info_classif(X, y, discrete_features="auto", random_state=0)  # one score per feature
nmi = normalized_mutual_info_score(true_clusters, predicted_clusters)
```

**Uses in ML**

- **Feature selection:** rank features by MI with the target; mRMR adds a penalty for redundancy between features (see chapter 10).
- **Decision trees:** information gain is the MI between the split and the label.
- **Clustering evaluation:** normalised and adjusted MI compare a clustering with ground-truth labels.
- **Representation learning:** contrastive losses (InfoNCE, used in CLIP and SimCLR) maximise a lower bound on MI between two views; the information bottleneck trades MI with the input against MI with the label.
- **Drift and dependence checks:** MI between a feature and a time or segment indicator.
- **Image registration and causal discovery:** MI-based similarity and conditional independence tests.

**Pitfalls:** MI estimates are noisy and biased for small samples; high-cardinality features (IDs) get spuriously high MI; MI ranks features one at a time and misses interactions where two features are only useful together.

**What interviewers look for:** the entropy-reduction definition, the fact that MI catches non-linear dependence, its equivalence to information gain, and awareness of estimation bias.

### 1.93 What are Shannon's source coding and channel capacity theorems?

**Shannon's two central theorems set the limits of communication: the source coding theorem says how far data can be compressed without loss, and the channel coding theorem says how fast data can be sent reliably over a noisy channel.**

**Entropy as the unit of information**

For a source emitting symbol $x$ with probability $p(x)$:

$$
H(X) = -\sum_x p(x) \log_2 p(x)
$$

Rare symbols carry more information ($-\log_2 p$ bits). Entropy is the average.

**Source coding theorem (lossless compression)**

- For a long sequence of independent symbols, the average code length per symbol cannot go below $H(X)$ bits, and codes exist that get arbitrarily close to it.
- **Huffman coding** achieves within 1 bit per symbol of $H$; **arithmetic coding** and **ANS** get essentially to $H$ on long sequences.
- **Worked example:** four symbols with probabilities 0.5, 0.25, 0.125, 0.125 have $H = 1.75$ bits. The code 0, 10, 110, 111 has average length exactly 1.75 bits, versus 2 bits for a fixed-length code.
- If you encode with a model $q$ instead of the true $p$, the average length is the **cross-entropy** $H(p, q)$, and the waste is $D_{KL}(p \Vert q)$. This is why a language model's cross-entropy loss is literally its compression rate in nats or bits per token, and why better LLMs are better compressors.

**Channel coding theorem (capacity)**

- A noisy channel has a **capacity** $C = \max_{p(x)} I(X; Y)$, the maximum mutual information between input and output.
- Any rate $R \lt C$ can be transmitted with arbitrarily small error probability using long enough codes. Above capacity, reliable communication is impossible.
- **Binary symmetric channel** with flip probability $p$: $C = 1 - H_b(p)$. With $p = 0.11$, $C \approx 0.5$ bits per use.
- **Shannon-Hartley** for a bandwidth-limited Gaussian channel:

$$
C = B \log_2\left(1 + \frac{S}{N}\right)
$$

A 1 MHz channel at 30 dB signal-to-noise ratio (S/N = 1000) has capacity about 10 Mbit/s.

- Practical codes that approach capacity: turbo codes, LDPC codes (Wi-Fi, 5G) and polar codes.

**Rate-distortion theory** is the lossy counterpart: the minimum bit rate needed for a given distortion level. It underlies JPEG-style compression and learned neural compression.

**Why it matters for ML practitioners**

- Cross-entropy loss, perplexity and bits-per-character are all coding lengths.
- Minimum description length (MDL) gives a principled view of model selection: the best model minimises bits for the model plus bits for the data given the model.
- Quantisation and model compression are lossy coding problems, and rate-distortion gives the trade-off between bits per weight and accuracy loss.

**What interviewers look for:** entropy as the compression limit, capacity as maximum mutual information, the cross-entropy and KL link to coding with the wrong model, and the connection between LLM loss and compression.

### 1.94 Where does information theory show up in machine learning?

**Information theory supplies the loss functions, splitting criteria, feature-selection scores, divergence measures and compression limits that much of ML is built on.** The core quantities are related, and knowing the relationships matters more than memorising each one.

**The core quantities and how they fit together**

- **Entropy** $H(p)$: the average surprise of a distribution (see 17.74).
- **Cross-entropy** $H(p, q) = -\sum p \log q$: the average code length when the true distribution is $p$ but you use model $q$ (see 17.37 and 8.12).
- **KL divergence (relative entropy)** $D_{KL}(p \Vert q) = H(p, q) - H(p)$: the extra cost of using $q$ instead of $p$; non-negative and asymmetric (see 1.41).
- **Mutual information** $I(X;Y) = H(Y) - H(Y \mid X)$: the KL divergence between the joint and the product of marginals (see 1.92).
- **Information gain:** the reduction in label entropy from a split, which is the mutual information between split and label (see 9.38).

Because $H(p)$ of the labels is fixed, **minimising cross-entropy is the same as minimising KL divergence to the data, which is the same as maximum likelihood** (see 1.25).

**Where each one is used**

| Quantity | ML uses |
|---|---|
| Entropy | Decision-tree impurity, uncertainty sampling in active learning, entropy bonuses for exploration in RL (SAC, PPO), maximum entropy models, sampling temperature in LLMs |
| Cross-entropy | Classification loss, language-model loss, perplexity $= e^{\text{loss}}$, bits per token |
| KL divergence | VAE ELBO regulariser, RLHF and DPO penalties that keep the policy near the reference model, knowledge distillation, trust regions in TRPO and PPO, drift detection (with JS divergence or PSI) |
| Mutual information | Feature selection, clustering evaluation (NMI), contrastive learning (InfoNCE), information bottleneck, active learning (BALD) |
| Information gain | Tree splits, Bayesian experimental design, choosing the next question in recommender or diagnostic systems |
| Coding theory | Compression view of LLMs, minimum description length, quantisation and rate-distortion |

**Worked example:** a classifier predicts $q = 0.8$ for the true class. The cross-entropy for that example is $-\ln 0.8 \approx 0.22$ nats. Averaged over a validation set of 1.0 nats per example, the model needs on average 1.44 bits to encode each label, and its per-token perplexity is $e^{1.0} \approx 2.7$.

**Which direction of KL:** forward KL $D_{KL}(p \Vert q)$ (maximum likelihood) is mass-covering and spreads $q$ over all modes of $p$; reverse KL $D_{KL}(q \Vert p)$ (variational inference, some RL objectives) is mode-seeking and locks onto one mode. This explains why VAEs give blurry samples and why mode collapse appears under reverse-KL-style objectives.

**Pitfalls:** KL is infinite when $q$ gives zero probability where $p$ does not, so smooth or use JS divergence; plug-in entropy and MI estimates are biased for small samples; cross-entropy rewards confident correct predictions but says nothing about calibration on its own (see 12.36).

**What interviewers look for:** the chain cross-entropy equals entropy plus KL, the equivalence to maximum likelihood, concrete uses of each quantity, and the forward versus reverse KL distinction.

### 1.95 What is a copula, and why is it used?

**A copula is a function that joins one-dimensional marginal distributions into a multivariate distribution, separating "what each variable looks like on its own" from "how the variables depend on each other".** It lets you model heavy-tailed or skewed marginals and a flexible dependence structure independently.

**Sklar's theorem**

Any joint CDF $F$ with marginals $`F_1, \ldots, F_d`$ can be written as

$$
F(x_1, \ldots, x_d) = C\big(F_1(x_1), \ldots, F_d(x_d)\big)
$$

where $C$ is a copula: a joint CDF on the unit cube with uniform marginals. If the marginals are continuous, $C$ is unique. The trick is the **probability integral transform**: $`U_i = F_i(X_i)`$ is uniform on $[0, 1]$, so the copula is the joint distribution of these ranks.

**Common copula families**

- **Gaussian copula:** dependence from a correlation matrix; **no tail dependence**, so joint extremes are rare.
- **Student-t copula:** symmetric tail dependence, so crashes happen together; controlled by degrees of freedom.
- **Clayton:** strong lower-tail dependence (joint losses).
- **Gumbel:** strong upper-tail dependence (joint extreme highs, such as floods at nearby rivers).
- **Frank:** symmetric, no tail dependence.
- **Vine copulas:** build high-dimensional dependence from a tree of bivariate copulas.

**Tail dependence** is the key concept: $`\lambda_L = \lim_{u \to 0} P(U_2 \le u \mid U_1 \le u)`$. Correlation alone cannot describe it.

**Worked example: simulating correlated losses**

```python
import numpy as np
from scipy import stats

rho, n = 0.6, 100_000
z = np.random.default_rng(0).multivariate_normal([0, 0], [[1, rho], [rho, 1]], n)
u = stats.norm.cdf(z)                              # Gaussian copula: uniform marginals
loss_a = stats.lognorm(s=1.0).ppf(u[:, 0])         # heavy-tailed marginal
loss_b = stats.pareto(b=2.5).ppf(u[:, 1])          # different marginal
print(np.quantile(loss_a + loss_b, 0.99))          # 99% value at risk of the sum
```

**Uses**

- **Finance and insurance:** portfolio credit risk, value at risk, aggregating risks with different marginals.
- **Synthetic data:** generators such as the Synthetic Data Vault fit marginals and a Gaussian copula to produce realistic tabular data.
- **Hydrology and climate:** joint extremes of rainfall, river flow and wind.
- **ML:** rank-based dependence measures, copula-based anomaly detection (COPOD), and multivariate probabilistic forecasting where each series has its own marginal.

**Caution:** the Gaussian copula was used widely to price CDOs before 2008. It assumed no tail dependence and a stable correlation, which badly understated the probability that many mortgages default together. Rank correlations (Kendall's tau, Spearman's rho) depend only on the copula, which makes them better summaries of dependence than Pearson correlation for heavy-tailed data.

**What interviewers look for:** Sklar's theorem and the separation of marginals from dependence, the idea of tail dependence and which families have it, a concrete simulation use, and the 2008 lesson about the Gaussian copula.

### 1.96 What is extreme value theory?

**Extreme value theory (EVT) models the tails of a distribution: the behaviour of maxima, minima and values beyond a high threshold.** Standard models fit the bulk of the data and usually underestimate rare, large events, which are the ones that matter for risk, capacity planning and reliability.

**Two approaches**

**1. Block maxima: generalised extreme value (GEV) distribution.** The Fisher-Tippett-Gnedenko theorem says that, suitably normalised, the maximum of many independent observations converges to a GEV distribution, whatever the parent distribution (much as the CLT does for sums):

$$
G(x) = \exp\left\lbrace -\left[1 + \xi \frac{x - \mu}{\sigma}\right]^{-1/\xi}\right\rbrace 
$$

The **shape parameter** $\xi$ sets the tail type:

- $\xi \gt 0$, **Frechet:** heavy, power-law tail (financial losses, insurance claims, file sizes).
- $\xi = 0$, **Gumbel:** light, exponential tail (normal or exponential parents).
- $\xi \lt 0$, **Weibull:** bounded tail with a finite maximum.

**2. Peaks over threshold: generalised Pareto distribution (GPD).** The Pickands-Balkema-de Haan theorem says that excesses over a high threshold $u$ follow a GPD. This uses data more efficiently than block maxima, because every extreme value counts, not just one per block.

**Typical outputs**

- **Return level:** the value exceeded on average once every $T$ periods, such as the 100-year flood or the request rate exceeded once a year.
- **Tail quantiles:** 99.9 percent value at risk and **expected shortfall** (the mean loss beyond VaR).

```python
import numpy as np
from scipy import stats

losses = np.random.default_rng(1).standard_t(df=3, size=100_000)
u = np.quantile(losses, 0.95)
excess = losses[losses > u] - u
xi, loc, beta = stats.genpareto.fit(excess, floc=0)
p_exceed = np.mean(losses > u)
q = 0.999
var_999 = u + beta / xi * (((1 - q) / p_exceed) ** (-xi) - 1)
print(round(xi, 2), var_999)       # xi about 0.33 for t with 3 degrees of freedom
```

**Practical steps:** choose the threshold with a mean-excess plot or parameter stability plot (too low biases the fit, too high leaves too few points); decluster dependent extremes such as several days of one storm; report confidence intervals, because tail estimates are uncertain; check stationarity, since climate and traffic tails change over time.

**Uses in data and ML work**

- Financial and operational risk, insurance pricing.
- **SRE and capacity planning:** p99.9 latency and peak load forecasts.
- **Anomaly detection:** SPOT and similar methods set thresholds from a fitted GPD instead of a fixed number of standard deviations.
- **Open-set recognition and out-of-distribution detection:** EVT fitted to distances from class centres (OpenMax).
- Climate and hydrology design standards.

**Pitfall:** using a normal distribution for tail risk. Under a normal model a 6-sigma daily move happens about once in a million years; in markets they occur every few years (see 1.47).

**What interviewers look for:** the two approaches (GEV for block maxima and GPD for exceedances), the meaning of the shape parameter, threshold choice, return levels, and why normal assumptions fail in the tails.

### 1.97 What are the basics of game theory, and where does it appear in machine learning?

**Game theory studies decisions where each player's payoff depends on the choices of others.** In ML it appears wherever several learners or agents interact, and in the definition of fair credit attribution.

**Core concepts**

- **Players, strategies, payoffs.** A **pure strategy** is one action; a **mixed strategy** is a probability distribution over actions.
- **Dominant strategy:** best regardless of what others do.
- **Nash equilibrium:** a strategy profile where no player can do better by changing their own strategy alone. Every finite game has at least one Nash equilibrium in mixed strategies (Nash's theorem). It need not be efficient.
- **Prisoner's dilemma:** both defecting is the unique Nash equilibrium, yet both cooperating pays more. Equilibrium and social optimum differ.
- **Zero-sum games and minimax:** one player's gain is the other's loss. Von Neumann's minimax theorem says

$$
\max_{x} \min_{y} \thickspace x^\top A y = \min_{y} \max_{x} \thickspace x^\top A y
$$

so the equilibrium can be found by linear programming, which links game theory to duality (see 1.81).

- **Pareto optimality:** no player can be made better off without making another worse off.
- **Repeated and sequential games:** backward induction, subgame-perfect equilibrium, cooperation sustained by future punishment (tit-for-tat).
- **Mechanism design:** reverse game theory: design the rules so that self-interested players produce a desired outcome.

**Worked example: matching pennies.** Each player shows heads or tails; player 1 wins if they match. There is no pure equilibrium; the unique Nash equilibrium is for each to play 50/50, with expected payoff zero.

**Where it appears in ML**

- **GANs:** a two-player minimax game between generator and discriminator, $`\min_G \max_D V(D, G)`$. Training instability and mode collapse reflect the difficulty of finding equilibria with gradient descent, which can cycle around them instead of converging.
- **Shapley values and SHAP:** from cooperative game theory. Features are players, the prediction is the payout, and each feature's Shapley value is its average marginal contribution over all orderings. It is the unique attribution satisfying efficiency, symmetry, dummy and additivity axioms. Exact computation is exponential, so SHAP uses sampling or model-specific shortcuts (TreeSHAP).
- **Adversarial robustness:** training as a minimax game against a worst-case perturbation; robust optimisation.
- **Multi-agent RL:** self-play in AlphaZero and poker bots (counterfactual regret minimisation converges to Nash equilibria in two-player zero-sum games), cooperative and competitive agents, and LLM agents that negotiate.
- **Auctions and ad tech:** second-price (Vickrey) auctions make truthful bidding a dominant strategy; generalised second price and first-price auctions drive ad exchanges; ML predicts click rates and sets bids and reserve prices.
- **Online learning and bandits:** regret minimisation against an adversary; no-regret dynamics converge to correlated equilibria.
- **Strategic classification and data valuation:** users game a model's features; Data Shapley values training examples.

**What interviewers look for:** a clear Nash equilibrium definition, the minimax theorem for zero-sum games, and concrete ML links, especially GANs as a minimax game and Shapley values as the basis of SHAP.

### 1.98 What graph theory concepts matter for data and machine learning?

**A graph $G = (V, E)$ is a set of nodes connected by edges, and many data problems are graph problems: social networks, knowledge graphs, data lineage, recommendation, fraud rings and molecule structures.** The concepts below cover most interview and practical needs.

**Types and representations**

- Directed or undirected, weighted or unweighted, bipartite (users and items), multigraphs, and heterogeneous graphs with several node and edge types (knowledge graphs).
- **DAGs:** directed acyclic graphs model task dependencies (Airflow, dbt), causal models (see 32.1) and computation graphs for backpropagation.
- **Representations:** adjacency matrix $A$ (dense, $O(V^2)$ memory), adjacency list or CSR sparse matrix ($`O(V + E)`$), and edge lists for storage.

**Core algorithms**

- **BFS and DFS:** traversal, connected components, cycle detection; **topological sort** orders a DAG for scheduling.
- **Shortest paths:** Dijkstra (non-negative weights), Bellman-Ford (negative weights), A* with a heuristic.
- **Minimum spanning tree:** Kruskal or Prim; used in single-linkage clustering.
- **Maximum flow and minimum cut:** image segmentation, matching and assignment.
- **Matching:** bipartite matching for assigning drivers to riders.

**Network analysis**

- **Degree distribution:** real networks are often scale-free, with heavy-tailed degrees and hub nodes.
- **Centrality:** degree, betweenness (bridges), closeness, eigenvector centrality and **PageRank**, which is the stationary distribution of a random walk with restarts (see 1.71).
- **Community detection:** modularity maximisation (Louvain, Leiden), label propagation.
- **Clustering coefficient and small-world structure.**

**Spectral graph theory**

The **graph Laplacian** $L = D - A$ (degree matrix minus adjacency) is positive semi-definite (see 1.63). The number of zero eigenvalues equals the number of connected components, and the eigenvectors of the smallest non-zero eigenvalues give **spectral clustering** and embeddings. Graph convolutional networks are derived from smoothing with a normalised Laplacian.

```python
import networkx as nx

G = nx.karate_club_graph()
pr = nx.pagerank(G, alpha=0.85)
communities = nx.community.louvain_communities(G, seed=0)
path = nx.shortest_path(G, source=0, target=33)
print(max(pr, key=pr.get), len(communities), path)
```

**Where it is used in ML and data**

- **Graph neural networks:** message passing for node classification, link prediction and molecules (see 13.79).
- **Node embeddings:** DeepWalk and node2vec train word2vec on random walks.
- **Recommenders:** bipartite user-item graphs, PinSage, random-walk candidate generation.
- **Fraud and AML:** connected components and community detection reveal rings sharing devices or accounts.
- **Knowledge graphs and GraphRAG:** entity graphs give structured retrieval for LLMs (see 20.13).
- **Data engineering:** lineage, dependency resolution and impact analysis are DAG traversals.
- **Probabilistic graphical models:** Bayesian networks and Markov random fields encode conditional independence.

**Scale considerations:** billions of edges need distributed engines (GraphX, GraphFrames) or graph databases (Neo4j) for queries, and neighbour sampling (GraphSAGE) for GNN training.

**What interviewers look for:** the right representation for the size, the standard algorithms and when to use each, PageRank as a random walk, the Laplacian and spectral clustering, and concrete use cases such as fraud rings and recommendation.

### 1.99 What are fractals, and where do fractal ideas appear in data science?

**A fractal is a shape or pattern that shows self-similar detail at every scale, so zooming in reveals structure that looks like the whole.** Fractals are characterised by a **fractal dimension** that is usually not an integer, describing how detail grows as you look more closely.

**Classic examples**

- **Koch snowflake:** each edge is replaced by four edges of one-third the length, so the perimeter grows without bound while the area stays finite.
- **Sierpinski triangle**, **Cantor set**, and the **Mandelbrot set**, the set of complex $c$ for which $`z_{n+1} = z_n^2 + c`$ stays bounded from $z_0 = 0$.
- **Natural fractals:** coastlines, river networks, blood vessels, ferns, clouds and mountain profiles.

**Fractal dimension**

For an exactly self-similar shape made of $N$ copies each scaled by $r$:

$$
D = \frac{\log N}{\log (1/r)}
$$

The Koch curve has $N = 4$, $r = 1/3$, so $D = \log 4 / \log 3 \approx 1.26$: more than a line, less than a surface. For real data, the **box-counting dimension** covers the set with boxes of size $\varepsilon$ and fits the slope of $\log N(\varepsilon)$ against $\log(1/\varepsilon)$. Richardson and Mandelbrot showed that the measured length of a coastline keeps growing as the ruler shrinks, the original motivation for the idea.

```python
import numpy as np

def box_count_dim(points, sizes):
    counts = [len(np.unique(np.floor(points / s), axis=0)) for s in sizes]
    slope, _ = np.polyfit(np.log(1 / np.array(sizes)), np.log(counts), 1)
    return slope

pts = np.random.default_rng(0).random((50_000, 2))
print(box_count_dim(pts, [0.1, 0.05, 0.02, 0.01]))   # about 2 for a filled square
```

**Where fractal ideas appear in data science**

- **Financial time series:** Mandelbrot argued that price changes are heavy-tailed and self-similar across time scales, not Gaussian. The **Hurst exponent** $H$ measures long memory: $H = 0.5$ is a random walk (see 1.74), $H \gt 0.5$ is trending and persistent, $H \lt 0.5$ is mean-reverting. It is estimated with rescaled range analysis or detrended fluctuation analysis.
- **Network traffic and system load:** internet traffic is self-similar and bursty at all time scales, so averaging over longer windows does not smooth it as Poisson models predict. This matters for capacity planning and queueing (see 1.96 on extremes).
- **Intrinsic dimension of data:** the **correlation dimension** of a point cloud estimates how many degrees of freedom the data really has, which guides dimensionality reduction. Image datasets have intrinsic dimension far below their pixel count.
- **Power laws and scale-free networks:** degree distributions, word frequencies (Zipf), city sizes; these share the scale-invariance of fractals (see 1.47 and 1.98).
- **Image analysis and medicine:** fractal dimension as a texture feature in medical imaging (retinal vessels, tumour boundaries) and remote sensing.
- **Generative and graphics:** procedural terrain and textures; fractal image compression; synthetic fractal images (FractalDB) used to pre-train vision models without real photographs.
- **Deep learning research:** the boundary between hyperparameters that train and those that diverge has been shown to be fractal, and loss landscapes show multi-scale roughness.

**Caution:** fitting a straight line on a log-log plot is easy to over-interpret. Check the range of scales, compare with alternative distributions, and report uncertainty before claiming fractal or power-law behaviour.

**What interviewers look for:** self-similarity and non-integer dimension, how box-counting estimates dimension, and practical links such as the Hurst exponent, bursty self-similar traffic and intrinsic dimension of data.

---

[Table of contents](README.md) · [Chapter 2. Python Engineering](02-python-engineering.md) →
