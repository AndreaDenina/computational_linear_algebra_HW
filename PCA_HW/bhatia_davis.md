# The Bhatia–Davis Inequality and the Maximum Variance of a $k$-Level Scale

## 1. Statement

Let $X$ be a bounded random variable, with $a \le X \le b$ and mean $\mu = E[X]$. Then

$$
\operatorname{Var}(X) \;\le\; (\mu - a)(b - \mu).
$$

In our case, for a question with answers from 1 to 5 ($a = 1$, $b = 5$):

$$
\operatorname{Var}(X) \;\le\; (\mu - 1)(5 - \mu),
$$

which is the dashed parabola in the mean–variance plot.

## 2. Proof

**Step 1.** For every possible value of $X$,

$$
(X - a)(b - X) \;\ge\; 0,
$$

because $X \ge a$ makes the first factor non-negative and $X \le b$ makes the second one non-negative.

**Step 2.** The mean of a quantity that is always non-negative is non-negative:

$$
E\big[(X - a)(b - X)\big] \;\ge\; 0.
$$

**Step 3.** Expand the product and use the linearity of the mean:

$$
E\big[-X^2 + (a+b)X - ab\big] = -E[X^2] + (a+b)\mu - ab \;\ge\; 0
\quad\Longrightarrow\quad
E[X^2] \;\le\; (a+b)\mu - ab.
$$

**Step 4.** From the definition $\operatorname{Var}(X) = E[X^2] - \mu^2$:

$$
\operatorname{Var}(X) \;\le\; (a+b)\mu - ab - \mu^2 = (\mu - a)(b - \mu). \qquad \blacksquare
$$

### When equality holds

Step 2 is an equality only if $(X-a)(b-X) = 0$ for every answer, i.e. if $X$ takes **only the extreme values** $a$ and $b$. For a survey question, this means everyone answers either 1 or 5 and nobody picks an intermediate value: the most polarized question possible.

## 3. Why the maximum variance is $\left(\frac{k-1}{2}\right)^2$

The bound $(\mu - a)(b - \mu)$ depends on the mean. To find the absolute maximum, maximize the parabola with respect to $\mu$:

$$
f(\mu) = (\mu - a)(b - \mu), \qquad
f'(\mu) = (b - \mu) - (\mu - a) = 0
\;\Longrightarrow\; \mu^* = \frac{a + b}{2}.
$$

The vertex is at the midpoint of the interval, and the maximum value is

$$
f(\mu^*) = \frac{b - a}{2}\cdot\frac{b - a}{2} = \left(\frac{b - a}{2}\right)^2 .
$$

(This result is also known as **Popoviciu's inequality**: $\operatorname{Var}(X) \le \frac{(b-a)^2}{4}$.)

The maximum is reached with **half of the answers at $a$ and half at $b$**: with $\mu = \frac{a+b}{2}$, every answer is exactly $\frac{b-a}{2}$ away from the mean.

For an ordinal scale with values $1, 2, \dots, k$ we have $a = 1$ and $b = k$, so

$$
\operatorname{Var}(X) \;\le\; \left(\frac{k - 1}{2}\right)^2 .
$$

| Levels $k$ | Features | Maximum variance |
|---|---|---|
| 3 | `Internet usage`, `Punctuality` | $1$ |
| 4 | `Smoking` | $2.25$ |
| 5 | all the others (1–5 ratings) | $4$ |

## 4. Interpretation on our data

- **Ceiling effect.** The closer the mean is to an extreme, the lower the bound: with a mean close to 5, the answers must be concentrated at 5 and have no room to vary.

  | Feature | Mean $\mu$ | Bound $(\mu-1)(5-\mu)$ | Observed variance |
  |---|---|---|---|
  | `Music` | 4.75 | $3.75 \times 0.25 = 0.94$ | 0.39 |
  | `Pets` | 3.31 | $2.31 \times 1.69 = 3.90$ | 2.43 |

  `Music` could not have a high variance even in theory: with that mean, the bound is below 1.

- **Comparing different scales.** The categorical features have few levels, so their maximum variance is lower. Dividing the variance by $\left(\frac{k-1}{2}\right)^2$ makes them comparable with the 1–5 ratings: `Punctuality` (0.59 out of 1, i.e. 59%) is as spread out as `Pets` (2.43 out of 4, i.e. 61%).

## 5. Note: sample variance with $N-1$

The inequality holds for the variance computed with denominator $N$ (the variance of the empirical distribution). pandas uses $N - 1$, which multiplies the variance by $\frac{N}{N-1}$. With $N = 506$ the factor is $\approx 1.002$, so in theory a point could exceed the bound by at most 0.2%. In our data no feature is close to the bound, so this has no practical effect.
