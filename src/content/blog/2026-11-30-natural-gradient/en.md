---
title: "Fisher Information and Natural Gradient"
description: "The score function, Fisher information and the Fisher information matrix, their key properties with proofs, and how they lead to the natural gradient."
pubDate: 2026-11-30
tags: [Fisher information, information geometry, natural gradient, optimization]
series: "Black-box Optimization"
cover: ./assets/natural_gradient_landscape.jpg
draft: false
---

## Motivation

Many problems in statistics and machine learning are optimization problems over the parameters of a probability distribution:

- in **maximum likelihood estimation**, we maximize the log-likelihood of a model $p(x|\boldsymbol{\theta})$;
- in **supervised learning**, minimizing the cross-entropy loss is the same as maximizing the log-likelihood of a conditional distribution $p(y|x, \boldsymbol{\theta})$;
- in **black-box optimization**, algorithms such as NES, CMA-ES and CatCMA do not move a single point: they update the parameters of a *search distribution* that generates candidate solutions [23, 24, 28].

The default tool is gradient descent, $\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta\nabla \mathcal{L}(\boldsymbol{\theta}_t)$. The reason for following $-\nabla \mathcal{L}$ is that it is the direction of steepest descent. But "steepest" depends on how we measure the length of a step, and gradient descent silently measures it with the Euclidean norm of the parameter vector.

<aside>

**Proposition 1 (gradient descent is Euclidean steepest descent).** Let $\mathcal{L}$ be differentiable at $\boldsymbol{\theta}$ with $\mathbf{g} = \nabla \mathcal{L}(\boldsymbol{\theta}) \neq \mathbf{0}$, and let $\varepsilon > 0$. Among all steps $\boldsymbol{\delta}$ with $\lVert\boldsymbol{\delta}\rVert_2 \le \varepsilon$, the first-order change of the loss, $\mathbf{g}^\top\boldsymbol{\delta}$, is minimized by the unique step

$$
\boldsymbol{\delta}^\star = -\varepsilon\,\frac{\mathbf{g}}{\lVert\mathbf{g}\rVert_2}.
$$

</aside>

*Proof.* By the Cauchy–Schwarz inequality, $\mathbf{g}^\top\boldsymbol{\delta} \ge -\lVert\mathbf{g}\rVert_2\lVert\boldsymbol{\delta}\rVert_2 \ge -\varepsilon\lVert\mathbf{g}\rVert_2$. The first inequality is an equality if and only if $\boldsymbol{\delta} = -c\,\mathbf{g}$ for some $c \ge 0$, and the second if and only if $\lVert\boldsymbol{\delta}\rVert_2 = \varepsilon$. Both hold only for $c = \varepsilon/\lVert\mathbf{g}\rVert_2$, which gives $\boldsymbol{\delta}^\star$. $\blacksquare$

When $\boldsymbol{\theta}$ parameterizes a probability distribution, this Euclidean choice causes two problems.

**Problem 1: a distance between parameters is not a distance between distributions.** Consider the normal family $\mathcal{N}(m, \sigma^2)$ and move the mean from $m_1$ to $m_2$ with $\sigma$ fixed. The Kullback–Leibler (KL) divergence between the two distributions is

$$
D_{\mathrm{KL}}\left(\mathcal{N}(m_1, \sigma^2) \,\|\, \mathcal{N}(m_2, \sigma^2)\right) = \frac{(m_1 - m_2)^2}{2\sigma^2}.
$$

Indeed, the log-ratio of the two densities is $\log\frac{p_1(x)}{p_2(x)} = \frac{(x - m_2)^2 - (x - m_1)^2}{2\sigma^2}$, and under $X \sim \mathcal{N}(m_1, \sigma^2)$ we have $\mathbb{E}[(X - m_1)^2] = \sigma^2$ and $\mathbb{E}[(X - m_2)^2] = \sigma^2 + (m_1 - m_2)^2$. Taking the expectation of the log-ratio gives the formula.

The same Euclidean step $\lvert m_1 - m_2\rvert = 1$ therefore gives a KL divergence of $50$ when $\sigma = 0.1$, but only $0.005$ when $\sigma = 10$: the two steps have the same length in parameter space, yet they change the distribution by amounts that differ by a factor of $10^4$. Figure 1 shows the reason: a narrow density is moved far away by a shift that barely affects a wide one.

<img src="https://upload.wikimedia.org/wikipedia/commons/7/74/Normal_Distribution_PDF.svg" alt="Normal probability density functions with different means and variances" style="background:#fff; padding:8px;" />

*Figure 1. Normal densities with $(m, \sigma^2) = (0, 0.2)$, $(0, 1)$, $(0, 5)$ and $(-2, 0.5)$. Shifting the mean by a fixed amount changes the narrow density much more than the wide ones. Source: Inductiveload, [File:Normal Distribution PDF.svg](https://commons.wikimedia.org/wiki/File:Normal_Distribution_PDF.svg), Wikimedia Commons, public domain.*

**Problem 2: the gradient step depends on the parameterization.** Keep the mean $m$ fixed and fit the spread of $\mathcal{N}(m, \sigma^2)$ to one observation $x$ by one gradient step on the negative log-likelihood $\mathcal{L} = -\log p(x|\cdot)$, with learning rate $\eta$. We may describe the spread by the standard deviation $\sigma$ or by the variance $v = \sigma^2$; both describe exactly the same family of distributions. Since $\log p(x|m, \sigma) = -\log\sigma - \frac{(x - m)^2}{2\sigma^2} - \frac{1}{2}\log(2\pi)$,

$$
-\frac{\partial \mathcal{L}}{\partial \sigma} = \frac{(x - m)^2 - \sigma^2}{\sigma^3}, \qquad -\frac{\partial \mathcal{L}}{\partial v} = \frac{(x - m)^2 - v}{2v^2}.
$$

A step $\Delta v = \eta\,\frac{(x - m)^2 - v}{2v^2}$ in the variance changes the standard deviation by $\Delta\sigma \approx \frac{\Delta v}{2\sigma}$ (because $\frac{d\sigma}{dv} = \frac{1}{2\sigma}$), that is, by

$$
\Delta\sigma \approx \eta\,\frac{(x - m)^2 - \sigma^2}{4\sigma^5}, \qquad \text{whereas a step in } \sigma \text{ gives} \qquad \Delta\sigma = \eta\,\frac{(x - m)^2 - \sigma^2}{\sigma^3}.
$$

The two updates differ by the factor $\frac{1}{4\sigma^2}$. Same model, same data, same learning rate, but a different new distribution, only because we wrote the parameter differently. The choice of coordinates is a matter of convenience, so a good algorithm should not depend on it.

**What we want** is to measure the size of a step by *how much the distribution changes*, not by how much the parameter vector changes. This post builds the tools for that, with a proof for every property:

1. the **score function** and the **Fisher information**, which measure how sensitive a distribution is to its parameter;
2. the **Fisher information matrix (FIM)** and its properties;
3. the link between the FIM and the KL divergence, which makes the FIM a **Riemannian metric** on the space of distributions;
4. the **natural gradient** of Amari [4], which is steepest descent in this metric and does not depend on the parameterization;
5. the use of the natural gradient in **black-box optimization**, which leads to NES, CMA-ES and CatCMA.

## Setup and notation

<aside>

**Notation used throughout the post.**

- $X$ is a random variable taking values $x$ in a sample space $\mathcal{X}$. When $\mathcal{X} \subseteq \mathbb{R}^n$ and we need the vector structure, we write $\mathbf{x}$.
- The model is a family of densities $p(x|\boldsymbol{\theta})$ with respect to a measure $\mu$ on $\mathcal{X}$: the Lebesgue measure $dx$ for continuous variables, the counting measure for discrete variables. We write $\int_{\mathcal{X}} g(x)\,d\mu(x)$ for both an integral and a sum. When we treat the distribution itself as an object, we write $p_{\boldsymbol{\theta}}$.
- A scalar parameter is written $\theta \in \Theta \subseteq \mathbb{R}$, a vector parameter $\boldsymbol{\theta} = (\theta_1, \dots, \theta_d)^\top \in \Theta \subseteq \mathbb{R}^d$, and $\partial_i = \partial/\partial\theta_i$.
- $\mathbb{E}_{\boldsymbol{\theta}}[g(X)] = \int_{\mathcal{X}} g(x)\,p(x|\boldsymbol{\theta})\,d\mu(x)$, and similarly $\operatorname{Var}_{\boldsymbol{\theta}}$ and $\operatorname{Cov}_{\boldsymbol{\theta}}$.
- $\log$ is the natural logarithm, $\nabla_{\boldsymbol{\theta}}$ is the gradient (a column vector) and $\nabla^2_{\boldsymbol{\theta}}$ the Hessian.
- Vectors are bold lowercase, matrices are bold uppercase, scalars are plain. $\mathbf{I}_d$ is the $d \times d$ identity, $\mathbf{1}$ the all-ones vector, $\mathbf{A} \succeq \mathbf{0}$ means that $\mathbf{A}$ is positive semidefinite, and $\mathbf{A} \succeq \mathbf{B}$ means $\mathbf{A} - \mathbf{B} \succeq \mathbf{0}$.
- $\mathcal{L}(\boldsymbol{\theta})$ is a loss to be minimized; it should not be confused with the likelihood $L(\theta|x)$ defined in $(1)$.
- The KL divergence is $D_{\mathrm{KL}}(p \,\|\, q) = \mathbb{E}_{X \sim p}\left[\log\frac{p(X)}{q(X)}\right]$.
- The Fisher information of a scalar parameter is $I_X(\theta)$, the Fisher information matrix is $\mathbf{F}(\boldsymbol{\theta})$ (many statistics books write $\mathbf{I}(\boldsymbol{\theta})$; we keep $\mathbf{I}_d$ for the identity), and the natural gradient is $\widetilde{\nabla}$.

</aside>

<aside>

**Regularity conditions.** Unless stated otherwise, we assume [6, 7]:

- **(R1)** $\Theta$ is an open subset of $\mathbb{R}^d$.
- **(R2)** The support $\mathcal{A} = \{x : p(x|\boldsymbol{\theta}) > 0\}$ does not depend on $\boldsymbol{\theta}$.
- **(R3)** For $\mu$-almost every $x \in \mathcal{A}$, the map $\boldsymbol{\theta} \mapsto p(x|\boldsymbol{\theta})$ is twice continuously differentiable on $\Theta$.
- **(R4)** The identity $\int_{\mathcal{A}} p(x|\boldsymbol{\theta})\,d\mu(x) = 1$ can be differentiated twice under the integral sign, that is, $\int_{\mathcal{A}} \partial_i p\,d\mu = 0$ and $\int_{\mathcal{A}} \partial_i\partial_j p\,d\mu = 0$. Fact 1 below gives sufficient conditions.
- **(R5)** $\mathbb{E}_{\boldsymbol{\theta}}\left[(\partial_i\log p(X|\boldsymbol{\theta}))^2\right] < \infty$ for every $i$.

</aside>

These conditions hold for the usual families (normal, Bernoulli, categorical, Poisson, and exponential families in general, at interior points of the parameter space) [7]. Condition (R2) is not a technicality: we will see a family that violates it and breaks the first result below.

## Likelihood and the score function

<aside>

**Definition (likelihood).** Suppose we have a model parameterized by $\theta$ that models the distribution $p(x|\theta)$. For an observed $x$, the likelihood of the parameter $\theta$ is given by $(1)$, and the log-likelihood by $(2)$:

$$
L(\theta|x) = p(x|\theta), \tag{1}
$$

$$
l(\theta|x) = \log L(\theta|x) = \log p(x|\theta). \tag{2}
$$

The likelihood is the same formula as the density, but it is read as a function of $\theta$ with the observation $x$ held fixed.

</aside>

Under the frequentist perspective, we usually estimate the parameter by maximizing the log-likelihood (maximum likelihood estimation, MLE). Hence, the negative log-likelihood is often referred to as the loss (or cost) in training. If the maximizer $\hat{\theta}$ is an interior point of $\Theta$ and $l$ is differentiable, then $\hat{\theta}$ must be a stationary point of the log-likelihood: $\frac{d}{d\theta} l(\hat{\theta}|x) = 0$. This first-order necessary condition is why we study the derivative of the log-likelihood, called the **score function**:

$$
s(\theta|x) = \frac{d}{d\theta} l(\theta|x) = \frac{d}{d\theta}\log p(x|\theta). \tag{3}
$$

For a vector parameter, the score is the gradient $\mathbf{s}(\boldsymbol{\theta}|x) = \nabla_{\boldsymbol{\theta}}\log p(x|\boldsymbol{\theta})$. Since $X$ is random, $s(\theta|X)$ is a random variable, and its expected value is

$$
\mathbb{E}_{\theta}\left[s(\theta|X)\right] = \int_{\mathcal{A}} p(x|\theta)\,\frac{d}{d\theta}\log p(x|\theta)\,d\mu(x).
$$

To compute it, we need two facts.

<aside>

**The first fact (Leibniz integral rule, or differentiation under the integral sign) [8] (Theorem 2.27).** Let $(\mathcal{X}, \mathcal{F}, \mu)$ be a measure space (for an ordinary integral, $\mu$ is the Lebesgue measure $dx$), let $\Theta \subseteq \mathbb{R}^d$ be an open set, and let $f: \mathcal{X} \times \Theta \to \mathbb{R}$ satisfy the following three conditions:

1. **Integrability:** for every $\boldsymbol{\theta} \in \Theta$, the function $x \mapsto f(x, \boldsymbol{\theta})$ is $\mu$-integrable, that is, $\int_{\mathcal{X}} \lvert f(x, \boldsymbol{\theta})\rvert\,d\mu(x) < \infty$.
2. **Differentiability:** for $\mu$-almost every $x \in \mathcal{X}$, the partial derivatives $\frac{\partial f}{\partial\theta_j}(x, \boldsymbol{\theta})$, that is, the gradient $\nabla_{\boldsymbol{\theta}} f(x, \boldsymbol{\theta})$, exist for every $\boldsymbol{\theta} \in \Theta$.
3. **Domination:** there exists a non-negative integrable function $g: \mathcal{X} \to [0, \infty)$ that does not depend on $\boldsymbol{\theta}$ (so $\int_{\mathcal{X}} g(x)\,d\mu(x) < \infty$) such that

$$
\left\lVert\nabla_{\boldsymbol{\theta}} f(x, \boldsymbol{\theta})\right\rVert_2 \le g(x) \quad \text{for every } \boldsymbol{\theta} \in \Theta \text{ and } \mu\text{-almost every } x \in \mathcal{X}.
$$

**Conclusion:** the function $F(\boldsymbol{\theta}) = \int_{\mathcal{X}} f(x, \boldsymbol{\theta})\,d\mu(x)$ has partial derivatives on $\Theta$, and we can exchange $\nabla_{\boldsymbol{\theta}}$ and the integral sign:

$$
\nabla_{\boldsymbol{\theta}}\int_{\mathcal{X}} f(x, \boldsymbol{\theta})\,d\mu(x) = \int_{\mathcal{X}} \nabla_{\boldsymbol{\theta}} f(x, \boldsymbol{\theta})\,d\mu(x).
$$

If, in addition, $\boldsymbol{\theta} \mapsto \nabla_{\boldsymbol{\theta}} f(x, \boldsymbol{\theta})$ is continuous for almost every $x$, then $F$ is continuously differentiable.

*Why it holds.* Folland [8] proves the one-variable case with the dominated convergence theorem. Apply it to each coordinate $\theta_j$ with the other coordinates fixed, using $\lvert\partial f/\partial\theta_j\rvert \le \lVert\nabla_{\boldsymbol{\theta}} f\rVert_2 \le g$. The continuity statement follows from the dominated convergence theorem applied to $\nabla_{\boldsymbol{\theta}} f$. It is enough that the domination holds on a neighbourhood of each point of $\Theta$.

**The second fact (derivative of the logarithm).** By the chain rule, at every $x$ with $p(x|\boldsymbol{\theta}) > 0$,

$$
\mathbf{s}(\boldsymbol{\theta}|x) = \nabla_{\boldsymbol{\theta}}\log p(x|\boldsymbol{\theta}) = \frac{\partial\log p(x|\boldsymbol{\theta})}{\partial p(x|\boldsymbol{\theta})}\,\nabla_{\boldsymbol{\theta}}\,p(x|\boldsymbol{\theta}) = \frac{\nabla_{\boldsymbol{\theta}}\,p(x|\boldsymbol{\theta})}{p(x|\boldsymbol{\theta})}.
$$

</aside>

Applying these facts, we obtain the first basic property of the score.

<aside>

**Proposition 2 (the score has mean zero, or the first Bartlett identity) [9].** Under (R1)–(R4),

$$
\mathbb{E}_{\boldsymbol{\theta}}\left[\mathbf{s}(\boldsymbol{\theta}|X)\right] = \mathbf{0}. \tag{4}
$$

</aside>

*Proof.*

$$
\begin{align*}
\mathbb{E}_{\boldsymbol{\theta}}\left[\mathbf{s}(\boldsymbol{\theta}|X)\right]
&= \int_{\mathcal{A}} p(x|\boldsymbol{\theta})\,\nabla_{\boldsymbol{\theta}}\log p(x|\boldsymbol{\theta})\,d\mu(x) \\
&= \int_{\mathcal{A}} p(x|\boldsymbol{\theta})\,\frac{\nabla_{\boldsymbol{\theta}}\,p(x|\boldsymbol{\theta})}{p(x|\boldsymbol{\theta})}\,d\mu(x) && \text{(the second fact)} \\
&= \int_{\mathcal{A}} \nabla_{\boldsymbol{\theta}}\,p(x|\boldsymbol{\theta})\,d\mu(x) \\
&= \nabla_{\boldsymbol{\theta}}\int_{\mathcal{A}} p(x|\boldsymbol{\theta})\,d\mu(x) && \text{(the first fact, or (R4))} \\
&= \nabla_{\boldsymbol{\theta}}(1) = \mathbf{0}.
\end{align*}
$$

Thus, $\mathbb{E}_{\boldsymbol{\theta}}[\mathbf{s}(\boldsymbol{\theta}|X)] = \mathbf{0}$. $\blacksquare$

The integral runs over the support $\mathcal{A}$, and the fourth line needs $\mathcal{A}$ to be the same for every $\boldsymbol{\theta}$, which is condition (R2). Without it, the result fails. Take the uniform distribution on $(0, \theta)$, with $p(x|\theta) = 1/\theta$ for $0 < x < \theta$. Its support moves with $\theta$, and on the support the score is $s(\theta|x) = \frac{d}{d\theta}(-\log\theta) = -\frac{1}{\theta}$, so $\mathbb{E}_{\theta}[s(\theta|X)] = -\frac{1}{\theta} \neq 0$. None of the results below apply to this family.

## Fisher information

<aside>

**Definition (Fisher information) [3, 10].** Let $\theta \in \Theta \subseteq \mathbb{R}$ be a scalar parameter. The Fisher information $I_X(\theta)$ of a random variable $X$ about $\theta$ is defined as

$$
I_X(\theta) = \begin{cases}
\displaystyle\sum_{x \in \mathcal{X}} \left(\frac{d}{d\theta}\log p(x|\theta)\right)^2 p(x|\theta), & \text{if } X \text{ is discrete,} \\[0.35cm]
\displaystyle\int_{\mathcal{X}} \left(\frac{d}{d\theta}\log p(x|\theta)\right)^2 p(x|\theta)\,dx, & \text{if } X \text{ is continuous.}
\end{cases}
$$

Both cases can be written as one expectation: $I_X(\theta) = \mathbb{E}_{\theta}\left[\left(\frac{d}{d\theta}\log p(X|\theta)\right)^2\right] = \mathbb{E}_{\theta}\left[s(\theta|X)^2\right]$.

As we mentioned above, the derivative $\frac{d}{d\theta}\log p(x|\theta) = s(\theta|x)$ is the score function.

</aside>

Since the score has mean zero by $(4)$, the Fisher information is its variance:

$$
I_X(\theta) = \mathbb{E}_{\theta}\left[s(\theta|X)^2\right] - \left(\mathbb{E}_{\theta}\left[s(\theta|X)\right]\right)^2 = \operatorname{Var}_{\theta}\left[s(\theta|X)\right]. \tag{5}
$$

**How to read the formula.** The score $s(\theta|x)$ measures how sensitive the log-probability of the outcome $x$ is to a small change of $\theta$. An outcome can be very sensitive to $\theta$ but almost never occur, in which case it is rarely observed and tells us little in practice. Fisher's definition therefore weights the squared sensitivity at each $x$ by the probability $p(x|\theta)$ of observing $x$, and averages over all outcomes. A large $I_X(\theta)$ means that, on average, an observation of $X$ reacts strongly to changes of $\theta$, so it carries a lot of information about $\theta$.

**Why the logarithm?** In practice we observe independent samples. The joint density of independent observations is a product, $p(x_1, \dots, x_n|\theta) = \prod_{i=1}^{n} p(x_i|\theta)$, so the log-likelihood is a sum, $\log p(x_1, \dots, x_n|\theta) = \sum_{i=1}^{n}\log p(x_i|\theta)$. Sums are easier to differentiate than products, and, as Property 2 below shows, they make the information of independent observations add up.

### Examples

**Example 1 (Bernoulli).** Let $p(x|q) = q^x(1 - q)^{1 - x}$ for $x \in \{0, 1\}$ and $q \in (0, 1)$. Then $\log p(x|q) = x\log q + (1 - x)\log(1 - q)$, so

$$
s(q|x) = \frac{x}{q} - \frac{1 - x}{1 - q} = \frac{x - q}{q(1 - q)}, \qquad I_X(q) = \frac{\operatorname{Var}(X)}{q^2(1 - q)^2} = \frac{q(1 - q)}{q^2(1 - q)^2} = \frac{1}{q(1 - q)}.
$$

The information is smallest at $q = 1/2$ and grows without bound as $q$ approaches $0$ or $1$: near the boundary, a small change of $q$ changes the distribution a lot. Examples 7 and 8 below quantify this.

**Example 2 (normal mean).** Let $X \sim \mathcal{N}(m, \sigma^2)$ with $\sigma$ known. Then $s(m|x) = \frac{x - m}{\sigma^2}$ and $I_X(m) = \frac{\operatorname{Var}(X)}{\sigma^4} = \frac{1}{\sigma^2}$. A concentrated distribution (small $\sigma$) carries a lot of information about its location.

**Example 3 (normal standard deviation).** Let $X \sim \mathcal{N}(m, \sigma^2)$ with $m$ known. From $\log p(x|\sigma) = -\log\sigma - \frac{(x - m)^2}{2\sigma^2} + \text{const}$,

$$
s(\sigma|x) = -\frac{1}{\sigma} + \frac{(x - m)^2}{\sigma^3}, \qquad I_X(\sigma) = \frac{\operatorname{Var}\left((X - m)^2\right)}{\sigma^6} = \frac{3\sigma^4 - \sigma^4}{\sigma^6} = \frac{2}{\sigma^2},
$$

where we used $\mathbb{E}[(X - m)^2] = \sigma^2$ and $\mathbb{E}[(X - m)^4] = 3\sigma^4$.

### Properties of the Fisher information

<aside>

**Property 1 (information equality, or the second Bartlett identity) [6, 9].** Under (R1)–(R4),

$$
I_X(\theta) = -\mathbb{E}_{\theta}\left[\frac{d^2}{d\theta^2}\log p(X|\theta)\right]. \tag{6}
$$

</aside>

*Proof.* Write $p'$ and $p''$ for the first and second derivatives of $p(x|\theta)$ in $\theta$. By the quotient rule,

$$
\frac{d^2}{d\theta^2}\log p(x|\theta) = \frac{d}{d\theta}\left(\frac{p'}{p}\right) = \frac{p''}{p} - \left(\frac{p'}{p}\right)^2 = \frac{p''}{p} - s(\theta|x)^2.
$$

The expectation of the first term vanishes, because $\mathbb{E}_{\theta}\left[\frac{p''}{p}\right] = \int_{\mathcal{A}} p''\,d\mu = \frac{d^2}{d\theta^2}\int_{\mathcal{A}} p\,d\mu = 0$ by (R4). Taking expectations therefore gives $\mathbb{E}_{\theta}\left[\frac{d^2}{d\theta^2}\log p\right] = -\mathbb{E}_{\theta}[s^2] = -I_X(\theta)$. $\blacksquare$

Equation $(5)$ expresses the Fisher information through the *slope* of the log-likelihood (the score), and $(6)$ through its *curvature*: on average, the squared slope equals minus the curvature. When the log-likelihood is sharply curved around its peak, the data pin $\theta$ down precisely, which is the intuition behind Property 5 below. Note that both expectations are taken under the same $\theta$ at which the derivatives are evaluated. In Example 3, $\frac{d^2}{d\sigma^2}\log p = \frac{1}{\sigma^2} - \frac{3(x - m)^2}{\sigma^4}$, whose expectation is $-\frac{2}{\sigma^2}$, in agreement with $(6)$.

<aside>

**Property 2 (additivity).** If $X$ and $Y$ are independent with densities $p_1(x|\theta)$ and $p_2(y|\theta)$ that satisfy the regularity conditions, then $I_{(X, Y)}(\theta) = I_X(\theta) + I_Y(\theta)$. In particular, if $X^n = (X_1, \dots, X_n)$ are i.i.d. copies of $X$, then

$$
I_{X^n}(\theta) = n\,I_X(\theta).
$$

</aside>

*Proof.* By independence, $\log p(x, y|\theta) = \log p_1(x|\theta) + \log p_2(y|\theta)$, so the score of $(X, Y)$ is the sum $s_1(\theta|X) + s_2(\theta|Y)$. By $(5)$,

$$
I_{(X, Y)}(\theta) = \operatorname{Var}(s_1 + s_2) = \operatorname{Var}(s_1) + \operatorname{Var}(s_2) + 2\operatorname{Cov}(s_1, s_2).
$$

The covariance is zero: $s_1$ is a function of $X$ only and $s_2$ of $Y$ only, so they are independent, and $\operatorname{Cov}(s_1, s_2) = \mathbb{E}[s_1 s_2] - \mathbb{E}[s_1]\mathbb{E}[s_2] = \mathbb{E}[s_1]\mathbb{E}[s_2] - \mathbb{E}[s_1]\mathbb{E}[s_2] = 0$. Hence $I_{(X, Y)} = I_X + I_Y$, and induction on $n$ gives $I_{X^n} = n I_X$ for i.i.d. observations. $\blacksquare$

This is why $I_X(\theta)$ is sometimes called the *unit* Fisher information: it is the information carried by a single observation, and a sample of size $n$ carries $n$ times as much.

<aside>

**Property 3 (reparameterization).** Let $\theta = \varphi(\xi)$, where $\varphi$ is differentiable. The Fisher information about the new parameter $\xi$ is

$$
I_X(\xi) = I_X\left(\varphi(\xi)\right)\,\varphi'(\xi)^2.
$$

</aside>

*Proof.* By the chain rule, $\frac{d}{d\xi}\log p(x|\varphi(\xi)) = s(\varphi(\xi)|x)\,\varphi'(\xi)$. Squaring and taking the expectation gives the result. $\blacksquare$

For example, with $v = \sigma^2$ we have $\sigma = \sqrt{v}$ and $\frac{d\sigma}{dv} = \frac{1}{2\sqrt{v}}$, so Example 3 gives $I_X(v) = \frac{2}{v}\cdot\frac{1}{4v} = \frac{1}{2v^2}$. The Fisher information is therefore *not* a property of the distribution alone: it depends on the coordinates. What does not depend on them is the quantity $I_X(\theta)\,d\theta^2$, because $I_X(\xi)\,d\xi^2 = I_X(\theta)\,(\varphi'(\xi)\,d\xi)^2 = I_X(\theta)\,d\theta^2$. This invariant "squared length" is the seed of the Fisher–Rao metric introduced later.

<aside>

**Property 4 (a statistic cannot create information) [3, 13].** Let $T = t(X)$ be a statistic. Then

$$
I_T(\theta) \le I_X(\theta),
$$

and $I_T(\theta) = I_X(\theta)$ for every $\theta \in \Theta$ if and only if $T$ is **sufficient** for $\theta$, that is, the conditional distribution of $X$ given $T$ does not depend on $\theta$.

</aside>

<details>
<summary>Proof of Property 4</summary>

We give the proof for a discrete $X$, where conditional probabilities are elementary; the general case follows the same steps with conditional densities [13]. Let $q(t|\theta) = P_{\theta}(T = t)$ and $r(x|t, \theta) = P_{\theta}(X = x \mid T = t)$, and assume both satisfy the regularity conditions. Since $T$ is a function of $X$, for every $x$ in the support,

$$
p(x|\theta) = q\left(t(x)|\theta\right)\,r\left(x|t(x), \theta\right).
$$

Taking logarithms and differentiating, the score of $X$ splits into the score of $T$ and a conditional score:

$$
s_X(\theta|x) = \underbrace{\frac{d}{d\theta}\log q\left(t(x)|\theta\right)}_{s_T} + \underbrace{\frac{d}{d\theta}\log r\left(x|t(x), \theta\right)}_{s_{X|T}}.
$$

For each fixed $t$, $r(\cdot|t, \theta)$ is a probability distribution, so Proposition 2 applied to it gives $\mathbb{E}_{\theta}\left[s_{X|T} \mid T = t\right] = 0$. Since $s_T$ depends on $X$ only through $T$, the tower property gives

$$
\mathbb{E}_{\theta}\left[s_T\,s_{X|T}\right] = \mathbb{E}_{\theta}\left[s_T\,\mathbb{E}_{\theta}\left[s_{X|T} \mid T\right]\right] = 0.
$$

Expanding the square,

$$
I_X(\theta) = \mathbb{E}_{\theta}\left[(s_T + s_{X|T})^2\right] = I_T(\theta) + \mathbb{E}_{\theta}\left[s_{X|T}^2\right] \ge I_T(\theta).
$$

Equality holds at $\theta$ if and only if $s_{X|T} = 0$ almost surely. If equality holds for every $\theta$ in the open set $\Theta$, then $\frac{d}{d\theta}\log r(x|t, \theta) = 0$ for all $\theta$, so $r(x|t, \theta)$ does not depend on $\theta$: $T$ is sufficient. Conversely, if $T$ is sufficient, $r$ does not depend on $\theta$, so $s_{X|T} = 0$ and equality holds everywhere. $\blacksquare$

</details>

For example, if $X_1, \dots, X_n$ are i.i.d. Bernoulli($q$), the count $T = \sum_i X_i \sim \text{Binomial}(n, q)$ is sufficient. Its score is $\frac{T - nq}{q(1 - q)}$, so $I_T(q) = \frac{nq(1 - q)}{q^2(1 - q)^2} = \frac{n}{q(1 - q)}$, which equals $I_{X^n}(q)$ from Example 1 and Property 2: summarizing the sample by its count loses no information.

<aside>

**Property 5 (Cramér–Rao lower bound) [6, 11, 12].** Let $T(X)$ be an estimator with $\mathbb{E}_{\theta}[T(X)] = \psi(\theta)$ and $\operatorname{Var}_{\theta}[T(X)] < \infty$, and assume that $\int T(x)\,p(x|\theta)\,d\mu(x)$ can be differentiated under the integral sign and that $I_X(\theta) > 0$. Then

$$
\operatorname{Var}_{\theta}\left[T(X)\right] \ge \frac{\psi'(\theta)^2}{I_X(\theta)}.
$$

In particular, every unbiased estimator of $\theta$ ($\psi(\theta) = \theta$) based on $n$ i.i.d. observations has variance at least $\frac{1}{n I_X(\theta)}$.

</aside>

*Proof.* Differentiating $\psi(\theta) = \int T(x)\,p(x|\theta)\,d\mu(x)$ under the integral sign and using the second fact,

$$
\psi'(\theta) = \int T(x)\,p'(x|\theta)\,d\mu(x) = \int T(x)\,s(\theta|x)\,p(x|\theta)\,d\mu(x) = \mathbb{E}_{\theta}\left[T\,s\right] = \operatorname{Cov}_{\theta}(T, s),
$$

where the last step uses $\mathbb{E}_{\theta}[s] = 0$. By the Cauchy–Schwarz inequality for covariances, $\operatorname{Cov}_{\theta}(T, s)^2 \le \operatorname{Var}_{\theta}(T)\operatorname{Var}_{\theta}(s) = \operatorname{Var}_{\theta}(T)\,I_X(\theta)$. Dividing by $I_X(\theta) > 0$ gives the bound. For $n$ i.i.d. observations, replace $I_X$ by $I_{X^n} = n I_X$ (Property 2). $\blacksquare$

The bound gives the name "information" its meaning: the more information the data carry about $\theta$, the smaller the variance an unbiased estimator can hope for. The bound can be attained: the sample mean of $n$ draws from $\mathcal{N}(m, \sigma^2)$ is unbiased with variance $\frac{\sigma^2}{n} = \frac{1}{n I_X(m)}$ by Example 2.

<aside>

**Property 6 (asymptotic normality of the MLE) [7, 10, 14].** Let $\hat{\theta}_n$ be the MLE computed from $n$ i.i.d. observations of $p(x|\theta_0)$. Under regularity conditions stronger than (R1)–(R5) (consistency of $\hat{\theta}_n$, and a third derivative of $\log p$ dominated by an integrable function near $\theta_0$),

$$
\sqrt{n}\left(\hat{\theta}_n - \theta_0\right) \xrightarrow{d} \mathcal{N}\left(0, \frac{1}{I_X(\theta_0)}\right).
$$

</aside>

<details>
<summary>Proof sketch of Property 6</summary>

Write $l_n(\theta) = \sum_{i=1}^{n}\log p(X_i|\theta)$. The MLE satisfies $l_n'(\hat{\theta}_n) = 0$, and a Taylor expansion of $l_n'$ around $\theta_0$ gives $0 = l_n'(\theta_0) + (\hat{\theta}_n - \theta_0)\,l_n''(\tilde{\theta}_n)$ for some $\tilde{\theta}_n$ between $\hat{\theta}_n$ and $\theta_0$. Hence

$$
\sqrt{n}\left(\hat{\theta}_n - \theta_0\right) = \frac{\frac{1}{\sqrt{n}}\,l_n'(\theta_0)}{-\frac{1}{n}\,l_n''(\tilde{\theta}_n)}.
$$

- **Numerator.** $l_n'(\theta_0) = \sum_i s(\theta_0|X_i)$ is a sum of i.i.d. variables with mean $0$ (Proposition 2) and variance $I_X(\theta_0)$ (equation $(5)$). By the central limit theorem, the numerator converges in distribution to $\mathcal{N}(0, I_X(\theta_0))$.
- **Denominator.** By the law of large numbers and Property 1, $-\frac{1}{n}l_n''(\theta_0) \to -\mathbb{E}_{\theta_0}\left[\frac{d^2}{d\theta^2}\log p\right] = I_X(\theta_0)$. Consistency of $\hat{\theta}_n$ (hence of $\tilde{\theta}_n$) and the domination of the third derivative show that replacing $\theta_0$ by $\tilde{\theta}_n$ does not change the limit.

By Slutsky's theorem, the ratio converges to $\mathcal{N}\left(0, I_X(\theta_0)/I_X(\theta_0)^2\right) = \mathcal{N}\left(0, 1/I_X(\theta_0)\right)$. The rigorous version of the last step, with the exact conditions, is in Chapter 6 of [7] and Sections 5.5–5.6 of [14]. $\blacksquare$

</details>

Together with Property 5, Property 6 says that the variance of the MLE is asymptotically $\frac{1}{n I_X(\theta_0)}$, the Cramér–Rao bound for $n$ observations: the Fisher information sets the precision that the MLE reaches for large samples.

## The Fisher information matrix

Most models have more than one parameter: a normal distribution has a mean and a variance, a neural network has millions of weights. Let $\boldsymbol{\theta} = (\theta_1, \dots, \theta_d)^\top$. The derivative of the log-likelihood becomes the score vector

$$
\mathbf{s}(\boldsymbol{\theta}|x) = \nabla_{\boldsymbol{\theta}}\log p(x|\boldsymbol{\theta}) = \begin{bmatrix} \partial_1\log p(x|\boldsymbol{\theta}) \\ \vdots \\ \partial_d\log p(x|\boldsymbol{\theta}) \end{bmatrix},
$$

and by Proposition 2 each of its components has mean zero.

<aside>

**Definition (Fisher information matrix) [3, 5].** The Fisher information matrix of $X$ at $\boldsymbol{\theta}$ is the $d \times d$ matrix

$$
\mathbf{F}(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\theta}}\left[\mathbf{s}(\boldsymbol{\theta}|X)\,\mathbf{s}(\boldsymbol{\theta}|X)^\top\right], \qquad F_{ij}(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\theta}}\left[\partial_i\log p(X|\boldsymbol{\theta})\,\partial_j\log p(X|\boldsymbol{\theta})\right]. \tag{7}
$$

For $d = 1$ it reduces to the Fisher information $I_X(\theta)$. When we need to name the random variable or the coordinates, we write $\mathbf{F}_X$ or $\mathbf{F}_{\boldsymbol{\xi}}$.

</aside>

### Properties of the Fisher information matrix

<aside>

**Property 7 (covariance of the score).** $\mathbf{F}(\boldsymbol{\theta}) = \operatorname{Cov}_{\boldsymbol{\theta}}\left[\mathbf{s}(\boldsymbol{\theta}|X)\right]$. Consequently $\mathbf{F}(\boldsymbol{\theta})$ is symmetric and positive semidefinite, and for every $\mathbf{v} \in \mathbb{R}^d$,

$$
\mathbf{v}^\top\mathbf{F}(\boldsymbol{\theta})\,\mathbf{v} = \operatorname{Var}_{\boldsymbol{\theta}}\left[\mathbf{v}^\top\mathbf{s}(\boldsymbol{\theta}|X)\right] \ge 0.
$$

</aside>

*Proof.* Entry by entry, $\operatorname{Cov}(s_i, s_j) = \mathbb{E}[s_i s_j] - \mathbb{E}[s_i]\mathbb{E}[s_j] = \mathbb{E}[s_i s_j] = F_{ij}$, because $\mathbb{E}[s_i] = 0$ by $(4)$. Symmetry follows from $F_{ij} = \mathbb{E}[s_i s_j] = \mathbb{E}[s_j s_i] = F_{ji}$. For any $\mathbf{v}$, by linearity of expectation,

$$
\mathbf{v}^\top\mathbf{F}\mathbf{v} = \sum_{i=1}^{d}\sum_{j=1}^{d} v_i\,\mathbb{E}[s_i s_j]\,v_j = \mathbb{E}\left[\left(\sum_{i=1}^{d} v_i s_i\right)\left(\sum_{j=1}^{d} v_j s_j\right)\right] = \mathbb{E}\left[(\mathbf{v}^\top\mathbf{s})^2\right] = \operatorname{Var}(\mathbf{v}^\top\mathbf{s}) \ge 0,
$$

where the last equality uses $\mathbb{E}[\mathbf{v}^\top\mathbf{s}] = 0$. $\blacksquare$

For a unit vector $\mathbf{v}$, $\mathbf{v}^\top\mathbf{s}(\boldsymbol{\theta}|x)$ is the directional derivative of $\log p(x|\boldsymbol{\theta})$ in the direction $\mathbf{v}$. So $\mathbf{v}^\top\mathbf{F}\mathbf{v}$ measures how strongly the distribution reacts when the parameter moves along $\mathbf{v}$: directions that change the distribution a lot have a large "Fisher length".

<aside>

**Property 8 (Hessian form) [6, 9].** Under (R1)–(R4),

$$
\mathbf{F}(\boldsymbol{\theta}) = -\mathbb{E}_{\boldsymbol{\theta}}\left[\nabla^2_{\boldsymbol{\theta}}\log p(X|\boldsymbol{\theta})\right].
$$

</aside>

*Proof.* As in Property 1, $\partial_i\partial_j\log p = \frac{\partial_i\partial_j p}{p} - \frac{\partial_i p}{p}\cdot\frac{\partial_j p}{p} = \frac{\partial_i\partial_j p}{p} - s_i s_j$. The first term has expectation $\int_{\mathcal{A}}\partial_i\partial_j p\,d\mu = \partial_i\partial_j\int_{\mathcal{A}} p\,d\mu = 0$ by (R4), so $\mathbb{E}[\partial_i\partial_j\log p] = -\mathbb{E}[s_i s_j] = -F_{ij}$. $\blacksquare$

The diagonal entry $F_{ii}$ is the Fisher information about $\theta_i$ when all other parameters are known. An off-diagonal entry $F_{ij}$ is the covariance between the sensitivities to $\theta_i$ and to $\theta_j$. When it is non-zero, the two parameters affect the distribution in partly similar ways, and not knowing $\theta_j$ makes $\theta_i$ harder to estimate: by Property 12 below the best variance for $\theta_i$ becomes $(\mathbf{F}^{-1})_{ii}$, and $(\mathbf{F}^{-1})_{ii} \ge 1/F_{ii}$ whenever $\mathbf{F} \succ \mathbf{0}$. The last inequality is the Cauchy–Schwarz inequality $(\mathbf{a}^\top\mathbf{b})^2 \le (\mathbf{a}^\top\mathbf{F}^{-1}\mathbf{a})(\mathbf{b}^\top\mathbf{F}\mathbf{b})$ with $\mathbf{a} = \mathbf{b} = \mathbf{e}_i$, which gives $1 \le (\mathbf{F}^{-1})_{ii}F_{ii}$.

<aside>

**Property 9 (independence).**

1. If $X_1, \dots, X_n$ are i.i.d., then $\mathbf{F}_{X^n}(\boldsymbol{\theta}) = n\,\mathbf{F}_{X_1}(\boldsymbol{\theta})$.
2. If $p(x, c|\boldsymbol{\theta}) = p(x|\boldsymbol{\theta}_1)\,p(c|\boldsymbol{\theta}_2)$ with $\boldsymbol{\theta} = (\boldsymbol{\theta}_1, \boldsymbol{\theta}_2)$ and no shared components, then the FIM is block-diagonal:

$$
\mathbf{F}(\boldsymbol{\theta}) = \begin{bmatrix} \mathbf{F}(\boldsymbol{\theta}_1) & \mathbf{0} \\ \mathbf{0} & \mathbf{F}(\boldsymbol{\theta}_2) \end{bmatrix}.
$$

</aside>

*Proof.* (1) The score of the sample is $\sum_i\mathbf{s}(\boldsymbol{\theta}|X_i)$, a sum of independent mean-zero vectors, so its covariance is the sum of the $n$ equal covariances. (2) Here $\log p(x, c|\boldsymbol{\theta}) = \log p(x|\boldsymbol{\theta}_1) + \log p(c|\boldsymbol{\theta}_2)$, so the score with respect to $\boldsymbol{\theta}_1$ depends only on $x$ and the score with respect to $\boldsymbol{\theta}_2$ only on $c$. The diagonal blocks are the FIMs of the two factors, and the off-diagonal block is $\mathbb{E}\left[\mathbf{s}_{\boldsymbol{\theta}_1}\mathbf{s}_{\boldsymbol{\theta}_2}^\top\right] = \mathbb{E}\left[\mathbf{s}_{\boldsymbol{\theta}_1}\right]\mathbb{E}\left[\mathbf{s}_{\boldsymbol{\theta}_2}\right]^\top = \mathbf{0}$ by independence and $(4)$. $\blacksquare$

Part 2 is what CatCMA uses: its search distribution is a product of a Gaussian (continuous variables) and categorical distributions (discrete variables), so the FIM, and hence its inverse, splits into independent blocks [28].

<aside>

**Property 10 (reparameterization).** Let $\boldsymbol{\theta} = \varphi(\boldsymbol{\xi})$ with $\varphi$ differentiable and Jacobian $\mathbf{A} = \frac{\partial\boldsymbol{\theta}}{\partial\boldsymbol{\xi}}$, that is, $A_{ij} = \frac{\partial\theta_i}{\partial\xi_j}$. Then

$$
\mathbf{s}_{\boldsymbol{\xi}} = \mathbf{A}^\top\mathbf{s}_{\boldsymbol{\theta}}, \qquad \mathbf{F}_{\boldsymbol{\xi}}(\boldsymbol{\xi}) = \mathbf{A}^\top\,\mathbf{F}_{\boldsymbol{\theta}}\left(\varphi(\boldsymbol{\xi})\right)\mathbf{A}. \tag{8}
$$

</aside>

*Proof.* By the chain rule, $\frac{\partial\log p}{\partial\xi_j} = \sum_i\frac{\partial\log p}{\partial\theta_i}\frac{\partial\theta_i}{\partial\xi_j}$, that is, $\mathbf{s}_{\boldsymbol{\xi}} = \mathbf{A}^\top\mathbf{s}_{\boldsymbol{\theta}}$. Hence $\mathbf{F}_{\boldsymbol{\xi}} = \mathbb{E}\left[\mathbf{A}^\top\mathbf{s}_{\boldsymbol{\theta}}\mathbf{s}_{\boldsymbol{\theta}}^\top\mathbf{A}\right] = \mathbf{A}^\top\mathbf{F}_{\boldsymbol{\theta}}\mathbf{A}$, since $\mathbf{A}$ is not random. $\blacksquare$

This is the matrix version of Property 3. Note the contrast with the gradient of a loss, which transforms as $\nabla_{\boldsymbol{\xi}} \mathcal{L} = \mathbf{A}^\top\nabla_{\boldsymbol{\theta}} \mathcal{L}$: the FIM picks up $\mathbf{A}$ on *both* sides. This difference is what makes the natural gradient parameterization-invariant (Theorem 3).

<aside>

**Property 11 (singular directions).** For $\mathbf{v} \in \mathbb{R}^d$, $\mathbf{v}^\top\mathbf{F}(\boldsymbol{\theta})\mathbf{v} = 0$ if and only if $\mathbf{v}^\top\mathbf{s}(\boldsymbol{\theta}|X) = 0$ almost surely. In particular, if moving along $\mathbf{v}$ does not change the distribution, $p(x|\boldsymbol{\theta} + t\mathbf{v}) = p(x|\boldsymbol{\theta})$ for all $x$ and all small $t$, then $\mathbf{F}(\boldsymbol{\theta})\mathbf{v} = \mathbf{0}$, so $\mathbf{F}(\boldsymbol{\theta})$ is singular.

</aside>

*Proof.* By Property 7, $\mathbf{v}^\top\mathbf{F}\mathbf{v} = \mathbb{E}[(\mathbf{v}^\top\mathbf{s})^2]$, which is zero if and only if $\mathbf{v}^\top\mathbf{s} = 0$ almost surely. For the second claim, differentiating $p(x|\boldsymbol{\theta} + t\mathbf{v}) = p(x|\boldsymbol{\theta})$ at $t = 0$ gives $\mathbf{v}^\top\nabla_{\boldsymbol{\theta}}\,p(x|\boldsymbol{\theta}) = 0$, so $\mathbf{v}^\top\mathbf{s}(\boldsymbol{\theta}|x) = 0$ for all $x$, and $\mathbf{F}\mathbf{v} = \mathbb{E}\left[\mathbf{s}\,(\mathbf{s}^\top\mathbf{v})\right] = \mathbf{0}$. $\blacksquare$

**Example (softmax logits).** A categorical distribution over $K$ classes is often written with logits $\mathbf{z} \in \mathbb{R}^K$ and probabilities $q_k = e^{z_k}/\sum_j e^{z_j}$. For an outcome $c$ (a class index), $\log q_c = z_c - \log\sum_j e^{z_j}$, so the score is $\mathbf{s} = \mathbf{e}_c - \mathbf{q}$, and $\mathbf{1}^\top\mathbf{s} = 1 - 1 = 0$. Adding the same constant to all logits does not change $\mathbf{q}$, and indeed $\mathbf{F}\mathbf{1} = \mathbf{0}$. The natural gradient below needs $\mathbf{F}^{-1}$, which is why CatCMA keeps only $K - 1$ free probabilities instead of all $K$ [28].

<aside>

**Property 12 (matrix versions of Properties 4 and 5).**

1. **Cramér–Rao.** If $\mathbf{F}(\boldsymbol{\theta}) \succ \mathbf{0}$ and $\mathbf{T}(X)$ is an unbiased estimator of $\boldsymbol{\theta}$ whose mean can be differentiated under the integral sign, then $\operatorname{Cov}_{\boldsymbol{\theta}}(\mathbf{T}) \succeq \mathbf{F}(\boldsymbol{\theta})^{-1}$.
2. **No statistic creates information.** For a statistic $T = t(X)$ (discrete case, as in Property 4), $\mathbf{F}_X(\boldsymbol{\theta}) \succeq \mathbf{F}_T(\boldsymbol{\theta})$, with equality if $T$ is sufficient.

</aside>

<details>
<summary>Proof of Property 12</summary>

(1) Differentiating $\mathbb{E}_{\boldsymbol{\theta}}[T_i] = \theta_i$ with respect to $\theta_j$ under the integral sign gives $\int T_i\,\partial_j p\,d\mu = \delta_{ij}$, that is, $\mathbb{E}_{\boldsymbol{\theta}}\left[\mathbf{T}\,\mathbf{s}^\top\right] = \mathbf{I}_d$. Since $\mathbb{E}[\mathbf{s}] = \mathbf{0}$, this is also $\operatorname{Cov}(\mathbf{T}, \mathbf{s}) = \mathbf{I}_d$. Fix $\mathbf{a} \in \mathbb{R}^d$ and set $\mathbf{b} = \mathbf{F}^{-1}\mathbf{a}$. Then $\operatorname{Cov}(\mathbf{a}^\top\mathbf{T}, \mathbf{b}^\top\mathbf{s}) = \mathbf{a}^\top\mathbf{b} = \mathbf{a}^\top\mathbf{F}^{-1}\mathbf{a}$ and $\operatorname{Var}(\mathbf{b}^\top\mathbf{s}) = \mathbf{b}^\top\mathbf{F}\mathbf{b} = \mathbf{a}^\top\mathbf{F}^{-1}\mathbf{a}$. By the Cauchy–Schwarz inequality for covariances,

$$
\mathbf{a}^\top\operatorname{Cov}(\mathbf{T})\,\mathbf{a} = \operatorname{Var}(\mathbf{a}^\top\mathbf{T}) \ge \frac{\operatorname{Cov}(\mathbf{a}^\top\mathbf{T}, \mathbf{b}^\top\mathbf{s})^2}{\operatorname{Var}(\mathbf{b}^\top\mathbf{s})} = \frac{(\mathbf{a}^\top\mathbf{F}^{-1}\mathbf{a})^2}{\mathbf{a}^\top\mathbf{F}^{-1}\mathbf{a}} = \mathbf{a}^\top\mathbf{F}^{-1}\mathbf{a}
$$

(for $\mathbf{a} \neq \mathbf{0}$; the case $\mathbf{a} = \mathbf{0}$ is trivial). Since this holds for every $\mathbf{a}$, $\operatorname{Cov}(\mathbf{T}) \succeq \mathbf{F}^{-1}$.

(2) The decomposition in the proof of Property 4 holds coordinate by coordinate: $\mathbf{s}_X = \mathbf{s}_T + \mathbf{s}_{X|T}$, with $\mathbb{E}[\mathbf{s}_{X|T} \mid T] = \mathbf{0}$. The same tower argument gives $\mathbb{E}\left[\mathbf{s}_T\,\mathbf{s}_{X|T}^\top\right] = \mathbf{0}$, hence

$$
\mathbf{F}_X = \mathbf{F}_T + \mathbb{E}\left[\mathbf{s}_{X|T}\,\mathbf{s}_{X|T}^\top\right] \succeq \mathbf{F}_T.
$$

If $T$ is sufficient, $\mathbf{s}_{X|T} = \mathbf{0}$ and the two matrices are equal. $\blacksquare$

</details>

### Examples of Fisher information matrices

**Example 4 (normal distribution, two parameters).** For $\mathcal{N}(m, \sigma^2)$ with $\boldsymbol{\theta} = (m, \sigma)$, the scores are $s_m = \frac{x - m}{\sigma^2}$ (Example 2) and $s_\sigma = -\frac{1}{\sigma} + \frac{(x - m)^2}{\sigma^3}$ (Example 3). The diagonal entries are $\frac{1}{\sigma^2}$ and $\frac{2}{\sigma^2}$ by Examples 2 and 3, and the off-diagonal entry is

$$
\mathbb{E}[s_m s_\sigma] = \frac{\mathbb{E}\left[(X - m)^3\right] - \sigma^2\,\mathbb{E}[X - m]}{\sigma^5} = 0,
$$

because the odd central moments of a normal distribution vanish. Hence $\mathbf{F}(m, \sigma) = \operatorname{diag}\left(\frac{1}{\sigma^2}, \frac{2}{\sigma^2}\right)$. With the variance $v = \sigma^2$ instead, the Jacobian of $(m, v) \mapsto (m, \sqrt{v})$ is $\mathbf{A} = \operatorname{diag}\left(1, \frac{1}{2\sqrt{v}}\right)$, and $(8)$ gives $\mathbf{F}(m, v) = \operatorname{diag}\left(\frac{1}{v}, \frac{1}{2v^2}\right)$. For a multivariate normal $\mathcal{N}(\mathbf{m}, \mathbf{C})$ with $\mathbf{C}$ known, the score is $\mathbf{s} = \mathbf{C}^{-1}(\mathbf{x} - \mathbf{m})$, so $\mathbf{F}(\mathbf{m}) = \mathbf{C}^{-1}\,\mathbb{E}\left[(\mathbf{x} - \mathbf{m})(\mathbf{x} - \mathbf{m})^\top\right]\mathbf{C}^{-1} = \mathbf{C}^{-1}$.

**Example 5 (categorical distribution).** Let $\mathbf{c} \in \{\mathbf{e}_1, \dots, \mathbf{e}_K\}$ be a one-hot vector with $P(\mathbf{c} = \mathbf{e}_k) = q_k$. To avoid the singularity of Property 11, use the $K - 1$ free parameters $\mathbf{q} = (q_1, \dots, q_{K-1})^\top$ and $q_K = 1 - \sum_{k<K} q_k$. Then

$$
\mathbf{F}(\mathbf{q}) = \operatorname{diag}\left(\frac{1}{q_1}, \dots, \frac{1}{q_{K-1}}\right) + \frac{1}{q_K}\mathbf{1}\mathbf{1}^\top, \qquad \mathbf{F}(\mathbf{q})^{-1} = \operatorname{diag}(\mathbf{q}) - \mathbf{q}\mathbf{q}^\top. \tag{9}
$$

*Proof.* From $\log p(\mathbf{c}|\mathbf{q}) = \sum_{k<K} c_k\log q_k + c_K\log\left(1 - \sum_{k<K} q_k\right)$ we get $s_k = \frac{c_k}{q_k} - \frac{c_K}{q_K}$. For a one-hot vector, $\mathbb{E}[c_k c_l] = \delta_{kl}\,q_k$ and $c_k c_K = 0$ for $k < K$, so

$$
F_{kl} = \frac{\mathbb{E}[c_k c_l]}{q_k q_l} - \frac{\mathbb{E}[c_k c_K]}{q_k q_K} - \frac{\mathbb{E}[c_K c_l]}{q_K q_l} + \frac{\mathbb{E}[c_K^2]}{q_K^2} = \frac{\delta_{kl}}{q_k} + \frac{1}{q_K}.
$$

For the inverse, multiply out and use $\mathbf{1}^\top\mathbf{q} = 1 - q_K$:

$$
\left(\operatorname{diag}(\mathbf{q})^{-1} + \frac{\mathbf{1}\mathbf{1}^\top}{q_K}\right)\left(\operatorname{diag}(\mathbf{q}) - \mathbf{q}\mathbf{q}^\top\right) = \mathbf{I}_{K-1} - \mathbf{1}\mathbf{q}^\top + \frac{\mathbf{1}\mathbf{q}^\top}{q_K} - \frac{1 - q_K}{q_K}\mathbf{1}\mathbf{q}^\top = \mathbf{I}_{K-1}. \qquad \blacksquare
$$

For $K = 2$, $\mathbf{F} = \frac{1}{q_1} + \frac{1}{q_2} = \frac{1}{q_1(1 - q_1)}$, which is Example 1.

**Example 6 (exponential families).** An exponential family has densities $p(x|\boldsymbol{\eta}) = h(x)\exp\left(\boldsymbol{\eta}^\top\mathbf{T}(x) - \psi(\boldsymbol{\eta})\right)$, with natural parameter $\boldsymbol{\eta}$, sufficient statistic $\mathbf{T}(x)$ and log-partition function $\psi$. Its score is $\mathbf{s}(\boldsymbol{\eta}|x) = \mathbf{T}(x) - \nabla\psi(\boldsymbol{\eta})$, so:

- by Proposition 2, $\mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}(X)] = \nabla\psi(\boldsymbol{\eta})$;
- by Property 7, $\mathbf{F}(\boldsymbol{\eta}) = \operatorname{Cov}_{\boldsymbol{\eta}}\left[\mathbf{T}(X)\right]$;
- by Property 8, $\mathbf{F}(\boldsymbol{\eta}) = -\mathbb{E}\left[\nabla^2_{\boldsymbol{\eta}}\log p\right] = \nabla^2\psi(\boldsymbol{\eta})$, because the Hessian of $\log p$ is the constant $-\nabla^2\psi(\boldsymbol{\eta})$.

The Bernoulli distribution is the case $T(x) = x$, $\eta = \log\frac{q}{1 - q}$ and $\psi(\eta) = \log(1 + e^\eta)$, which gives $F(\eta) = \psi''(\eta) = q(1 - q)$. This agrees with Example 1 through Property 3: $F(q) = F(\eta)\left(\frac{d\eta}{dq}\right)^2 = q(1 - q)\cdot\frac{1}{q^2(1 - q)^2} = \frac{1}{q(1 - q)}$.

## The Fisher information matrix as a metric

The motivation asked for a way to measure how much a distribution changes. The next theorem shows that, for small steps, the FIM does exactly that.

<aside>

**Theorem 1 (the FIM is the curvature of the KL divergence) [4, 5, 17].** Assume (R1)–(R5) and

- **(R6)** $\log p(x|\boldsymbol{\theta})$ is three times continuously differentiable in $\boldsymbol{\theta}$, and there are a neighbourhood $\mathcal{B}$ of $\boldsymbol{\theta}$ and a function $M(x)$ with $\mathbb{E}_{\boldsymbol{\theta}}[M(X)] < \infty$ such that $\lvert\partial_i\partial_j\partial_k\log p(x|\boldsymbol{\theta}')\rvert \le M(x)$ for all $i, j, k$ and all $\boldsymbol{\theta}' \in \mathcal{B}$.

Then, as $\boldsymbol{\delta} \to \mathbf{0}$,

$$
D_{\mathrm{KL}}\left(p_{\boldsymbol{\theta}} \,\|\, p_{\boldsymbol{\theta} + \boldsymbol{\delta}}\right) = \frac{1}{2}\,\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta})\,\boldsymbol{\delta} + O\left(\lVert\boldsymbol{\delta}\rVert_2^3\right). \tag{10}
$$

If, in addition, (R6) holds uniformly on a neighbourhood of $\boldsymbol{\theta}$ and $\mathbf{F}$ is continuous, the reverse divergence $D_{\mathrm{KL}}\left(p_{\boldsymbol{\theta} + \boldsymbol{\delta}} \,\|\, p_{\boldsymbol{\theta}}\right)$ has the same quadratic term, with a remainder $o\left(\lVert\boldsymbol{\delta}\rVert_2^2\right)$.

</aside>

<details>
<summary>Proof of Theorem 1</summary>

Fix $x$ and let $g(t) = \log p(x|\boldsymbol{\theta} + t\boldsymbol{\delta})$ for $t \in [0, 1]$, with $\boldsymbol{\delta}$ small enough that $\boldsymbol{\theta} + t\boldsymbol{\delta} \in \mathcal{B}$. Taylor's theorem with the Lagrange remainder gives $g(1) = g(0) + g'(0) + \frac{1}{2}g''(0) + \frac{1}{6}g'''(\tau)$ for some $\tau \in (0, 1)$, that is,

$$
\log p(x|\boldsymbol{\theta} + \boldsymbol{\delta}) = \log p(x|\boldsymbol{\theta}) + \boldsymbol{\delta}^\top\mathbf{s}(\boldsymbol{\theta}|x) + \frac{1}{2}\boldsymbol{\delta}^\top\nabla^2_{\boldsymbol{\theta}}\log p(x|\boldsymbol{\theta})\,\boldsymbol{\delta} + R(x),
$$

where $R(x) = \frac{1}{6}\sum_{i,j,k}\partial_i\partial_j\partial_k\log p(x|\boldsymbol{\theta} + \tau\boldsymbol{\delta})\,\delta_i\delta_j\delta_k$. Since $\lvert\delta_i\rvert \le \lVert\boldsymbol{\delta}\rVert_2$, (R6) gives $\lvert R(x)\rvert \le \frac{d^3}{6}M(x)\lVert\boldsymbol{\delta}\rVert_2^3$. Now take the expectation of $\log p(X|\boldsymbol{\theta}) - \log p(X|\boldsymbol{\theta} + \boldsymbol{\delta})$ under $p_{\boldsymbol{\theta}}$:

$$
\begin{align*}
D_{\mathrm{KL}}\left(p_{\boldsymbol{\theta}} \,\|\, p_{\boldsymbol{\theta} + \boldsymbol{\delta}}\right)
&= -\boldsymbol{\delta}^\top\,\mathbb{E}_{\boldsymbol{\theta}}[\mathbf{s}] - \frac{1}{2}\boldsymbol{\delta}^\top\,\mathbb{E}_{\boldsymbol{\theta}}\left[\nabla^2_{\boldsymbol{\theta}}\log p\right]\boldsymbol{\delta} - \mathbb{E}_{\boldsymbol{\theta}}[R] \\
&= 0 + \frac{1}{2}\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta})\,\boldsymbol{\delta} - \mathbb{E}_{\boldsymbol{\theta}}[R] && \text{(Proposition 2 and Property 8)}
\end{align*}
$$

and $\lvert\mathbb{E}_{\boldsymbol{\theta}}[R]\rvert \le \frac{d^3}{6}\mathbb{E}_{\boldsymbol{\theta}}[M]\,\lVert\boldsymbol{\delta}\rVert_2^3 = O(\lVert\boldsymbol{\delta}\rVert_2^3)$. This proves $(10)$.

For the reverse divergence, apply the same expansion with base point $\boldsymbol{\theta}' = \boldsymbol{\theta} + \boldsymbol{\delta}$ and step $-\boldsymbol{\delta}$: with uniform constants, $D_{\mathrm{KL}}(p_{\boldsymbol{\theta}'} \,\|\, p_{\boldsymbol{\theta}}) = \frac{1}{2}\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta} + \boldsymbol{\delta})\,\boldsymbol{\delta} + O(\lVert\boldsymbol{\delta}\rVert_2^3)$. Continuity of $\mathbf{F}$ gives $\boldsymbol{\delta}^\top\left(\mathbf{F}(\boldsymbol{\theta} + \boldsymbol{\delta}) - \mathbf{F}(\boldsymbol{\theta})\right)\boldsymbol{\delta} = o(\lVert\boldsymbol{\delta}\rVert_2^2)$. $\blacksquare$

</details>

The KL divergence is not symmetric, but to second order it is: both directions are governed by the same quadratic form. So $\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta})\boldsymbol{\delta}$ is (twice) the amount by which a small step $\boldsymbol{\delta}$ changes the distribution, measured in a way that has nothing to do with the coordinates. For the normal mean (Example 2), $\frac{1}{2}F\delta^2 = \frac{\delta^2}{2\sigma^2}$ is exactly the KL divergence of the motivation, with no remainder.

**Example 7 (Bernoulli near the boundary).** Take the same Euclidean step $\delta = 0.001$ in $q$ at three points:

| $q$ | $F(q) = \frac{1}{q(1 - q)}$ | $\frac{1}{2}F(q)\,\delta^2$ | exact $D_{\mathrm{KL}}(p_q \,\Vert\, p_{q + \delta})$ |
| --- | --- | --- | --- |
| $0.5$ | $4$ | $2.000 \times 10^{-6}$ | $2.000 \times 10^{-6}$ |
| $0.1$ | $11.11$ | $5.556 \times 10^{-6}$ | $5.523 \times 10^{-6}$ |
| $0.01$ | $101.0$ | $5.051 \times 10^{-5}$ | $4.740 \times 10^{-5}$ |

The same parameter step changes the distribution about $25$ times more at $q = 0.01$ than at $q = 0.5$ (about $24$ times with the exact values). The quadratic approximation is accurate as long as $\delta$ is small compared with $q$; with $\delta = 0.01$ at $q = 0.01$ it would overestimate the exact value ($3.12 \times 10^{-3}$) by about $60\%$.

### The Fisher–Rao metric

Theorem 1 suggests using $\mathbf{F}(\boldsymbol{\theta})$ to measure lengths. When $\mathbf{F}(\boldsymbol{\theta}) \succ \mathbf{0}$ on $\Theta$ and depends smoothly on $\boldsymbol{\theta}$, the inner product

$$
\langle\mathbf{u}, \mathbf{v}\rangle_{\boldsymbol{\theta}} = \mathbf{u}^\top\mathbf{F}(\boldsymbol{\theta})\,\mathbf{v}
$$

is a **Riemannian metric** on $\Theta$, the **Fisher–Rao metric** [11, 17]. The length of a smooth curve $\boldsymbol{\theta}(t)$, $t \in [a, b]$, is $\int_a^b\sqrt{\dot{\boldsymbol{\theta}}(t)^\top\mathbf{F}(\boldsymbol{\theta}(t))\,\dot{\boldsymbol{\theta}}(t)}\,dt$, and the Fisher–Rao distance between two distributions is the infimum of the lengths of the curves joining them.

**These lengths do not depend on the parameterization.** If $\boldsymbol{\theta}(t) = \varphi(\boldsymbol{\xi}(t))$, then $\dot{\boldsymbol{\theta}} = \mathbf{A}\dot{\boldsymbol{\xi}}$ by the chain rule, and by $(8)$,

$$
\dot{\boldsymbol{\theta}}^\top\mathbf{F}_{\boldsymbol{\theta}}\,\dot{\boldsymbol{\theta}} = \dot{\boldsymbol{\xi}}^\top\mathbf{A}^\top\mathbf{F}_{\boldsymbol{\theta}}\mathbf{A}\,\dot{\boldsymbol{\xi}} = \dot{\boldsymbol{\xi}}^\top\mathbf{F}_{\boldsymbol{\xi}}\,\dot{\boldsymbol{\xi}},
$$

so the integrand, and hence every length and distance, is the same in both coordinate systems. This is the multivariate version of the invariant quantity $I_X(\theta)\,d\theta^2$ found after Property 3.

**Example 8 (the Fisher–Rao distance between two coins).** Reparameterize the Bernoulli family by $q = \sin^2\phi$ with $\phi \in (0, \pi/2)$. Then $\frac{dq}{d\phi} = 2\sin\phi\cos\phi$, and Property 3 gives

$$
F(\phi) = \frac{(2\sin\phi\cos\phi)^2}{\sin^2\phi\,\cos^2\phi} = 4,
$$

a constant: in the coordinate $\phi$ the metric is Euclidean (up to the factor $4$). In one dimension, every curve from $q_1$ to $q_2$ must cover the interval between them, so the shortest one is the monotone path and

$$
d_{\mathrm{FR}}(q_1, q_2) = \left\lvert\int_{q_1}^{q_2}\sqrt{F(q)}\,dq\right\rvert = 2\left\lvert\arcsin\sqrt{q_2} - \arcsin\sqrt{q_1}\right\rvert.
$$

Thus $d_{\mathrm{FR}}(0.01, 0.02) \approx 0.0835$ while $d_{\mathrm{FR}}(0.50, 0.51) \approx 0.0200$: two coins that differ by $0.01$ in $q$ are about four times farther apart near the boundary than near the middle. Equal steps in $q$ are not equal steps between distributions, exactly as equal steps in latitude on a Mercator map are not equal distances on the Earth.

<img src="https://upload.wikimedia.org/wikipedia/commons/2/24/Tissot_indicatrix_world_map_Mercator_proj.svg" alt="Mercator projection of the world with Tissot's indicatrices of distortion" style="background:#fff; padding:8px;" />

*Figure 2. A Mercator map with Tissot's indicatrices. Every red circle has the same radius of 500 km on the Earth, yet the map coordinates draw them larger and larger toward the poles. Parameter coordinates distort distances between distributions in the same way: by Theorem 1, the parameters within a small KL radius $\varepsilon$ of $\boldsymbol{\theta}$ form approximately the ellipse $\{\boldsymbol{\delta} : \boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta})\boldsymbol{\delta} \le 2\varepsilon\}$, whose size and shape change from point to point. Source: Eric Gaba (Sting), [File:Tissot indicatrix world map Mercator proj.svg](https://commons.wikimedia.org/wiki/File:Tissot_indicatrix_world_map_Mercator_proj.svg), Wikimedia Commons, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*

**Why this metric and not another?** Čencov's theorem states that, on the probability distributions over a finite sample space, the Fisher–Rao metric is the only Riemannian metric (up to a constant factor) that is invariant under sufficient statistics, or more precisely under Markov embeddings [15, 16, 17]. We do not prove the uniqueness part here; it is the subject of [15] and [16]. The invariance part is Property 12(2): if $T$ is sufficient, $\mathbf{F}_T = \mathbf{F}_X$, so replacing the data by a sufficient statistic does not change any Fisher length.

## The natural gradient

We can now answer the question of the motivation: what is the direction of steepest descent when the length of a step is measured by the change of the distribution?

<aside>

**Definition (natural gradient) [1, 4].** Let $\mathcal{L}(\boldsymbol{\theta})$ be a differentiable loss and assume $\mathbf{F}(\boldsymbol{\theta}) \succ \mathbf{0}$. The natural gradient of $\mathcal{L}$ is

$$
\widetilde{\nabla}_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}) = \mathbf{F}(\boldsymbol{\theta})^{-1}\,\nabla_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}), \tag{11}
$$

and natural gradient descent is the iteration $\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta\,\mathbf{F}(\boldsymbol{\theta}_t)^{-1}\nabla_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}_t)$.

</aside>

### Steepest descent in the Fisher metric

<aside>

**Theorem 2 (steepest descent in a metric) [4].** Let $\mathbf{G} \succ \mathbf{0}$ be a symmetric matrix, $\mathbf{g} = \nabla \mathcal{L}(\boldsymbol{\theta}) \neq \mathbf{0}$ and $r > 0$. Among all steps with $\boldsymbol{\delta}^\top\mathbf{G}\boldsymbol{\delta} \le r^2$, the first-order change $\mathbf{g}^\top\boldsymbol{\delta}$ is minimized by the unique step

$$
\boldsymbol{\delta}^\star = -\,r\,\frac{\mathbf{G}^{-1}\mathbf{g}}{\sqrt{\mathbf{g}^\top\mathbf{G}^{-1}\mathbf{g}}}.
$$

</aside>

*Proof.* Let $\mathbf{G}^{1/2}$ be the symmetric positive definite square root of $\mathbf{G}$ and change variables to $\mathbf{u} = \mathbf{G}^{1/2}\boldsymbol{\delta}$. The constraint becomes $\lVert\mathbf{u}\rVert_2 \le r$, and the objective becomes $\mathbf{g}^\top\mathbf{G}^{-1/2}\mathbf{u} = (\mathbf{G}^{-1/2}\mathbf{g})^\top\mathbf{u}$. By Proposition 1, the unique minimizer is $\mathbf{u}^\star = -r\,\mathbf{G}^{-1/2}\mathbf{g}/\lVert\mathbf{G}^{-1/2}\mathbf{g}\rVert_2$. Since $\lVert\mathbf{G}^{-1/2}\mathbf{g}\rVert_2^2 = \mathbf{g}^\top\mathbf{G}^{-1}\mathbf{g}$, going back with $\boldsymbol{\delta}^\star = \mathbf{G}^{-1/2}\mathbf{u}^\star$ gives the formula. $\blacksquare$

Amari states this result as Theorem 1 of [4], for a general Riemannian metric $\mathbf{G}(\boldsymbol{\theta})$.

With $\mathbf{G} = \mathbf{I}_d$ we recover ordinary gradient descent (Proposition 1). With $\mathbf{G} = \mathbf{F}(\boldsymbol{\theta})$ and $r^2 = 2\varepsilon$, the constraint $\frac{1}{2}\boldsymbol{\delta}^\top\mathbf{F}\boldsymbol{\delta} \le \varepsilon$ is, by Theorem 1, the constraint $D_{\mathrm{KL}}(p_{\boldsymbol{\theta}} \,\|\, p_{\boldsymbol{\theta} + \boldsymbol{\delta}}) \le \varepsilon$ up to terms of order $\lVert\boldsymbol{\delta}\rVert_2^3$, and the optimal step is

$$
\boldsymbol{\delta}^\star = -\sqrt{\frac{2\varepsilon}{\nabla \mathcal{L}^\top\mathbf{F}^{-1}\nabla \mathcal{L}}}\;\mathbf{F}^{-1}\nabla \mathcal{L}.
$$

The natural gradient is therefore the direction that decreases the loss fastest **per unit of KL divergence**: it is the steepest-descent direction in the space of distributions, not in the space of coordinates.

<aside>

**Proposition 3 (natural gradient as a KL-penalized step).** For $\eta > 0$ and $\mathbf{F} \succ \mathbf{0}$,

$$
\underset{\boldsymbol{\delta}}{\arg\min}\left\{\nabla \mathcal{L}^\top\boldsymbol{\delta} + \frac{1}{\eta}\cdot\frac{1}{2}\boldsymbol{\delta}^\top\mathbf{F}\boldsymbol{\delta}\right\} = -\eta\,\mathbf{F}^{-1}\nabla \mathcal{L}.
$$

</aside>

*Proof.* The objective is a strictly convex quadratic in $\boldsymbol{\delta}$ (its Hessian $\mathbf{F}/\eta$ is positive definite), so its unique minimizer is the zero of its gradient: $\nabla \mathcal{L} + \frac{1}{\eta}\mathbf{F}\boldsymbol{\delta} = \mathbf{0}$, that is, $\boldsymbol{\delta} = -\eta\mathbf{F}^{-1}\nabla \mathcal{L}$. $\blacksquare$

Since $\frac{1}{2}\boldsymbol{\delta}^\top\mathbf{F}\boldsymbol{\delta} \approx D_{\mathrm{KL}}$, a natural gradient step with learning rate $\eta$ minimizes the linearized loss plus $\frac{1}{\eta}$ times the KL divergence from the current distribution. Replacing $\mathbf{F}$ by $\mathbf{I}_d$ gives the same statement for ordinary gradient descent, with the Euclidean penalty $\frac{1}{2\eta}\lVert\boldsymbol{\delta}\rVert_2^2$.

### Invariance to the parameterization

<aside>

**Theorem 3 (parameterization invariance) [4, 5, 24].** Let $\boldsymbol{\theta} = \varphi(\boldsymbol{\xi})$ with $\varphi$ twice continuously differentiable and invertible Jacobian $\mathbf{A} = \frac{\partial\boldsymbol{\theta}}{\partial\boldsymbol{\xi}}$, and let $\tilde{\mathcal{L}}(\boldsymbol{\xi}) = \mathcal{L}(\varphi(\boldsymbol{\xi}))$.

1. The natural gradients in the two coordinate systems are related by $\mathbf{A}\,\widetilde{\nabla}_{\boldsymbol{\xi}}\tilde{\mathcal{L}} = \widetilde{\nabla}_{\boldsymbol{\theta}} \mathcal{L}$.
2. If $\boldsymbol{\xi}(t)$ follows the natural gradient flow $\dot{\boldsymbol{\xi}} = -\widetilde{\nabla}_{\boldsymbol{\xi}}\tilde{\mathcal{L}}$, then $\boldsymbol{\theta}(t) = \varphi(\boldsymbol{\xi}(t))$ follows $\dot{\boldsymbol{\theta}} = -\widetilde{\nabla}_{\boldsymbol{\theta}} \mathcal{L}$.
3. One step of size $\eta$ in $\boldsymbol{\xi}$, mapped to $\boldsymbol{\theta}$, agrees with one step in $\boldsymbol{\theta}$ up to second order: $\varphi\left(\boldsymbol{\xi} - \eta\,\widetilde{\nabla}_{\boldsymbol{\xi}}\tilde{\mathcal{L}}\right) = \boldsymbol{\theta} - \eta\,\widetilde{\nabla}_{\boldsymbol{\theta}} \mathcal{L} + O(\eta^2)$.

</aside>

*Proof.* (1) The chain rule gives $\nabla_{\boldsymbol{\xi}}\tilde{\mathcal{L}} = \mathbf{A}^\top\nabla_{\boldsymbol{\theta}} \mathcal{L}$, and $(8)$ gives $\mathbf{F}_{\boldsymbol{\xi}} = \mathbf{A}^\top\mathbf{F}_{\boldsymbol{\theta}}\mathbf{A}$. Hence

$$
\mathbf{A}\,\widetilde{\nabla}_{\boldsymbol{\xi}}\tilde{\mathcal{L}} = \mathbf{A}\left(\mathbf{A}^\top\mathbf{F}_{\boldsymbol{\theta}}\mathbf{A}\right)^{-1}\mathbf{A}^\top\nabla_{\boldsymbol{\theta}} \mathcal{L} = \mathbf{A}\mathbf{A}^{-1}\mathbf{F}_{\boldsymbol{\theta}}^{-1}\mathbf{A}^{-\top}\mathbf{A}^\top\nabla_{\boldsymbol{\theta}} \mathcal{L} = \mathbf{F}_{\boldsymbol{\theta}}^{-1}\nabla_{\boldsymbol{\theta}} \mathcal{L}.
$$

(2) By the chain rule and (1), $\dot{\boldsymbol{\theta}} = \mathbf{A}\dot{\boldsymbol{\xi}} = -\mathbf{A}\,\widetilde{\nabla}_{\boldsymbol{\xi}}\tilde{\mathcal{L}} = -\widetilde{\nabla}_{\boldsymbol{\theta}} \mathcal{L}$.

(3) A first-order Taylor expansion of $\varphi$ with a second-order remainder gives $\varphi(\boldsymbol{\xi} + \boldsymbol{\Delta}) = \varphi(\boldsymbol{\xi}) + \mathbf{A}\boldsymbol{\Delta} + O(\lVert\boldsymbol{\Delta}\rVert_2^2)$. With $\boldsymbol{\Delta} = -\eta\,\widetilde{\nabla}_{\boldsymbol{\xi}}\tilde{\mathcal{L}}$ and (1), this is $\boldsymbol{\theta} - \eta\,\widetilde{\nabla}_{\boldsymbol{\theta}} \mathcal{L} + O(\eta^2)$. $\blacksquare$

For the ordinary gradient, $\mathbf{A}\nabla_{\boldsymbol{\xi}}\tilde{\mathcal{L}} = \mathbf{A}\mathbf{A}^\top\nabla_{\boldsymbol{\theta}} \mathcal{L}$, which differs from $\nabla_{\boldsymbol{\theta}} \mathcal{L}$ unless $\mathbf{A}\mathbf{A}^\top = \mathbf{I}_d$ (for instance, a rotation). Part 3 is an important caveat: the invariance is exact for the continuous-time flow and for infinitesimal steps, but a practical algorithm with a finite learning rate is invariant only up to $O(\eta^2)$, and the error depends on how curved $\varphi$ is [5] (Section 12).

**Example 9 (Problem 2, solved).** Return to the normal spread, with $F(\sigma) = \frac{2}{\sigma^2}$ and $F(v) = \frac{1}{2v^2}$ (Example 4). For the loss $\mathcal{L} = -\log p(x|\cdot)$,

$$
-F(\sigma)^{-1}\frac{\partial \mathcal{L}}{\partial\sigma} = \frac{\sigma^2}{2}\cdot\frac{(x - m)^2 - \sigma^2}{\sigma^3} = \frac{(x - m)^2 - \sigma^2}{2\sigma}, \qquad -F(v)^{-1}\frac{\partial \mathcal{L}}{\partial v} = 2v^2\cdot\frac{(x - m)^2 - v}{2v^2} = (x - m)^2 - v.
$$

A natural step $\Delta v = \eta\left((x - m)^2 - \sigma^2\right)$ in $v$ corresponds to $\Delta\sigma \approx \frac{\Delta v}{2\sigma} = \eta\,\frac{(x - m)^2 - \sigma^2}{2\sigma}$, which is exactly the natural step computed directly in $\sigma$. The factor $\frac{1}{4\sigma^2}$ of the motivation has disappeared, as Theorem 3 predicts.

**Example 10 (natural steps do not explode).** Ordinary gradients of a log-likelihood scale with the inverse of the "width" of the distribution, natural gradients do not:

- **Normal mean.** $\frac{\partial}{\partial m}\log p(x|m) = \frac{x - m}{\sigma^2}$, while $F(m)^{-1}\frac{\partial}{\partial m}\log p = x - m$. With $\sigma = 10^{-2}$ the ordinary gradient is $10^4(x - m)$ and a step overshoots by orders of magnitude; with $\sigma = 10^2$ it is $10^{-4}(x - m)$ and the mean barely moves. The natural gradient $x - m$ does not depend on $\sigma$ at all.
- **Bernoulli near the boundary.** For an observation $c = 1$, the ordinary gradient of $\log p(c|q)$ is $\frac{c - q}{q(1 - q)} = \frac{1}{q}$, and the natural gradient is $q(1 - q)\cdot\frac{c - q}{q(1 - q)} = c - q$:

| $q$ | ordinary gradient $\frac{c - q}{q(1 - q)}$ | natural gradient $c - q$ |
| --- | --- | --- |
| $0.5$ | $2$ | $0.5$ |
| $0.1$ | $10$ | $0.9$ |
| $0.01$ | $100$ | $0.99$ |
| $0.001$ | $1000$ | $0.999$ |

With $\eta = 0.1$ at $q = 0.01$, an ordinary step gives $q = 0.01 + 0.1 \cdot 100 = 10.01$, which is not a probability. A natural step gives $q + \eta(c - q) = (1 - \eta)\,q + \eta\,c$, a convex combination of $q$ and $c \in \{0, 1\}$, so it stays in $[0, 1]$ for every $\eta \in [0, 1]$.

### Natural gradient, Newton's method and Gauss–Newton

<aside>

**Proposition 4 (natural gradient and Newton's method).** Let $\mathcal{L}_n(\boldsymbol{\theta}) = -\frac{1}{n}\sum_{i=1}^{n}\log p(X_i|\boldsymbol{\theta})$ with $X_i$ i.i.d. from $p_{\boldsymbol{\theta}_0}$, and assume $\mathbb{E}_{\boldsymbol{\theta}_0}\left[\lvert\partial_i\partial_j\log p(X|\boldsymbol{\theta}_0)\rvert\right] < \infty$. Then, almost surely,

$$
\nabla^2 \mathcal{L}_n(\boldsymbol{\theta}_0) \to \mathbf{F}(\boldsymbol{\theta}_0) \quad \text{as } n \to \infty.
$$

</aside>

*Proof.* $\nabla^2 \mathcal{L}_n(\boldsymbol{\theta}_0) = \frac{1}{n}\sum_{i}\left(-\nabla^2\log p(X_i|\boldsymbol{\theta}_0)\right)$ is an average of i.i.d. integrable matrices. By the strong law of large numbers [6] (Section 5.5), applied entry by entry, it converges almost surely to $-\mathbb{E}_{\boldsymbol{\theta}_0}\left[\nabla^2\log p\right]$, which equals $\mathbf{F}(\boldsymbol{\theta}_0)$ by Property 8. $\blacksquare$

Near the true parameter of a correctly specified model and with plenty of data, the natural gradient step $\mathbf{F}^{-1}\nabla \mathcal{L}_n$ is therefore close to the Newton step $(\nabla^2 \mathcal{L}_n)^{-1}\nabla \mathcal{L}_n$. The two differ elsewhere, and the difference is in favour of the FIM: it is always positive semidefinite (Property 7), whereas the Hessian of $\mathcal{L}_n$ can be indefinite far from the optimum, and it depends only on the model, not on the particular sample.

**Supervised learning.** For a conditional model $p(y|x, \boldsymbol{\theta})$, the inputs come from the data distribution, which does not depend on $\boldsymbol{\theta}$. The score of the pair $(x, y)$ is then $\nabla_{\boldsymbol{\theta}}\log p(y|x, \boldsymbol{\theta})$, and the FIM averages over inputs from the data and over outputs from the *model*: $\mathbf{F}(\boldsymbol{\theta}) = \mathbb{E}_{x}\,\mathbb{E}_{y \sim p(\cdot|x, \boldsymbol{\theta})}\left[\nabla_{\boldsymbol{\theta}}\log p\,\nabla_{\boldsymbol{\theta}}\log p^\top\right]$.

<aside>

**Proposition 5 (Fisher = generalized Gauss–Newton) [5, 19].** Let the network output be $\mathbf{z} = f(x, \boldsymbol{\theta}) \in \mathbb{R}^k$ with Jacobian $\mathbf{J}_x = \frac{\partial f(x, \boldsymbol{\theta})}{\partial\boldsymbol{\theta}} \in \mathbb{R}^{k \times d}$, and let the output distribution be an exponential family in $\mathbf{z}$: $p(y|x, \boldsymbol{\theta}) = h(y)\exp\left(\mathbf{z}^\top\mathbf{T}(y) - \psi(\mathbf{z})\right)$. With the loss $\ell(y, \mathbf{z}) = -\log p(y|x, \boldsymbol{\theta})$,

$$
\mathbf{F}(\boldsymbol{\theta}) = \mathbb{E}_{x}\left[\mathbf{J}_x^\top\,\nabla^2\psi(\mathbf{z})\,\mathbf{J}_x\right] = \mathbb{E}_{x}\left[\mathbf{J}_x^\top\,\nabla^2_{\mathbf{z}}\ell(y, \mathbf{z})\,\mathbf{J}_x\right],
$$

and the right-hand side is the generalized Gauss–Newton matrix of the loss.

</aside>

*Proof.* By the chain rule, $\nabla_{\boldsymbol{\theta}}\log p(y|x, \boldsymbol{\theta}) = \mathbf{J}_x^\top\left(\mathbf{T}(y) - \nabla\psi(\mathbf{z})\right)$. For a fixed $x$, Example 6 gives $\mathbb{E}_{y}\left[(\mathbf{T} - \nabla\psi)(\mathbf{T} - \nabla\psi)^\top\right] = \operatorname{Cov}(\mathbf{T}) = \nabla^2\psi(\mathbf{z})$, so $\mathbb{E}_{y}\left[\nabla\log p\,\nabla\log p^\top\right] = \mathbf{J}_x^\top\nabla^2\psi(\mathbf{z})\mathbf{J}_x$; averaging over $x$ gives the first equality. For the second, $\ell(y, \mathbf{z}) = \psi(\mathbf{z}) - \mathbf{z}^\top\mathbf{T}(y) - \log h(y)$, whose Hessian in $\mathbf{z}$ is $\nabla^2\psi(\mathbf{z})$, whatever the value of $y$. $\blacksquare$

Section 9.2 of [5] discusses this equivalence and its limits in detail. It covers the two most common losses: the squared error (a normal output with fixed variance $\sigma^2$, where $\nabla^2\psi = \mathbf{I}_k/\sigma^2$) and the softmax cross-entropy ($\mathbf{z}$ are the logits, and $\nabla^2\psi = \operatorname{diag}(\mathbf{q}) - \mathbf{q}\mathbf{q}^\top$). For the logits, $\nabla^2\psi$ is singular, in agreement with Property 11, which is one reason why practical methods add damping (see below).

**True Fisher versus empirical Fisher.** In practice it is tempting to replace the model's outputs by the observed labels and use the **empirical Fisher**

$$
\widehat{\mathbf{F}}_{\mathrm{emp}}(\boldsymbol{\theta}) = \frac{1}{n}\sum_{i=1}^{n}\nabla_{\boldsymbol{\theta}}\log p(y_i|x_i, \boldsymbol{\theta})\,\nabla_{\boldsymbol{\theta}}\log p(y_i|x_i, \boldsymbol{\theta})^\top,
$$

because it reuses the per-example gradients that are already computed. It is not the FIM in general [5] (Section 11), [18].

<aside>

**Proposition 6 (when the empirical Fisher is the Fisher).** Let $\widehat{\mathbf{F}}(\boldsymbol{\theta}) = \frac{1}{n}\sum_{i}\mathbb{E}_{y \sim p(\cdot|x_i, \boldsymbol{\theta})}\left[\nabla\log p\,\nabla\log p^\top\right]$ be the FIM on the observed inputs. If the labels are generated by the model at $\boldsymbol{\theta}$, that is, $y_i \sim p(\cdot|x_i, \boldsymbol{\theta})$ independently, then $\mathbb{E}\left[\widehat{\mathbf{F}}_{\mathrm{emp}}(\boldsymbol{\theta})\right] = \widehat{\mathbf{F}}(\boldsymbol{\theta})$. In general, the two can be very different.

</aside>

*Proof.* The first claim is linearity of expectation: each term of $\widehat{\mathbf{F}}_{\mathrm{emp}}$ has expectation $\mathbb{E}_{y \sim p(\cdot|x_i, \boldsymbol{\theta})}\left[\nabla\log p\,\nabla\log p^\top\right]$. For the second claim, take linear regression with the model $y \sim \mathcal{N}(\boldsymbol{\theta}^\top\mathbf{x}, \sigma^2)$, whose score is $\frac{(y - \boldsymbol{\theta}^\top\mathbf{x})\,\mathbf{x}}{\sigma^2}$. Under the model, $\mathbb{E}[(y - \boldsymbol{\theta}^\top\mathbf{x})^2] = \sigma^2$, so

$$
\widehat{\mathbf{F}}(\boldsymbol{\theta}) = \frac{1}{n\sigma^2}\sum_{i=1}^{n}\mathbf{x}_i\mathbf{x}_i^\top, \qquad \widehat{\mathbf{F}}_{\mathrm{emp}}(\boldsymbol{\theta}) = \frac{1}{n\sigma^4}\sum_{i=1}^{n} r_i^2\,\mathbf{x}_i\mathbf{x}_i^\top, \quad r_i = y_i - \boldsymbol{\theta}^\top\mathbf{x}_i.
$$

The true Fisher does not depend on the residuals, but the empirical Fisher scales with them. When the model fits the training data closely, all $r_i$ are small, the empirical Fisher tends to $\mathbf{0}$, and preconditioning with its inverse blows the step up, while the true Fisher stays $\frac{1}{n\sigma^2}\sum_i\mathbf{x}_i\mathbf{x}_i^\top$. $\blacksquare$

Kunstner et al. [18] give further examples in which the empirical Fisher distorts the steps of natural gradient descent.

### Fisher efficiency

Amari proved that online natural gradient learning with learning rate $\eta_t = 1/t$ is **Fisher efficient**: asymptotically, its estimate has the covariance $\frac{1}{t}\mathbf{F}^{-1}$ of the Cramér–Rao bound, like the MLE [4] (Theorem 2). The simplest case can be checked by hand.

<aside>

**Proposition 7 (online natural gradient for the normal mean).** Let $X_1, X_2, \dots$ be i.i.d. $\mathcal{N}(m^\star, \sigma^2)$ with $\sigma$ known. Starting from any $m_0$, update $m_t = m_{t-1} + \frac{1}{t}\,\widetilde{\nabla}_m\log p(X_t|m_{t-1})$. Then $m_t = \frac{1}{t}\sum_{i=1}^{t} X_i$ for every $t \ge 1$, so $m_t$ is unbiased for $m^\star$ with variance $\frac{\sigma^2}{t} = \frac{1}{t\,I_X(m^\star)}$, the Cramér–Rao bound.

</aside>

*Proof.* By Example 10, $\widetilde{\nabla}_m\log p(x|m) = x - m$, so $m_t = m_{t-1} + \frac{1}{t}(X_t - m_{t-1}) = \frac{t - 1}{t}m_{t-1} + \frac{1}{t}X_t$. For $t = 1$ this gives $m_1 = X_1$, whatever $m_0$ was. If $m_{t-1} = \frac{1}{t-1}\sum_{i<t}X_i$, then $m_t = \frac{1}{t}\sum_{i<t}X_i + \frac{1}{t}X_t = \frac{1}{t}\sum_{i\le t}X_i$, which completes the induction. The mean and variance follow, and $\frac{\sigma^2}{t} = \frac{1}{t\,I_X(m^\star)}$ by Example 2 and Property 5. $\blacksquare$

With the ordinary gradient $\frac{x - m}{\sigma^2}$ and the same learning rate, $m_1 = m_0 + \frac{X_1 - m_0}{\sigma^2}$, which is not even an average of the data unless $\sigma = 1$.

### The natural gradient in practice

The definition $(11)$ is simple, but $\mathbf{F}$ is a $d \times d$ matrix: storing it costs $O(d^2)$ memory and solving a linear system with it costs $O(d^3)$ operations, which is impossible for a network with millions of parameters [5] (Sections 9–10). Practical methods therefore approximate it (see [2] for a survey):

- **Damping.** Use $(\mathbf{F} + \lambda\mathbf{I}_d)^{-1}\nabla \mathcal{L}$ with $\lambda > 0$. By Proposition 3 with $\mathbf{F}$ replaced by $\mathbf{F} + \lambda\mathbf{I}_d$, this is the step that minimizes the linearized loss plus the penalty $\frac{1}{\eta}\cdot\frac{1}{2}\boldsymbol{\delta}^\top\mathbf{F}\boldsymbol{\delta} + \frac{\lambda}{2\eta}\lVert\boldsymbol{\delta}\rVert_2^2$, a mix of the KL penalty and the Euclidean one. It also makes the matrix invertible when $\mathbf{F}$ is singular [5] (Section 10).
- **Matrix-free solvers.** Products $\mathbf{F}\mathbf{v}$ can be computed without forming $\mathbf{F}$, and the conjugate gradient method solves $\mathbf{F}\boldsymbol{\delta} = \nabla \mathcal{L}$ with such products only [5] (Section 9.1). Trust region policy optimization (TRPO) uses this approach with an explicit KL constraint, as in Theorem 2 [22].
- **Structured approximations.** K-FAC approximates each layer's block of the FIM by a Kronecker product of two small matrices, which are cheap to invert [20].
- **Reinforcement learning.** The natural policy gradient applies $(11)$ to the parameters of a policy [21].

## From the natural gradient to black-box optimization

This post is part of a series on black-box optimization, where we want to minimize a function $f$ that we can only evaluate: no formula and no gradient. Natural gradient methods enter through a *search distribution* $p(x|\boldsymbol{\theta})$ that generates candidate solutions. Instead of $f$ itself, they maximize the expected utility

$$
J(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\theta}}\left[W(X)\right] = \int_{\mathcal{X}} W(x)\,p(x|\boldsymbol{\theta})\,d\mu(x),
$$

where $W$ is a utility, for example $W = -f$, or a weight that depends on the rank of $f(x)$ among the sampled points [24]. If the distribution concentrates on good points, $J$ becomes large.

<aside>

**Proposition 8 (log-likelihood trick).** If $W(x)\,p(x|\boldsymbol{\theta})$ satisfies the conditions of the first fact, then for every constant $b$,

$$
\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\theta}}\left[W(X)\,\mathbf{s}(\boldsymbol{\theta}|X)\right] = \mathbb{E}_{\boldsymbol{\theta}}\left[\left(W(X) - b\right)\mathbf{s}(\boldsymbol{\theta}|X)\right].
$$

</aside>

*Proof.* By the first and second facts, $\nabla J = \int W\,\nabla p\,d\mu = \int W\,p\,\mathbf{s}\,d\mu = \mathbb{E}_{\boldsymbol{\theta}}[W\mathbf{s}]$. Subtracting $b$ changes nothing, because $\mathbb{E}_{\boldsymbol{\theta}}[b\,\mathbf{s}] = b\,\mathbb{E}_{\boldsymbol{\theta}}[\mathbf{s}] = \mathbf{0}$ by Proposition 2. $\blacksquare$

The gradient requires values of $W$ only, never its derivative, so it can be estimated from samples $x_1, \dots, x_\lambda \sim p_{\boldsymbol{\theta}}$ by $\frac{1}{\lambda}\sum_{i}W(x_i)\,\mathbf{s}(\boldsymbol{\theta}|x_i)$. Natural evolution strategies (NES) multiply this estimate by $\mathbf{F}(\boldsymbol{\theta})^{-1}$ [23]. For exponential families the natural gradient takes a remarkably simple form.

<aside>

**Lemma 1 (natural gradient in expectation parameters) [24, 25].** Let $p(x|\boldsymbol{\eta}) = h(x)\exp\left(\boldsymbol{\eta}^\top\mathbf{T}(x) - \psi(\boldsymbol{\eta})\right)$ with $\nabla^2\psi(\boldsymbol{\eta}) \succ \mathbf{0}$, and parameterize the family by its expectation parameter $\bar{\mathbf{T}} = \mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}(X)] = \nabla\psi(\boldsymbol{\eta})$. Then

$$
\widetilde{\nabla}_{\bar{\mathbf{T}}}\log p(x) = \mathbf{T}(x) - \bar{\mathbf{T}}, \qquad \text{hence} \qquad \widetilde{\nabla}_{\bar{\mathbf{T}}} J = \mathbb{E}\left[W(X)\left(\mathbf{T}(X) - \bar{\mathbf{T}}\right)\right].
$$

</aside>

*Proof.*

1. By Example 6, $\nabla_{\boldsymbol{\eta}}\log p = \mathbf{T}(x) - \bar{\mathbf{T}}$ and $\mathbf{F}(\boldsymbol{\eta}) = \nabla^2\psi(\boldsymbol{\eta})$.
2. The map $\boldsymbol{\eta} \mapsto \bar{\mathbf{T}} = \nabla\psi(\boldsymbol{\eta})$ has Jacobian $\nabla^2\psi(\boldsymbol{\eta}) = \mathbf{F}(\boldsymbol{\eta})$, which is invertible, so the inverse map has Jacobian $\mathbf{A} = \frac{\partial\boldsymbol{\eta}}{\partial\bar{\mathbf{T}}} = \mathbf{F}(\boldsymbol{\eta})^{-1}$.
3. By Property 10, $\mathbf{F}(\bar{\mathbf{T}}) = \mathbf{A}^\top\mathbf{F}(\boldsymbol{\eta})\mathbf{A} = \mathbf{F}(\boldsymbol{\eta})^{-1}$ and $\nabla_{\bar{\mathbf{T}}}\log p = \mathbf{A}^\top(\mathbf{T}(x) - \bar{\mathbf{T}}) = \mathbf{F}(\boldsymbol{\eta})^{-1}(\mathbf{T}(x) - \bar{\mathbf{T}})$.
4. Therefore $\widetilde{\nabla}_{\bar{\mathbf{T}}}\log p = \mathbf{F}(\bar{\mathbf{T}})^{-1}\nabla_{\bar{\mathbf{T}}}\log p = \mathbf{F}(\boldsymbol{\eta})\,\mathbf{F}(\boldsymbol{\eta})^{-1}(\mathbf{T}(x) - \bar{\mathbf{T}}) = \mathbf{T}(x) - \bar{\mathbf{T}}$.

For $J$, Proposition 8 and the linearity of $\mathbf{F}(\bar{\mathbf{T}})^{-1}$ give $\widetilde{\nabla}_{\bar{\mathbf{T}}} J = \mathbf{F}(\bar{\mathbf{T}})^{-1}\mathbb{E}[W\,\nabla_{\bar{\mathbf{T}}}\log p] = \mathbb{E}[W\,\widetilde{\nabla}_{\bar{\mathbf{T}}}\log p]$. $\blacksquare$

A natural gradient step in expectation parameters simply **moves the parameter toward the statistics of the samples**, weighted by their utility. There is no division by a variance or a probability, and no constant that depends on the coordinates.

<aside>

**Corollary 1 (Gaussian and categorical search distributions).**

- **Categorical** (one variable with $K$ classes, last class dropped): $\mathbf{T}(\mathbf{c}) = (c_1, \dots, c_{K-1})$ and $\bar{\mathbf{T}} = \mathbf{q}$, so $\widetilde{\nabla}_{\mathbf{q}}\log p(\mathbf{c}|\mathbf{q}) = \mathbf{c} - \mathbf{q}$.
- **Gaussian** $\mathcal{N}(\mathbf{m}, \mathbf{C})$: in the coordinates $(\mathbf{m}, \mathbf{C})$,

$$
\widetilde{\nabla}_{\mathbf{m}}\log p(\mathbf{x}) = \mathbf{x} - \mathbf{m}, \qquad \widetilde{\nabla}_{\mathbf{C}}\log p(\mathbf{x}) = (\mathbf{x} - \mathbf{m})(\mathbf{x} - \mathbf{m})^\top - \mathbf{C}.
$$

</aside>

*Proof.* The categorical case is Lemma 1 with $\mathbb{E}[c_k] = q_k$; it can also be checked directly from $(9)$: the $k$-th entry of $\left(\operatorname{diag}(\mathbf{q}) - \mathbf{q}\mathbf{q}^\top\right)\mathbf{s}$ with $s_l = \frac{c_l}{q_l} - \frac{c_K}{q_K}$ equals $c_k - q_k$, using $\sum_{l<K}c_l = 1 - c_K$. For the Gaussian, $\mathbf{T}(\mathbf{x}) = (\mathbf{x}, \mathbf{x}\mathbf{x}^\top)$ and $\bar{\mathbf{T}} = (\mathbf{m}, \mathbf{C} + \mathbf{m}\mathbf{m}^\top)$, where a symmetric matrix is identified with its entries on and above the diagonal so that the FIM is invertible; so Lemma 1 gives the natural gradient $(\mathbf{x} - \mathbf{m},\ \mathbf{x}\mathbf{x}^\top - \mathbf{C} - \mathbf{m}\mathbf{m}^\top)$ in expectation coordinates. By Theorem 3(1), the natural gradient is a tangent vector and is mapped to new coordinates by the Jacobian. With $\mathbf{C} = \bar{\mathbf{T}}_2 - \bar{\mathbf{T}}_1\bar{\mathbf{T}}_1^\top$, a tangent vector $(\delta\mathbf{m}, \delta\bar{\mathbf{T}}_2)$ maps to $\delta\mathbf{C} = \delta\bar{\mathbf{T}}_2 - \delta\mathbf{m}\,\mathbf{m}^\top - \mathbf{m}\,\delta\mathbf{m}^\top$, so

$$
\delta\mathbf{C} = \mathbf{x}\mathbf{x}^\top - \mathbf{C} - \mathbf{m}\mathbf{m}^\top - (\mathbf{x} - \mathbf{m})\,\mathbf{m}^\top - \mathbf{m}\,(\mathbf{x} - \mathbf{m})^\top = (\mathbf{x} - \mathbf{m})(\mathbf{x} - \mathbf{m})^\top - \mathbf{C}. \qquad \blacksquare
$$

With samples $x_1, \dots, x_\lambda$ and weights $w_i = W(x_i)/\lambda$, the Monte Carlo natural gradient steps are

$$
\mathbf{m} \leftarrow \mathbf{m} + \eta\sum_{i=1}^{\lambda} w_i\,(\mathbf{x}_i - \mathbf{m}), \qquad \mathbf{C} \leftarrow \mathbf{C} + \eta\sum_{i=1}^{\lambda} w_i\left((\mathbf{x}_i - \mathbf{m})(\mathbf{x}_i - \mathbf{m})^\top - \mathbf{C}\right), \qquad \mathbf{q} \leftarrow \mathbf{q} + \eta\sum_{i=1}^{\lambda} w_i\,(\mathbf{c}_i - \mathbf{q}).
$$

These are the building blocks of several well-known algorithms:

- with rank-based weights, the first two updates are, up to the separate step size $\sigma$ that CMA-ES maintains, its mean update and its rank-$\mu$ covariance update, which is how Akimoto et al. showed that CMA-ES performs natural gradient steps [25, 26];
- the information-geometric optimization (IGO) framework derives such updates in general and chooses quantile-based weights $W$, which makes the algorithms invariant to monotone transformations of $f$ [24];
- the categorical update is used by ASNG for neural architecture search [27];
- CatCMA combines the Gaussian and the categorical updates for mixed continuous and categorical variables; by Property 9(2), the FIM of the product distribution is block-diagonal, so the two natural gradients can be computed separately [28].

We will study these algorithms in detail in the next posts of the series.

## Summary

| Object | Formula | Key facts |
| --- | --- | --- |
| Score | $\mathbf{s}(\boldsymbol{\theta}\mid x) = \nabla_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta})$ | mean zero (Proposition 2) |
| Fisher information | $I_X(\theta) = \mathbb{E}_{\theta}[s^2] = -\mathbb{E}_{\theta}\left[\frac{d^2}{d\theta^2}\log p\right]$ | additive, sets the Cramér–Rao bound (Properties 1–5) |
| Fisher information matrix | $\mathbf{F}(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\theta}}[\mathbf{s}\mathbf{s}^\top] = -\mathbb{E}_{\boldsymbol{\theta}}[\nabla^2\log p]$ | covariance of the score, $\mathbf{A}^\top\mathbf{F}\mathbf{A}$ under reparameterization (Properties 7–12) |
| Fisher–Rao metric | $D_{\mathrm{KL}}(p_{\boldsymbol{\theta}} \,\Vert\, p_{\boldsymbol{\theta} + \boldsymbol{\delta}}) \approx \frac{1}{2}\boldsymbol{\delta}^\top\mathbf{F}\boldsymbol{\delta}$ | coordinate-free lengths (Theorem 1) |
| Natural gradient | $\widetilde{\nabla} \mathcal{L} = \mathbf{F}^{-1}\nabla \mathcal{L}$ | steepest descent per unit of KL, invariant to the parameterization (Theorems 2–3) |

The ordinary gradient answers the question "which change of the *coordinates* decreases the loss fastest?". The natural gradient answers the question we actually care about: "which change of the *distribution* decreases the loss fastest?". The Fisher information matrix is the bridge between the two.

## References

1. Roger Grosse, CSC2541 Lecture 5, Natural Gradient. Available at [Lecture 5, Natural Gradient](https://csc2541-f17.github.io/slides/lec05a.pdf).
2. Rajesh Shrestha, "Natural Gradient Methods: Perspectives, Efficient-Scalable Approximations, and Analysis", arXiv:2303.05473, 2023, [link](https://arxiv.org/abs/2303.05473).
3. Alexander Ly, Maarten Marsman, Josine Verhagen, Raoul Grasman, Eric-Jan Wagenmakers, "A Tutorial on Fisher Information", Journal of Mathematical Psychology 80, 40–55, 2017, arXiv:1705.01064, [link](https://arxiv.org/abs/1705.01064).
4. Shun-ichi Amari, [Natural Gradient Works Efficiently in Learning](https://doi.org/10.1162/089976698300017746), Neural Computation 10(2), 251–276, 1998.
5. James Martens, [New Insights and Perspectives on the Natural Gradient Method](https://jmlr.org/papers/v21/17-678.html), Journal of Machine Learning Research 21(146), 1–76, 2020.
6. George Casella, Roger L. Berger, Section 5.5, "Convergence Concepts", and Section 7.3.2, "Best Unbiased Estimators" (Theorem 7.3.9 and Lemma 7.3.11), Statistical Inference, 2nd edition, Duxbury, 2002.
7. E. L. Lehmann, George Casella, Chapter 2, "Unbiasedness", and Chapter 6, "Asymptotic Optimality", Theory of Point Estimation, 2nd edition, Springer, 1998.
8. Gerald B. Folland, Theorem 2.27, Real Analysis: Modern Techniques and Their Applications, 2nd edition, Wiley, 1999.
9. M. S. Bartlett, "Approximate Confidence Intervals", Biometrika 40(1/2), 12–19, 1953.
10. R. A. Fisher, [Theory of Statistical Estimation](https://doi.org/10.1017/S0305004100009580), Mathematical Proceedings of the Cambridge Philosophical Society 22(5), 700–725, 1925.
11. C. Radhakrishna Rao, "Information and the Accuracy Attainable in the Estimation of Statistical Parameters", Bulletin of the Calcutta Mathematical Society 37, 81–91, 1945.
12. Harald Cramér, Mathematical Methods of Statistics, Princeton University Press, 1946.
13. Ram Zamir, "A Proof of the Fisher Information Inequality via a Data Processing Argument", IEEE Transactions on Information Theory 44(3), 1246–1250, 1998.
14. A. W. van der Vaart, Sections 5.5–5.6, Asymptotic Statistics, Cambridge University Press, 1998.
15. N. N. Čencov, Statistical Decision Rules and Optimal Inference, Translations of Mathematical Monographs 53, American Mathematical Society, 1982.
16. L. L. Campbell, "An Extended Čencov Characterization of the Information Metric", Proceedings of the American Mathematical Society 98(1), 135–141, 1986.
17. Shun-ichi Amari, Hiroshi Nagaoka, Methods of Information Geometry, Translations of Mathematical Monographs 191, American Mathematical Society and Oxford University Press, 2000.
18. Frederik Kunstner, Lukas Balles, Philipp Hennig, [Limitations of the Empirical Fisher Approximation for Natural Gradient Descent](https://arxiv.org/abs/1905.12558), NeurIPS 2019.
19. Razvan Pascanu, Yoshua Bengio, [Revisiting Natural Gradient for Deep Networks](https://arxiv.org/abs/1301.3584), ICLR 2014.
20. James Martens, Roger Grosse, [Optimizing Neural Networks with Kronecker-factored Approximate Curvature](https://arxiv.org/abs/1503.05671), ICML 2015.
21. Sham Kakade, "A Natural Policy Gradient", Advances in Neural Information Processing Systems 14, 2001.
22. John Schulman, Sergey Levine, Philipp Moritz, Michael Jordan, Pieter Abbeel, [Trust Region Policy Optimization](https://arxiv.org/abs/1502.05477), ICML 2015.
23. Daan Wierstra, Tom Schaul, Tobias Glasmachers, Yi Sun, Jan Peters, Jürgen Schmidhuber, [Natural Evolution Strategies](https://jmlr.org/papers/v15/wierstra14a.html), Journal of Machine Learning Research 15, 949–980, 2014.
24. Yann Ollivier, Ludovic Arnold, Anne Auger, Nikolaus Hansen, [Information-Geometric Optimization Algorithms: A Unifying Picture via Invariance Principles](https://arxiv.org/abs/1106.3708), Journal of Machine Learning Research 18(18), 1–65, 2017.
25. Youhei Akimoto, Yuichi Nagata, Isao Ono, Shigenobu Kobayashi, "Bidirectional Relation between CMA Evolution Strategies and Natural Evolution Strategies", Parallel Problem Solving from Nature (PPSN XI), 154–163, 2010.
26. Nikolaus Hansen, [The CMA Evolution Strategy: A Tutorial](https://arxiv.org/abs/1604.00772), arXiv:1604.00772, 2016.
27. Youhei Akimoto, Shinichi Shirakawa, Nozomu Yoshinari, Kento Uchida, Shota Saito, Kouhei Nishida, [Adaptive Stochastic Natural Gradient Method for One-Shot Neural Architecture Search](https://arxiv.org/abs/1905.08537), ICML 2019.
28. Ryoki Hamano et al., [CatCMA: Stochastic Optimization for Mixed-Category Problems](https://arxiv.org/abs/2405.09962), GECCO 2024.