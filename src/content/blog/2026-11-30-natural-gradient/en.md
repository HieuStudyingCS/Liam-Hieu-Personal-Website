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

**Prerequisites.** This post assumes that you know gradient descent, the first- and second-order Taylor approximations of a function (its linear and quadratic approximations), basic probability (expectation, variance, covariance, independence) and basic linear algebra (transpose, inverse, eigenvalues). Every other notion is defined where it first appears, and every property comes with a proof, or with a precise reference when the proof is beyond the scope of the post.

Many problems in statistics and machine learning are optimization problems over the parameters of a probability distribution:

- in **maximum likelihood estimation**, we maximize the log-likelihood of a model $p(x|\boldsymbol{\theta})$;
- in **supervised learning**, minimizing the cross-entropy loss is the same as maximizing the log-likelihood of a conditional distribution $p(y|x, \boldsymbol{\theta})$;
- in **black-box optimization**, algorithms such as NES, CMA-ES and CatCMA do not move a single point: they update the parameters of a *search distribution* that generates candidate solutions [23, 24, 28].

The default tool for these problems is gradient descent. To see what gradient descent implicitly assumes, and why this assumption fits poorly when the parameters describe a distribution, we first derive it from scratch.

### Gradient descent

We want to minimize a differentiable loss $\mathcal{L}(\boldsymbol{\theta})$ over $\boldsymbol{\theta} \in \mathbb{R}^d$. An iterative method starts from a point $\boldsymbol{\theta}_0$ and repeatedly moves to a new point,

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t + \boldsymbol{\delta}_t,
$$

where the vector $\boldsymbol{\delta}_t \in \mathbb{R}^d$ is the **step** taken at iteration $t$. The best possible step would minimize $\mathcal{L}(\boldsymbol{\theta}_t + \boldsymbol{\delta})$ over all $\boldsymbol{\delta}$, but that is the original problem again. Instead, we replace $\mathcal{L}$ near $\boldsymbol{\theta}_t$ by a simpler function. The simplest choice is the first-order Taylor approximation, also called the linear approximation:

$$
\mathcal{L}(\boldsymbol{\theta}_t + \boldsymbol{\delta}) \approx \mathcal{L}(\boldsymbol{\theta}_t) + \nabla \mathcal{L}(\boldsymbol{\theta}_t)^\top\boldsymbol{\delta}. \tag{1}
$$

This approximation cannot be minimized on its own, for two reasons:

- it is accurate only for small steps: if $\mathcal{L}$ is twice continuously differentiable, its error is of the order of $\lVert\boldsymbol{\delta}\rVert_2^2$, the size of the quadratic term that $(1)$ ignores;
- its right-hand side is linear in $\boldsymbol{\delta}$, so it has no minimizer when $\nabla \mathcal{L}(\boldsymbol{\theta}_t) \neq \mathbf{0}$: the step $\boldsymbol{\delta} = -c\,\nabla \mathcal{L}(\boldsymbol{\theta}_t)$ makes it arbitrarily negative as $c \to \infty$.

We can trust $(1)$ only if we limit the size of the step. There are two standard ways to do so. In both, the constant $\mathcal{L}(\boldsymbol{\theta}_t)$ does not affect the minimizer, so we drop it.

- **Limit the step with a constraint.** Choose a radius $\varepsilon > 0$, the largest step length for which we trust $(1)$, and minimize the approximation over the ball of radius $\varepsilon$:

$$
\min_{\boldsymbol{\delta} \in \mathbb{R}^d}\ \nabla \mathcal{L}(\boldsymbol{\theta}_t)^\top\boldsymbol{\delta} \quad \text{subject to} \quad \lVert\boldsymbol{\delta}\rVert_2 \le \varepsilon. \tag{2}
$$

- **Limit the step with a penalty.** Choose a number $\eta > 0$ and add the cost $\frac{1}{2\eta}\lVert\boldsymbol{\delta}\rVert_2^2$, which grows with the length of the step:

$$
\min_{\boldsymbol{\delta} \in \mathbb{R}^d}\ \nabla \mathcal{L}(\boldsymbol{\theta}_t)^\top\boldsymbol{\delta} + \frac{1}{2\eta}\lVert\boldsymbol{\delta}\rVert_2^2. \tag{3}
$$

The objective of $(3)$ is a quadratic approximation of $\mathcal{L}(\boldsymbol{\theta}_t + \boldsymbol{\delta}) - \mathcal{L}(\boldsymbol{\theta}_t)$ in which the Hessian, which we do not want to compute, is replaced by the simple matrix $\frac{1}{\eta}\mathbf{I}_d$. A small $\eta$ means a strong penalty, hence a short step.

<aside>

**Proposition 1 (gradient descent is Euclidean steepest descent) [29].** Assume $\nabla \mathcal{L}(\boldsymbol{\theta}_t) \neq \mathbf{0}$.

1. The constrained problem $(2)$ has the unique solution $\boldsymbol{\delta}^\star = -\varepsilon\,\dfrac{\nabla \mathcal{L}(\boldsymbol{\theta}_t)}{\lVert\nabla \mathcal{L}(\boldsymbol{\theta}_t)\rVert_2}$.
2. The penalized problem $(3)$ has the unique solution $\boldsymbol{\delta}^\star = -\eta\,\nabla \mathcal{L}(\boldsymbol{\theta}_t)$.

</aside>

*Proof.* (1) For every $\boldsymbol{\delta}$ with $\lVert\boldsymbol{\delta}\rVert_2 \le \varepsilon$, the Cauchy–Schwarz inequality gives

$$
\nabla \mathcal{L}(\boldsymbol{\theta}_t)^\top\boldsymbol{\delta} \ge -\lVert\nabla \mathcal{L}(\boldsymbol{\theta}_t)\rVert_2\,\lVert\boldsymbol{\delta}\rVert_2 \ge -\varepsilon\,\lVert\nabla \mathcal{L}(\boldsymbol{\theta}_t)\rVert_2.
$$

The first inequality is an equality if and only if $\boldsymbol{\delta} = -c\,\nabla \mathcal{L}(\boldsymbol{\theta}_t)$ for some $c \ge 0$, and the second if and only if $\lVert\boldsymbol{\delta}\rVert_2 = \varepsilon$. Both hold only for $c = \varepsilon/\lVert\nabla \mathcal{L}(\boldsymbol{\theta}_t)\rVert_2$. So $\boldsymbol{\delta}^\star$ attains the lower bound, and no other feasible step does.

(2) The objective of $(3)$ is a quadratic function of $\boldsymbol{\delta}$ whose Hessian $\frac{1}{\eta}\mathbf{I}_d$ is positive definite, so it is strictly convex, and its unique minimizer is the point where its gradient vanishes: $\nabla \mathcal{L}(\boldsymbol{\theta}_t) + \frac{1}{\eta}\boldsymbol{\delta} = \mathbf{0}$, that is, $\boldsymbol{\delta} = -\eta\,\nabla \mathcal{L}(\boldsymbol{\theta}_t)$.

Part 2 is exactly the gradient descent update $\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta\,\nabla \mathcal{L}(\boldsymbol{\theta}_t)$, and $\eta$ is the learning rate. Part 1 gives a step in the same direction, with a fixed length $\varepsilon$. In both cases the step points along $-\nabla \mathcal{L}(\boldsymbol{\theta}_t)$, which is why this direction is called the **direction of steepest descent**: among all steps of a given length, it decreases the linear approximation $(1)$ the most. This derivation of gradient descent is standard; see Section 9.4 of [29].

### The hidden choice: Euclidean length

Look again at $(2)$ and $(3)$. The only real choice we made was how to measure the size of a step: we used the Euclidean norm $\lVert\boldsymbol{\delta}\rVert_2$ of the change of the parameter vector. This is reasonable when all coordinates of $\boldsymbol{\theta}$ play comparable roles, but when $\boldsymbol{\theta}$ parameterizes a probability distribution it causes two problems.

**Problem 1: a distance between parameters is not a distance between distributions.** To compare two distributions, we use the **Kullback–Leibler (KL) divergence**. For two distributions with densities $p_1$ and $p_2$, it is

$$
D_{\mathrm{KL}}(p_1 \,\|\, p_2) = \mathbb{E}_{X \sim p_1}\left[\log\frac{p_1(X)}{p_2(X)}\right].
$$

It is the average, over samples from $p_1$, of the log-ratio of the two densities. It is large when samples from $p_1$ are much more likely under $p_1$ than under $p_2$, that is, when the two distributions are easy to tell apart. It is never negative: by Jensen's inequality for the concave function $\log$,

$$
-D_{\mathrm{KL}}(p_1 \,\|\, p_2) = \mathbb{E}_{X \sim p_1}\left[\log\frac{p_2(X)}{p_1(X)}\right] \le \log\mathbb{E}_{X \sim p_1}\left[\frac{p_2(X)}{p_1(X)}\right] = \log\int_{\{x\,:\,p_1(x) > 0\}} p_2(x)\,dx \le \log 1 = 0
$$

(with a sum instead of the integral for discrete distributions). It is zero exactly when the two distributions are equal [30]. It is not symmetric: in general $D_{\mathrm{KL}}(p_1 \,\|\, p_2) \neq D_{\mathrm{KL}}(p_2 \,\|\, p_1)$.

Now consider the normal family $\mathcal{N}(m, \sigma^2)$ and move the mean from $m_1$ to $m_2$ with $\sigma$ fixed. The KL divergence between the two distributions is

$$
D_{\mathrm{KL}}\left(\mathcal{N}(m_1, \sigma^2) \,\|\, \mathcal{N}(m_2, \sigma^2)\right) = \frac{(m_1 - m_2)^2}{2\sigma^2}. \tag{4}
$$

Indeed, the logarithm of the ratio between the density of $\mathcal{N}(m_1, \sigma^2)$ and the density of $\mathcal{N}(m_2, \sigma^2)$ at a point $x$ is $\frac{(x - m_2)^2 - (x - m_1)^2}{2\sigma^2}$, because the normalizing constants cancel, and under $X \sim \mathcal{N}(m_1, \sigma^2)$ we have $\mathbb{E}[(X - m_1)^2] = \sigma^2$ and $\mathbb{E}[(X - m_2)^2] = \sigma^2 + (m_1 - m_2)^2$. Taking the expectation of this logarithm gives the formula.

The same Euclidean step $\lvert m_1 - m_2\rvert = 1$ therefore gives a KL divergence of $50$ when $\sigma = 0.1$, but only $0.005$ when $\sigma = 10$: the two steps have the same length in parameter space, yet they change the distribution by amounts that differ by a factor of $10^4$. Figure 1 shows the reason: a narrow density is moved far away by a shift that barely affects a wide one.

![Two pairs of normal densities whose means differ by 1: with sigma 0.1 the two densities barely overlap, with sigma 10 they almost coincide](./assets/kl_same_shift.png)

*Figure 1. The same step of the mean, from $m = 0$ to $m = 1$, for two normal families. Left: with $\sigma = 0.1$ the two densities barely overlap, so a sample from one is very unlikely under the other, and $(4)$ gives $D_{\mathrm{KL}} = 50$. Right: with $\sigma = 10$ the two densities almost coincide, and $D_{\mathrm{KL}} = 0.005$. Each panel has its own horizontal scale so that each density is shown entirely; what matters is the size of the shift compared with the spread $\sigma$. Figure made for this post with Matplotlib.*

**Problem 2: the gradient step depends on the parameterization.** Keep the mean $m$ fixed and fit the spread of $\mathcal{N}(m, \sigma^2)$ to one observation $x$ by one gradient step on the negative log-likelihood $\mathcal{L} = -\log p(x|\cdot)$, with learning rate $\eta$. We may describe the spread by the standard deviation $\sigma$ or by the variance $v = \sigma^2$; both describe exactly the same family of distributions. Since $\log p(x|m, \sigma) = -\log\sigma - \frac{(x - m)^2}{2\sigma^2} - \frac{1}{2}\log(2\pi)$,

$$
-\frac{\partial \mathcal{L}}{\partial \sigma} = \frac{(x - m)^2 - \sigma^2}{\sigma^3}, \qquad -\frac{\partial \mathcal{L}}{\partial v} = \frac{(x - m)^2 - v}{2v^2}.
$$

We have $\sigma(v) = \sqrt{v} = v^{1/2}$, whose derivative is $\frac{d\sigma}{dv} = \frac{1}{2\sqrt{v}} = \frac{1}{2\sigma}$. When $v$ changes by an amount $\Delta v$, the standard deviation changes from $\sigma(v)$ to $\sigma(v + \Delta v)$. By the first-order Taylor approximation,

$$
\begin{aligned}
\sigma(v + \Delta v) &\approx \sigma(v) + \frac{d\sigma}{dv}\,\Delta v, \\
\Delta\sigma = \sigma(v + \Delta v) - \sigma(v) &\approx \frac{d\sigma}{dv}\,\Delta v = \frac{\Delta v}{2\sigma}.
\end{aligned}
$$

Thus a step $\Delta v = \eta\,\frac{(x - m)^2 - v}{2v^2}$ in the variance changes the standard deviation by $\Delta\sigma \approx \frac{1}{2\sigma}\cdot\eta\,\frac{(x - m)^2 - \sigma^2}{2\sigma^4}$, where we used $v = \sigma^2$, while a step in $\sigma$ itself changes it by $\eta\,\frac{(x - m)^2 - \sigma^2}{\sigma^3}$. Side by side:

$$
\begin{aligned}
\text{step in } v: &\quad \Delta\sigma \approx \eta\,\frac{(x - m)^2 - \sigma^2}{4\sigma^5}, \\
\text{step in } \sigma: &\quad \Delta\sigma = \eta\,\frac{(x - m)^2 - \sigma^2}{\sigma^3}.
\end{aligned} \tag{5}
$$

$$
\Delta\sigma \approx \eta\,\frac{(x - m)^2 - \sigma^2}{4\sigma^5}, \qquad \text{whereas a step in } \sigma \text{ gives} \qquad \Delta\sigma = \eta\,\frac{(x - m)^2 - \sigma^2}{\sigma^3}. \tag{5}
$$

The two updates differ by the factor $\frac{1}{4\sigma^2}$. Same model, same data, same learning rate, but a different new distribution, only because we wrote the parameter differently. The choice of coordinates is a matter of convenience, so a good algorithm should not depend on it.

**What we want.** We would like to measure the size of a step by *how much the distribution changes*, not by how much the parameter vector changes. The KL divergence measures exactly this, so the natural fix is to replace the Euclidean ball in $(2)$ by a "KL ball". Writing $p(\cdot|\boldsymbol{\theta})$ for the distribution with parameter $\boldsymbol{\theta}$, the new local problem is

$$
\min_{\boldsymbol{\delta} \in \mathbb{R}^d}\ \nabla \mathcal{L}(\boldsymbol{\theta}_t)^\top\boldsymbol{\delta} \quad \text{subject to} \quad D_{\mathrm{KL}}\left(p(\cdot|\boldsymbol{\theta}_t) \,\|\, p(\cdot|\boldsymbol{\theta}_t + \boldsymbol{\delta})\right) \le \varepsilon. \tag{6}
$$

Its constraint compares two distributions, not two parameter vectors, so Problem 2 cannot occur: rewriting the parameter does not change the problem. The difficulty is that the KL divergence is a complicated function of $\boldsymbol{\delta}$. We will handle it as we handled the loss, with a Taylor approximation, and the matrix that appears in this approximation is the Fisher information matrix. The rest of the post builds the necessary tools, with a proof for every property:

1. the **score function** and the **Fisher information**, which measure how sensitive a distribution is to its parameter;
2. the **Fisher information matrix (FIM)** and its properties;
3. the quadratic approximation of the KL divergence, whose matrix is the FIM; this makes the FIM a way to measure lengths in the space of distributions (a **Riemannian metric**);
4. the solution of $(6)$ with this approximation, which is the **natural gradient** of Amari [4], and its independence from the parameterization;
5. the use of the natural gradient in **black-box optimization**, which leads to NES, CMA-ES and CatCMA.

## Setup and notation

<aside>

**Notation used throughout the post.**

- $X$ is a random variable taking values $x$ in a sample space $\mathcal{X}$. When $\mathcal{X} \subseteq \mathbb{R}^n$ and we need the vector structure, we write $\mathbf{x}$.
- The model is a family of densities $p(x|\boldsymbol{\theta})$ with respect to a measure $\mu$ on $\mathcal{X}$. If you have not met measure theory, read every $\int_{\mathcal{X}} g(x)\,d\mu(x)$ as the ordinary integral $\int g(x)\,dx$ when $X$ is continuous, and as the sum $\sum_{x} g(x)$ when $X$ is discrete (then $p(x|\boldsymbol{\theta})$ is a probability mass function). The notation simply lets us treat both cases at once. The distribution itself is written $p(\cdot|\boldsymbol{\theta})$, as in $X \sim p(\cdot|\boldsymbol{\theta})$.
- A scalar parameter is written $\theta \in \Theta \subseteq \mathbb{R}$, a vector parameter $\boldsymbol{\theta} = (\theta_1, \dots, \theta_d)^\top \in \Theta \subseteq \mathbb{R}^d$. Partial derivatives are always written in full, as $\frac{\partial}{\partial\theta_i}$.
- $\mathbb{E}_{\boldsymbol{\theta}}[g(X)] = \int_{\mathcal{X}} g(x)\,p(x|\boldsymbol{\theta})\,d\mu(x)$, and similarly $\operatorname{Var}_{\boldsymbol{\theta}}$ and $\operatorname{Cov}_{\boldsymbol{\theta}}$.
- $\log$ is the natural logarithm, $\nabla_{\boldsymbol{\theta}}$ is the gradient (a column vector) and $\nabla^2_{\boldsymbol{\theta}}$ the Hessian.
- Vectors are bold lowercase, matrices are bold uppercase, scalars are plain. $\mathbf{I}_d$ is the $d \times d$ identity, $\mathbf{1}$ the all-ones vector, and $\mathbf{e}_k$ the $k$-th standard basis vector (with $1$ in position $k$ and $0$ elsewhere).
- A symmetric matrix $\mathbf{A}$ is **positive semidefinite**, written $\mathbf{A} \succeq \mathbf{0}$, if $\mathbf{v}^\top\mathbf{A}\mathbf{v} \ge 0$ for every vector $\mathbf{v}$, and **positive definite**, written $\mathbf{A} \succ \mathbf{0}$, if $\mathbf{v}^\top\mathbf{A}\mathbf{v} > 0$ for every $\mathbf{v} \neq \mathbf{0}$. A positive definite matrix is invertible, because $\mathbf{A}\mathbf{v} = \mathbf{0}$ would give $\mathbf{v}^\top\mathbf{A}\mathbf{v} = 0$. We write $\mathbf{A} \succeq \mathbf{B}$ when $\mathbf{A} - \mathbf{B} \succeq \mathbf{0}$.
- A statement holds **almost surely**, or for **$\mu$-almost every** $x$, if it can fail only on a set of probability (or measure) zero.
- For a function $h(\boldsymbol{\delta})$, we write $h(\boldsymbol{\delta}) = O(\lVert\boldsymbol{\delta}\rVert_2^k)$ if $\lvert h(\boldsymbol{\delta})\rvert \le C\lVert\boldsymbol{\delta}\rVert_2^k$ for some constant $C$ and all small $\boldsymbol{\delta}$, and $h(\boldsymbol{\delta}) = o(\lVert\boldsymbol{\delta}\rVert_2^k)$ if $h(\boldsymbol{\delta})/\lVert\boldsymbol{\delta}\rVert_2^k \to 0$ as $\boldsymbol{\delta} \to \mathbf{0}$.
- $\mathcal{L}(\boldsymbol{\theta})$ is a loss to be minimized; it should not be confused with the likelihood $L(\theta|x)$ defined in $(7)$.
- The KL divergence between two distributions with densities $p_1$ and $p_2$ is $D_{\mathrm{KL}}(p_1 \,\|\, p_2) = \mathbb{E}_{X \sim p_1}\left[\log\frac{p_1(X)}{p_2(X)}\right]$.
- The Fisher information of a scalar parameter is $I_X(\theta)$, the Fisher information matrix is $\mathbf{F}(\boldsymbol{\theta})$ (many statistics books write $\mathbf{I}(\boldsymbol{\theta})$; we keep $\mathbf{I}_d$ for the identity), and the natural gradient is $\widetilde{\nabla}$.

</aside>

<aside>

**Regularity conditions.** Unless stated otherwise, we assume [6, 7]:

- **(R1)** $\Theta$ is an open subset of $\mathbb{R}^d$.
- **(R2)** The support $\mathcal{A} = \{x : p(x|\boldsymbol{\theta}) > 0\}$ does not depend on $\boldsymbol{\theta}$.
- **(R3)** For $\mu$-almost every $x \in \mathcal{A}$, the map $\boldsymbol{\theta} \mapsto p(x|\boldsymbol{\theta})$ is twice continuously differentiable on $\Theta$.
- **(R4)** The identity $\int_{\mathcal{A}} p(x|\boldsymbol{\theta})\,d\mu(x) = 1$ can be differentiated twice under the integral sign, that is, $\int_{\mathcal{A}} \frac{\partial p(x|\boldsymbol{\theta})}{\partial\theta_i}\,d\mu(x) = 0$ and $\int_{\mathcal{A}} \frac{\partial^2 p(x|\boldsymbol{\theta})}{\partial\theta_i\,\partial\theta_j}\,d\mu(x) = 0$ for all $i, j$. Fact 1 below gives sufficient conditions.
- **(R5)** $\mathbb{E}_{\boldsymbol{\theta}}\left[\left(\frac{\partial \log p(X|\boldsymbol{\theta})}{\partial\theta_i}\right)^2\right] < \infty$ for every $i$.

</aside>

These conditions hold for the usual families (normal, Bernoulli, categorical, Poisson, and exponential families in general, at interior points of the parameter space) [7]. Each condition has a role. (R1) lets us take derivatives at every point of $\Theta$, and (R3) guarantees that these derivatives exist. (R2) and (R4) let us differentiate the identity $\int p(x|\boldsymbol{\theta})\,d\mu(x) = 1$, which is the key step behind almost every result below. (R5) makes the Fisher information finite. Condition (R2) is not a technicality: we will see a family that violates it and breaks the first result below.

## Likelihood and the score function

<aside>

**Definition (likelihood).** Suppose we have a model parameterized by $\theta$ that models the distribution $p(x|\theta)$. For an observed $x$, the likelihood of the parameter $\theta$ is given by $(7)$, and the log-likelihood by $(8)$:

$$
L(\theta|x) = p(x|\theta), \tag{7}
$$

$$
l(\theta|x) = \log L(\theta|x) = \log p(x|\theta). \tag{8}
$$

The likelihood is the same formula as the density, but it is read as a function of $\theta$ with the observation $x$ held fixed.

</aside>

Under the frequentist perspective, we usually estimate the parameter by maximizing the log-likelihood (maximum likelihood estimation, MLE). Hence, the negative log-likelihood is often referred to as the loss (or cost) in training. If the maximizer $\hat{\theta}$ is an interior point of $\Theta$ and $l$ is differentiable, then $\hat{\theta}$ must be a stationary point of the log-likelihood: $\frac{d}{d\theta} l(\hat{\theta}|x) = 0$. This first-order necessary condition is why we study the derivative of the log-likelihood, called the **score function**:

$$
s(\theta|x) = \frac{d}{d\theta} l(\theta|x) = \frac{d}{d\theta}\log p(x|\theta). \tag{9}
$$

For a vector parameter, the score is the gradient $\mathbf{s}(\boldsymbol{\theta}|x) = \nabla_{\boldsymbol{\theta}}\log p(x|\boldsymbol{\theta})$. Since $X$ is random, $s(\theta|X)$ is a random variable, and its expected value is

$$
\mathbb{E}_{\theta}\left[s(\theta|X)\right] = \int_{\mathcal{A}} p(x|\theta)\,\frac{d}{d\theta}\log p(x|\theta)\,d\mu(x).
$$

To compute it, we would like to move the derivative outside the integral, that is, to write $\int \nabla_{\boldsymbol{\theta}}\,p(x|\boldsymbol{\theta})\,d\mu(x) = \nabla_{\boldsymbol{\theta}}\int p(x|\boldsymbol{\theta})\,d\mu(x)$. Exchanging a derivative and an integral is not always allowed, so we first recall when it is (the first fact), together with the derivative of a logarithm (the second fact).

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
\mathbb{E}_{\boldsymbol{\theta}}\left[\mathbf{s}(\boldsymbol{\theta}|X)\right] = \mathbf{0}. \tag{10}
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

Thus, $\mathbb{E}_{\boldsymbol{\theta}}[\mathbf{s}(\boldsymbol{\theta}|X)] = \mathbf{0}$.

The integral runs over the support $\mathcal{A}$, and the fourth line needs $\mathcal{A}$ to be the same for every $\boldsymbol{\theta}$, which is condition (R2). Without it, the result fails. Take the uniform distribution on $(0, \theta)$, with $p(x|\theta) = 1/\theta$ for $0 < x < \theta$. Its support moves with $\theta$, and on the support the score is $s(\theta|x) = \frac{d}{d\theta}(-\log\theta) = -\frac{1}{\theta}$, so $\mathbb{E}_{\theta}[s(\theta|X)] = -\frac{1}{\theta} \neq 0$. None of the results below apply to this family.

## Fisher information

The score $s(\theta|x)$ tells us how strongly the log-probability of one outcome $x$ reacts to a change of $\theta$. Its mean is zero (Proposition 2): positive and negative reactions cancel on average. To measure the typical *size* of the reaction, Fisher averaged its square.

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

Since the score has mean zero by $(10)$, the Fisher information is its variance:

$$
I_X(\theta) = \mathbb{E}_{\theta}\left[s(\theta|X)^2\right] - \left(\mathbb{E}_{\theta}\left[s(\theta|X)\right]\right)^2 = \operatorname{Var}_{\theta}\left[s(\theta|X)\right]. \tag{11}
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
I_X(\theta) = -\mathbb{E}_{\theta}\left[\frac{d^2}{d\theta^2}\log p(X|\theta)\right]. \tag{12}
$$

</aside>

*Proof.* By the quotient rule and the second fact,

$$
\frac{d^2}{d\theta^2}\log p(x|\theta) = \frac{d}{d\theta}\left(\frac{1}{p(x|\theta)}\,\frac{d\,p(x|\theta)}{d\theta}\right) = \frac{1}{p(x|\theta)}\,\frac{d^2 p(x|\theta)}{d\theta^2} - \left(\frac{1}{p(x|\theta)}\,\frac{d\,p(x|\theta)}{d\theta}\right)^2 = \frac{1}{p(x|\theta)}\,\frac{d^2 p(x|\theta)}{d\theta^2} - s(\theta|x)^2.
$$

The expectation of the first term vanishes, because by (R4)

$$
\mathbb{E}_{\theta}\left[\frac{1}{p(X|\theta)}\,\frac{d^2 p(X|\theta)}{d\theta^2}\right] = \int_{\mathcal{A}} \frac{d^2 p(x|\theta)}{d\theta^2}\,d\mu(x) = \frac{d^2}{d\theta^2}\int_{\mathcal{A}} p(x|\theta)\,d\mu(x) = \frac{d^2}{d\theta^2}(1) = 0.
$$

Taking expectations therefore gives $\mathbb{E}_{\theta}\left[\frac{d^2}{d\theta^2}\log p(X|\theta)\right] = -\mathbb{E}_{\theta}\left[s(\theta|X)^2\right] = -I_X(\theta)$.

Equation $(11)$ expresses the Fisher information through the *slope* of the log-likelihood (the score), and $(12)$ through its *curvature*: on average, the squared slope equals minus the curvature. When the log-likelihood is sharply curved around its peak, the data pin $\theta$ down precisely, which is the intuition behind Property 5 below. Note that both expectations are taken under the same $\theta$ at which the derivatives are evaluated. In Example 3, $\frac{d^2}{d\sigma^2}\log p(x|\sigma) = \frac{1}{\sigma^2} - \frac{3(x - m)^2}{\sigma^4}$, whose expectation is $-\frac{2}{\sigma^2}$, in agreement with $(12)$.

<aside>

**Property 2 (additivity).** If $X$ and $Y$ are independent with densities $p_X(x|\theta)$ and $p_Y(y|\theta)$ that satisfy the regularity conditions, then $I_{(X, Y)}(\theta) = I_X(\theta) + I_Y(\theta)$. In particular, if $X^n = (X_1, \dots, X_n)$ are i.i.d. copies of $X$, then

$$
I_{X^n}(\theta) = n\,I_X(\theta).
$$

</aside>

*Proof.* By independence, the joint density of $(X, Y)$ is $p_X(x|\theta)\,p_Y(y|\theta)$, so its logarithm is $\log p_X(x|\theta) + \log p_Y(y|\theta)$, and the score of $(X, Y)$ is the sum $s_X(\theta|X) + s_Y(\theta|Y)$ of the scores $s_X(\theta|x) = \frac{d}{d\theta}\log p_X(x|\theta)$ and $s_Y(\theta|y) = \frac{d}{d\theta}\log p_Y(y|\theta)$. By $(11)$,

$$
I_{(X, Y)}(\theta) = \operatorname{Var}_{\theta}\left[s_X(\theta|X) + s_Y(\theta|Y)\right] = \operatorname{Var}_{\theta}\left[s_X(\theta|X)\right] + \operatorname{Var}_{\theta}\left[s_Y(\theta|Y)\right] + 2\operatorname{Cov}_{\theta}\left[s_X(\theta|X), s_Y(\theta|Y)\right].
$$

The covariance is zero: $s_X(\theta|X)$ is a function of $X$ only and $s_Y(\theta|Y)$ a function of $Y$ only, so they are independent, and independent random variables have zero covariance. Hence $I_{(X, Y)}(\theta) = I_X(\theta) + I_Y(\theta)$, and induction on $n$ gives $I_{X^n}(\theta) = n\,I_X(\theta)$ for i.i.d. observations.

This is why $I_X(\theta)$ is sometimes called the *unit* Fisher information: it is the information carried by a single observation, and a sample of size $n$ carries $n$ times as much.

<aside>

**Property 3 (reparameterization).** Let $\theta = \varphi(\xi)$, where $\varphi$ is differentiable. The Fisher information about the new parameter $\xi$ is

$$
I_X(\xi) = I_X\left(\varphi(\xi)\right)\left(\frac{d\varphi(\xi)}{d\xi}\right)^2.
$$

</aside>

*Proof.* We first make precise what the two sides mean, then compute.

**What $I_X(\xi)$ means.** Writing $\theta = \varphi(\xi)$ does not change the family of distributions, only the labels of its members: the distribution with label $\xi$ is $p(\cdot|\varphi(\xi))$, whose density at $x$ is $p(x|\varphi(\xi))$. The Fisher information about $\xi$ is the definition of the Fisher information applied to this family, with $\xi$ as the parameter:

$$
I_X(\xi) = \mathbb{E}_{X \sim p(\cdot|\varphi(\xi))}\left[\left(\frac{d}{d\xi}\log p(X|\varphi(\xi))\right)^2\right].
$$

On the right-hand side of the property, $I_X(\varphi(\xi))$ is the Fisher information about $\theta$, $I_X(\theta) = \mathbb{E}_{\theta}\left[s(\theta|X)^2\right]$, evaluated at the point $\theta = \varphi(\xi)$. Although we use the same letter $I_X$, these are two different functions: one differentiates with respect to $\xi$, the other with respect to $\theta$. Both expectations, however, are taken under the same distribution $p(\cdot|\varphi(\xi))$.

**Step 1: differentiate the log-density with the chain rule.** Fix $x$. The function $\xi \mapsto \log p(x|\varphi(\xi))$ is the composition of $\theta \mapsto \log p(x|\theta)$ with $\xi \mapsto \varphi(\xi)$. Both functions are differentiable, so the chain rule gives

$$
\frac{d}{d\xi}\log p(x|\varphi(\xi)) = \left.\frac{d}{d\theta}\log p(x|\theta)\right|_{\theta = \varphi(\xi)}\cdot\frac{d\varphi(\xi)}{d\xi} = s(\varphi(\xi)|x)\,\frac{d\varphi(\xi)}{d\xi},
$$

where the last equality is the definition $(9)$ of the score, evaluated at $\theta = \varphi(\xi)$.

**Step 2: square both sides.** Since $(ab)^2 = a^2 b^2$,

$$
\left(\frac{d}{d\xi}\log p(x|\varphi(\xi))\right)^2 = s(\varphi(\xi)|x)^2\left(\frac{d\varphi(\xi)}{d\xi}\right)^2.
$$

**Step 3: take the expectation.** Replace $x$ by the random variable $X \sim p(\cdot|\varphi(\xi))$ and take the expectation of both sides. For a fixed $\xi$, the factor $\left(\frac{d\varphi(\xi)}{d\xi}\right)^2$ is a number that does not depend on $X$, so by linearity of expectation it can be moved outside:

$$
\begin{align*}
I_X(\xi) &= \mathbb{E}_{X \sim p(\cdot|\varphi(\xi))}\left[\left(\frac{d}{d\xi}\log p(X|\varphi(\xi))\right)^2\right] && \text{(definition of } I_X(\xi)\text{)} \\
&= \mathbb{E}_{X \sim p(\cdot|\varphi(\xi))}\left[s(\varphi(\xi)|X)^2\left(\frac{d\varphi(\xi)}{d\xi}\right)^2\right] && \text{(Step 2)} \\
&= \left(\frac{d\varphi(\xi)}{d\xi}\right)^2\mathbb{E}_{X \sim p(\cdot|\varphi(\xi))}\left[s(\varphi(\xi)|X)^2\right] && \text{(the factor does not depend on } X\text{)} \\
&= \left(\frac{d\varphi(\xi)}{d\xi}\right)^2 I_X\left(\varphi(\xi)\right). && \text{(definition of } I_X(\theta) \text{ at } \theta = \varphi(\xi)\text{)}
\end{align*}
$$

Writing the product in the other order gives the formula of Property 3. All the expectations are finite, because the last one is the Fisher information about $\theta$, which is finite by (R5).

For example, with $v = \sigma^2$ we have $\sigma = \sqrt{v}$ and $\frac{d\sigma}{dv} = \frac{1}{2\sqrt{v}}$, so Example 3 gives $I_X(v) = \frac{2}{v}\cdot\frac{1}{4v} = \frac{1}{2v^2}$. The Fisher information is therefore *not* a property of the distribution alone: it depends on the coordinates. What does not depend on them is the quantity $I_X(\theta)\,d\theta^2$: since $d\theta = \frac{d\varphi(\xi)}{d\xi}\,d\xi$,

$$
I_X(\xi)\,d\xi^2 = I_X(\theta)\left(\frac{d\varphi(\xi)}{d\xi}\,d\xi\right)^2 = I_X(\theta)\,d\theta^2. \tag{13}
$$

This invariant "squared length" is the seed of the Fisher–Rao metric introduced later.

A **statistic** is any function $T = t(X)$ of the data, such as the mean of $n$ observations. Summarizing the data by a statistic can only lose information about $\theta$, and the next property makes this precise. A statistic is called **sufficient** for $\theta$ when, once the value of $T$ is known, the remaining details of $X$ carry no information about $\theta$: formally, the conditional distribution of $X$ given $T$ does not depend on $\theta$. For example, for $n$ independent flips of a coin with $P(\text{heads}) = q$, the number of heads $T$ is sufficient: an outcome $x$ with $k$ heads has probability $q^k(1 - q)^{n - k}$, and $P(T = k) = \binom{n}{k}q^k(1 - q)^{n - k}$, so $P(X = x \mid T = k) = 1/\binom{n}{k}$, which does not depend on $q$.

<aside>

**Property 4 (a statistic cannot create information) [3, 13].** Let $T = t(X)$ be a statistic. Then

$$
I_T(\theta) \le I_X(\theta),
$$

and $I_T(\theta) = I_X(\theta)$ for every $\theta \in \Theta$ if and only if $T$ is **sufficient** for $\theta$, that is, the conditional distribution of $X$ given $T$ does not depend on $\theta$.

</aside>

<details>
<summary>Proof of Property 4</summary>

We give the proof for a discrete $X$, where conditional probabilities are elementary; the general case follows the same steps with conditional densities [13]. Let $p_T(t|\theta) = P_{\theta}(T = t)$ be the distribution of $T$, and $p_{X|T}(x|t, \theta) = P_{\theta}(X = x \mid T = t)$ the conditional distribution of $X$ given $T = t$. Assume that both satisfy the regularity conditions. Since $T$ is a function of $X$, for every $x$ in the support,

$$
p(x|\theta) = p_T\left(t(x)|\theta\right)\,p_{X|T}\left(x|t(x), \theta\right).
$$

Taking logarithms and differentiating, the score of $X$ splits into the score of $T$ and a conditional score:

$$
s(\theta|x) = \underbrace{\frac{d}{d\theta}\log p_T\left(t(x)|\theta\right)}_{s_T(\theta|x)} + \underbrace{\frac{d}{d\theta}\log p_{X|T}\left(x|t(x), \theta\right)}_{s_{X|T}(\theta|x)}. \tag{14}
$$

For each fixed $t$, $p_{X|T}(\cdot|t, \theta)$ is a probability distribution, so Proposition 2 applied to it gives $\mathbb{E}_{\theta}\left[s_{X|T}(\theta|X) \mid T = t\right] = 0$. Since $s_T(\theta|X)$ depends on $X$ only through $T$, the tower property of conditional expectation, $\mathbb{E}[g(T)\,V] = \mathbb{E}\left[g(T)\,\mathbb{E}[V \mid T]\right]$ for any random variable $V$ and function $g$, gives

$$
\mathbb{E}_{\theta}\left[s_T(\theta|X)\,s_{X|T}(\theta|X)\right] = \mathbb{E}_{\theta}\left[s_T(\theta|X)\,\mathbb{E}_{\theta}\left[s_{X|T}(\theta|X) \mid T\right]\right] = 0.
$$

The variable $s_T(\theta|X)$ is the score of $T$, so its second moment is $I_T(\theta)$. Expanding the square,

$$
I_X(\theta) = \mathbb{E}_{\theta}\left[\left(s_T(\theta|X) + s_{X|T}(\theta|X)\right)^2\right] = I_T(\theta) + \mathbb{E}_{\theta}\left[s_{X|T}(\theta|X)^2\right] \ge I_T(\theta).
$$

Equality holds at $\theta$ if and only if $s_{X|T}(\theta|X) = 0$ almost surely. If equality holds for every $\theta$ in the open set $\Theta$, then $\frac{d}{d\theta}\log p_{X|T}(x|t, \theta) = 0$ for all $\theta$, so $p_{X|T}(x|t, \theta)$ does not depend on $\theta$: $T$ is sufficient. Conversely, if $T$ is sufficient, $p_{X|T}(x|t, \theta)$ does not depend on $\theta$, so $s_{X|T}(\theta|x) = 0$ for every $x$ and equality holds everywhere.

</details>

For example, if $X_1, \dots, X_n$ are i.i.d. Bernoulli($q$), the count $T = \sum_i X_i \sim \text{Binomial}(n, q)$ is sufficient. Its score is $\frac{T - nq}{q(1 - q)}$, so $I_T(q) = \frac{nq(1 - q)}{q^2(1 - q)^2} = \frac{n}{q(1 - q)}$, which equals $I_{X^n}(q)$ from Example 1 and Property 2: summarizing the sample by its count loses no information.

An **estimator** is a statistic used to guess a quantity that depends on $\theta$. An estimator $\hat{\psi}(X)$ of $\psi(\theta)$ is **unbiased** if $\mathbb{E}_{\theta}[\hat{\psi}(X)] = \psi(\theta)$ for every $\theta$: on average it hits its target. The next property bounds how small the variance of such an estimator can be. Its proof uses the **Cauchy–Schwarz inequality for covariances**, $\operatorname{Cov}(U, V)^2 \le \operatorname{Var}(U)\operatorname{Var}(V)$ for random variables with finite variances, which is the ordinary Cauchy–Schwarz inequality applied to the centred variables $U - \mathbb{E}[U]$ and $V - \mathbb{E}[V]$.

<aside>

**Property 5 (Cramér–Rao lower bound) [6, 11, 12].** Let $\hat{\psi}(X)$ be an estimator with $\mathbb{E}_{\theta}[\hat{\psi}(X)] = \psi(\theta)$ and $\operatorname{Var}_{\theta}[\hat{\psi}(X)] < \infty$, and assume that $\int \hat{\psi}(x)\,p(x|\theta)\,d\mu(x)$ can be differentiated under the integral sign and that $I_X(\theta) > 0$. Then

$$
\operatorname{Var}_{\theta}\left[\hat{\psi}(X)\right] \ge \frac{1}{I_X(\theta)}\left(\frac{d\psi(\theta)}{d\theta}\right)^2.
$$

In particular, every unbiased estimator of $\theta$ (the case $\psi(\theta) = \theta$) based on $n$ i.i.d. observations has variance at least $\frac{1}{n I_X(\theta)}$.

</aside>

*Proof.* Differentiating $\psi(\theta) = \int \hat{\psi}(x)\,p(x|\theta)\,d\mu(x)$ under the integral sign and using the second fact,

$$
\frac{d\psi(\theta)}{d\theta} = \int \hat{\psi}(x)\,\frac{d\,p(x|\theta)}{d\theta}\,d\mu(x) = \int \hat{\psi}(x)\,s(\theta|x)\,p(x|\theta)\,d\mu(x) = \mathbb{E}_{\theta}\left[\hat{\psi}(X)\,s(\theta|X)\right] = \operatorname{Cov}_{\theta}\left[\hat{\psi}(X), s(\theta|X)\right],
$$

where the last step uses $\mathbb{E}_{\theta}[s(\theta|X)] = 0$. By the Cauchy–Schwarz inequality for covariances,

$$
\operatorname{Cov}_{\theta}\left[\hat{\psi}(X), s(\theta|X)\right]^2 \le \operatorname{Var}_{\theta}\left[\hat{\psi}(X)\right]\operatorname{Var}_{\theta}\left[s(\theta|X)\right] = \operatorname{Var}_{\theta}\left[\hat{\psi}(X)\right] I_X(\theta).
$$

Dividing by $I_X(\theta) > 0$ gives the bound. For $n$ i.i.d. observations, replace $I_X(\theta)$ by $I_{X^n}(\theta) = n\,I_X(\theta)$ (Property 2).

The bound gives the name "information" its meaning: the more information the data carry about $\theta$, the smaller the variance an unbiased estimator can hope for. The bound can be attained: the sample mean of $n$ draws from $\mathcal{N}(m, \sigma^2)$ is unbiased with variance $\frac{\sigma^2}{n} = \frac{1}{n I_X(m)}$ by Example 2.

The **maximum likelihood estimator** (MLE) $\hat{\theta}_n$ is the value of $\theta$ that maximizes the log-likelihood $\sum_{i=1}^{n}\log p(X_i|\theta)$ of $n$ observations. It is **consistent** if it converges in probability to the true parameter $\theta_0$ as $n \to \infty$. We write $Z_n \xrightarrow{d} \mathcal{N}(0, v)$ when the distribution of $Z_n$ approaches the normal distribution $\mathcal{N}(0, v)$ (convergence in distribution).

<aside>

**Property 6 (asymptotic normality of the MLE) [7, 10, 14].** Let $\hat{\theta}_n$ be the MLE computed from $n$ i.i.d. observations of $p(x|\theta_0)$. Under regularity conditions stronger than (R1)–(R5) (consistency of $\hat{\theta}_n$, and a third derivative of $\log p(x|\theta)$ in $\theta$ dominated by an integrable function near $\theta_0$),

$$
\sqrt{n}\left(\hat{\theta}_n - \theta_0\right) \xrightarrow{d} \mathcal{N}\left(0, \frac{1}{I_X(\theta_0)}\right).
$$

</aside>

<details>
<summary>Proof sketch of Property 6</summary>

Write $l_n(\theta) = \sum_{i=1}^{n}\log p(X_i|\theta)$ for the log-likelihood of the sample. The MLE satisfies $\frac{d l_n(\theta)}{d\theta}\Big|_{\theta = \hat{\theta}_n} = 0$, and a first-order Taylor expansion of $\frac{d l_n(\theta)}{d\theta}$ around $\theta_0$ gives

$$
0 = \frac{d l_n(\theta)}{d\theta}\bigg|_{\theta = \theta_0} + \left(\hat{\theta}_n - \theta_0\right)\frac{d^2 l_n(\theta)}{d\theta^2}\bigg|_{\theta = \tilde{\theta}_n}
$$

for some $\tilde{\theta}_n$ between $\hat{\theta}_n$ and $\theta_0$. Hence

$$
\sqrt{n}\left(\hat{\theta}_n - \theta_0\right) = \frac{\dfrac{1}{\sqrt{n}}\,\dfrac{d l_n(\theta)}{d\theta}\Big|_{\theta = \theta_0}}{-\dfrac{1}{n}\,\dfrac{d^2 l_n(\theta)}{d\theta^2}\Big|_{\theta = \tilde{\theta}_n}}.
$$

- **Numerator.** $\frac{d l_n(\theta)}{d\theta}\big|_{\theta = \theta_0} = \sum_{i=1}^{n} s(\theta_0|X_i)$ is a sum of i.i.d. variables with mean $0$ (Proposition 2) and variance $I_X(\theta_0)$ (equation $(11)$). By the central limit theorem (a sum of $n$ i.i.d. variables with mean $0$ and variance $v$, divided by $\sqrt{n}$, converges in distribution to $\mathcal{N}(0, v)$), the numerator converges in distribution to $\mathcal{N}(0, I_X(\theta_0))$.
- **Denominator.** At $\theta_0$, the denominator is $-\frac{1}{n}\sum_{i=1}^{n}\frac{d^2}{d\theta^2}\log p(X_i|\theta)\big|_{\theta = \theta_0}$, which converges to $-\mathbb{E}_{\theta_0}\left[\frac{d^2}{d\theta^2}\log p(X|\theta)\big|_{\theta = \theta_0}\right] = I_X(\theta_0)$ by the law of large numbers (an average of i.i.d. variables converges to their expectation) and Property 1. Consistency of $\hat{\theta}_n$ (hence of $\tilde{\theta}_n$) and the domination of the third derivative show that replacing $\theta_0$ by $\tilde{\theta}_n$ does not change the limit.

By Slutsky's theorem (if $A_n \xrightarrow{d} A$ and $B_n$ converges in probability to a constant $b \neq 0$, then $A_n/B_n \xrightarrow{d} A/b$), the ratio converges to $\mathcal{N}\left(0, I_X(\theta_0)/I_X(\theta_0)^2\right) = \mathcal{N}\left(0, 1/I_X(\theta_0)\right)$. The rigorous version of the last step, with the exact conditions, is in Chapter 6 of [7] and Sections 5.5–5.6 of [14].

</details>

Together with Property 5, Property 6 says that the variance of the MLE is asymptotically $\frac{1}{n I_X(\theta_0)}$, the Cramér–Rao bound for $n$ observations: the Fisher information sets the precision that the MLE reaches for large samples.

## The Fisher information matrix

Most models have more than one parameter: a normal distribution has a mean and a variance, a neural network has millions of weights. Let $\boldsymbol{\theta} = (\theta_1, \dots, \theta_d)^\top$. The derivative of the log-likelihood becomes the score vector

$$
\mathbf{s}(\boldsymbol{\theta}|x) = \nabla_{\boldsymbol{\theta}}\log p(x|\boldsymbol{\theta}) = \begin{bmatrix} \dfrac{\partial \log p(x|\boldsymbol{\theta})}{\partial\theta_1} \\ \vdots \\ \dfrac{\partial \log p(x|\boldsymbol{\theta})}{\partial\theta_d} \end{bmatrix},
$$

and by Proposition 2 each of its components has mean zero. We write $s_i(\boldsymbol{\theta}|x) = \frac{\partial \log p(x|\boldsymbol{\theta})}{\partial\theta_i}$ for the $i$-th component of the score.

<aside>

**Definition (Fisher information matrix) [3, 5].** The Fisher information matrix of $X$ at $\boldsymbol{\theta}$ is the $d \times d$ matrix

$$
\mathbf{F}(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\theta}}\left[\mathbf{s}(\boldsymbol{\theta}|X)\,\mathbf{s}(\boldsymbol{\theta}|X)^\top\right], \qquad F_{ij}(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\theta}}\left[\frac{\partial \log p(X|\boldsymbol{\theta})}{\partial\theta_i}\,\frac{\partial \log p(X|\boldsymbol{\theta})}{\partial\theta_j}\right]. \tag{15}
$$

For $d = 1$ it reduces to the Fisher information $I_X(\theta)$. When we need to name the random variable, we write $\mathbf{F}_X(\boldsymbol{\theta})$.

</aside>

### Properties of the Fisher information matrix

<aside>

**Property 7 (covariance of the score).** $\mathbf{F}(\boldsymbol{\theta}) = \operatorname{Cov}_{\boldsymbol{\theta}}\left[\mathbf{s}(\boldsymbol{\theta}|X)\right]$. Consequently $\mathbf{F}(\boldsymbol{\theta})$ is symmetric and positive semidefinite, and for every $\mathbf{v} \in \mathbb{R}^d$,

$$
\mathbf{v}^\top\mathbf{F}(\boldsymbol{\theta})\,\mathbf{v} = \operatorname{Var}_{\boldsymbol{\theta}}\left[\mathbf{v}^\top\mathbf{s}(\boldsymbol{\theta}|X)\right] \ge 0.
$$

</aside>

*Proof.* Entry by entry,

$$
\operatorname{Cov}_{\boldsymbol{\theta}}\left[s_i(\boldsymbol{\theta}|X), s_j(\boldsymbol{\theta}|X)\right] = \mathbb{E}_{\boldsymbol{\theta}}\left[s_i(\boldsymbol{\theta}|X)\,s_j(\boldsymbol{\theta}|X)\right] - \mathbb{E}_{\boldsymbol{\theta}}\left[s_i(\boldsymbol{\theta}|X)\right]\mathbb{E}_{\boldsymbol{\theta}}\left[s_j(\boldsymbol{\theta}|X)\right] = F_{ij}(\boldsymbol{\theta}),
$$

because both means are zero by $(10)$. Symmetry follows from $s_i(\boldsymbol{\theta}|X)\,s_j(\boldsymbol{\theta}|X) = s_j(\boldsymbol{\theta}|X)\,s_i(\boldsymbol{\theta}|X)$, which gives $F_{ij}(\boldsymbol{\theta}) = F_{ji}(\boldsymbol{\theta})$. For any $\mathbf{v}$, by linearity of expectation,

$$
\mathbf{v}^\top\mathbf{F}(\boldsymbol{\theta})\,\mathbf{v} = \sum_{i=1}^{d}\sum_{j=1}^{d} v_i\,\mathbb{E}_{\boldsymbol{\theta}}\left[s_i(\boldsymbol{\theta}|X)\,s_j(\boldsymbol{\theta}|X)\right]v_j = \mathbb{E}_{\boldsymbol{\theta}}\left[\left(\sum_{i=1}^{d} v_i\,s_i(\boldsymbol{\theta}|X)\right)^2\right] = \mathbb{E}_{\boldsymbol{\theta}}\left[\left(\mathbf{v}^\top\mathbf{s}(\boldsymbol{\theta}|X)\right)^2\right] \ge 0,
$$

and the last expectation is the variance of $\mathbf{v}^\top\mathbf{s}(\boldsymbol{\theta}|X)$, whose mean $\mathbf{v}^\top\mathbb{E}_{\boldsymbol{\theta}}\left[\mathbf{s}(\boldsymbol{\theta}|X)\right]$ is zero.

For a unit vector $\mathbf{v}$, $\mathbf{v}^\top\mathbf{s}(\boldsymbol{\theta}|x)$ is the directional derivative of $\log p(x|\boldsymbol{\theta})$ in the direction $\mathbf{v}$. So $\mathbf{v}^\top\mathbf{F}(\boldsymbol{\theta})\,\mathbf{v}$ measures how strongly the distribution reacts when the parameter moves along $\mathbf{v}$: directions that change the distribution a lot have a large "Fisher length".

<aside>

**Property 8 (Hessian form) [6, 9].** Under (R1)–(R4),

$$
\mathbf{F}(\boldsymbol{\theta}) = -\mathbb{E}_{\boldsymbol{\theta}}\left[\nabla^2_{\boldsymbol{\theta}}\log p(X|\boldsymbol{\theta})\right].
$$

</aside>

*Proof.* As in Property 1, the quotient rule gives

$$
\frac{\partial^2 \log p(x|\boldsymbol{\theta})}{\partial\theta_i\,\partial\theta_j} = \frac{1}{p(x|\boldsymbol{\theta})}\,\frac{\partial^2 p(x|\boldsymbol{\theta})}{\partial\theta_i\,\partial\theta_j} - \frac{1}{p(x|\boldsymbol{\theta})^2}\,\frac{\partial p(x|\boldsymbol{\theta})}{\partial\theta_i}\,\frac{\partial p(x|\boldsymbol{\theta})}{\partial\theta_j} = \frac{1}{p(x|\boldsymbol{\theta})}\,\frac{\partial^2 p(x|\boldsymbol{\theta})}{\partial\theta_i\,\partial\theta_j} - s_i(\boldsymbol{\theta}|x)\,s_j(\boldsymbol{\theta}|x).
$$

By (R4), the first term has expectation $\int_{\mathcal{A}} \frac{\partial^2 p(x|\boldsymbol{\theta})}{\partial\theta_i\,\partial\theta_j}\,d\mu(x) = \frac{\partial^2}{\partial\theta_i\,\partial\theta_j}\int_{\mathcal{A}} p(x|\boldsymbol{\theta})\,d\mu(x) = 0$. Hence the expectation of the left-hand side is $-\mathbb{E}_{\boldsymbol{\theta}}\left[s_i(\boldsymbol{\theta}|X)\,s_j(\boldsymbol{\theta}|X)\right] = -F_{ij}(\boldsymbol{\theta})$.

The diagonal entry $F_{ii}(\boldsymbol{\theta})$ is the Fisher information about $\theta_i$ when all other parameters are known. An off-diagonal entry $F_{ij}(\boldsymbol{\theta})$ is the covariance between the sensitivities to $\theta_i$ and to $\theta_j$. When it is non-zero, the two parameters affect the distribution in partly similar ways, and not knowing $\theta_j$ makes $\theta_i$ harder to estimate: by Property 12 below, the smallest possible variance for an unbiased estimator of $\theta_i$ becomes $\mathbf{e}_i^\top\mathbf{F}(\boldsymbol{\theta})^{-1}\mathbf{e}_i$, the $i$-th diagonal entry of $\mathbf{F}(\boldsymbol{\theta})^{-1}$, and this entry is at least $\frac{1}{F_{ii}(\boldsymbol{\theta})}$ whenever $\mathbf{F}(\boldsymbol{\theta}) \succ \mathbf{0}$. The last inequality is the Cauchy–Schwarz inequality

$$
\left(\mathbf{a}^\top\mathbf{b}\right)^2 \le \left(\mathbf{a}^\top\mathbf{F}(\boldsymbol{\theta})^{-1}\mathbf{a}\right)\left(\mathbf{b}^\top\mathbf{F}(\boldsymbol{\theta})\,\mathbf{b}\right)
$$

with $\mathbf{a} = \mathbf{b} = \mathbf{e}_i$, which gives $1 \le \left(\mathbf{e}_i^\top\mathbf{F}(\boldsymbol{\theta})^{-1}\mathbf{e}_i\right)F_{ii}(\boldsymbol{\theta})$.

<aside>

**Property 9 (independence).**

1. If $X_1, \dots, X_n$ are i.i.d., then $\mathbf{F}_{X^n}(\boldsymbol{\theta}) = n\,\mathbf{F}_{X_1}(\boldsymbol{\theta})$.
2. If $p(x, c|\boldsymbol{\theta}) = p_X(x|\boldsymbol{\theta}_1)\,p_C(c|\boldsymbol{\theta}_2)$ with $\boldsymbol{\theta} = (\boldsymbol{\theta}_1, \boldsymbol{\theta}_2)$ and no shared components, then the FIM is block-diagonal, with the FIM $\mathbf{F}_X(\boldsymbol{\theta}_1)$ of $p_X(\cdot|\boldsymbol{\theta}_1)$ and the FIM $\mathbf{F}_C(\boldsymbol{\theta}_2)$ of $p_C(\cdot|\boldsymbol{\theta}_2)$ on the diagonal:

$$
\mathbf{F}(\boldsymbol{\theta}) = \begin{bmatrix} \mathbf{F}_X(\boldsymbol{\theta}_1) & \mathbf{0} \\ \mathbf{0} & \mathbf{F}_C(\boldsymbol{\theta}_2) \end{bmatrix}.
$$

</aside>

*Proof.* (1) The score of the sample is $\sum_{i=1}^{n}\mathbf{s}(\boldsymbol{\theta}|X_i)$, a sum of independent vectors with mean zero, so its covariance is the sum of the $n$ equal covariances $\mathbf{F}_{X_1}(\boldsymbol{\theta})$. (2) Here $\log p(x, c|\boldsymbol{\theta}) = \log p_X(x|\boldsymbol{\theta}_1) + \log p_C(c|\boldsymbol{\theta}_2)$, so the gradient with respect to $\boldsymbol{\theta}_1$ is $\nabla_{\boldsymbol{\theta}_1}\log p_X(x|\boldsymbol{\theta}_1)$, which depends only on $x$, and the gradient with respect to $\boldsymbol{\theta}_2$ is $\nabla_{\boldsymbol{\theta}_2}\log p_C(c|\boldsymbol{\theta}_2)$, which depends only on $c$. The diagonal blocks are therefore $\mathbf{F}_X(\boldsymbol{\theta}_1)$ and $\mathbf{F}_C(\boldsymbol{\theta}_2)$, and by independence and $(10)$ the off-diagonal block is

$$
\mathbb{E}_{\boldsymbol{\theta}}\left[\nabla_{\boldsymbol{\theta}_1}\log p_X(X|\boldsymbol{\theta}_1)\,\nabla_{\boldsymbol{\theta}_2}\log p_C(C|\boldsymbol{\theta}_2)^\top\right] = \mathbb{E}_{\boldsymbol{\theta}}\left[\nabla_{\boldsymbol{\theta}_1}\log p_X(X|\boldsymbol{\theta}_1)\right]\mathbb{E}_{\boldsymbol{\theta}}\left[\nabla_{\boldsymbol{\theta}_2}\log p_C(C|\boldsymbol{\theta}_2)\right]^\top = \mathbf{0}.
$$

Part 2 is what CatCMA uses: its search distribution is a product of a Gaussian (continuous variables) and categorical distributions (discrete variables), so the FIM, and hence its inverse, splits into independent blocks [28].

<aside>

**Property 10 (reparameterization).** Let $\boldsymbol{\theta} = \varphi(\boldsymbol{\xi})$ with $\varphi$ differentiable and Jacobian $\mathbf{A} = \frac{\partial\boldsymbol{\theta}}{\partial\boldsymbol{\xi}}$, that is, $A_{ij} = \frac{\partial\theta_i}{\partial\xi_j}$. Write $\mathbf{F}_{\boldsymbol{\xi}}(\boldsymbol{\xi})$ for the FIM of the same family in the coordinates $\boldsymbol{\xi}$. Then, with $\boldsymbol{\theta} = \varphi(\boldsymbol{\xi})$,

$$
\nabla_{\boldsymbol{\xi}}\log p\left(x|\varphi(\boldsymbol{\xi})\right) = \mathbf{A}^\top\,\mathbf{s}(\boldsymbol{\theta}|x), \qquad \mathbf{F}_{\boldsymbol{\xi}}(\boldsymbol{\xi}) = \mathbf{A}^\top\,\mathbf{F}(\boldsymbol{\theta})\,\mathbf{A}. \tag{16}
$$

</aside>

*Proof.* By the chain rule, $\frac{\partial \log p(x|\varphi(\boldsymbol{\xi}))}{\partial\xi_j} = \sum_{i=1}^{d}\frac{\partial \log p(x|\boldsymbol{\theta})}{\partial\theta_i}\,\frac{\partial\theta_i}{\partial\xi_j}$, which is the first identity written entry by entry. Hence, since $\mathbf{A}$ is not random, $\mathbf{F}_{\boldsymbol{\xi}}(\boldsymbol{\xi}) = \mathbb{E}_{\boldsymbol{\theta}}\left[\mathbf{A}^\top\mathbf{s}(\boldsymbol{\theta}|X)\,\mathbf{s}(\boldsymbol{\theta}|X)^\top\mathbf{A}\right] = \mathbf{A}^\top\mathbf{F}(\boldsymbol{\theta})\,\mathbf{A}$.

This is the matrix version of Property 3. Note the contrast with the gradient of a loss, which transforms as $\nabla_{\boldsymbol{\xi}}\mathcal{L}(\varphi(\boldsymbol{\xi})) = \mathbf{A}^\top\nabla_{\boldsymbol{\theta}}\mathcal{L}(\boldsymbol{\theta})$: the FIM picks up $\mathbf{A}$ on *both* sides. This difference is what makes the natural gradient parameterization-invariant (Theorem 3).

<aside>

**Property 11 (singular directions).** For $\mathbf{v} \in \mathbb{R}^d$, $\mathbf{v}^\top\mathbf{F}(\boldsymbol{\theta})\mathbf{v} = 0$ if and only if $\mathbf{v}^\top\mathbf{s}(\boldsymbol{\theta}|X) = 0$ almost surely. In particular, if moving along $\mathbf{v}$ does not change the distribution, $p(x|\boldsymbol{\theta} + t\mathbf{v}) = p(x|\boldsymbol{\theta})$ for all $x$ and all small $t$, then $\mathbf{F}(\boldsymbol{\theta})\mathbf{v} = \mathbf{0}$, so $\mathbf{F}(\boldsymbol{\theta})$ is singular.

</aside>

*Proof.* By Property 7, $\mathbf{v}^\top\mathbf{F}(\boldsymbol{\theta})\,\mathbf{v} = \mathbb{E}_{\boldsymbol{\theta}}\left[\left(\mathbf{v}^\top\mathbf{s}(\boldsymbol{\theta}|X)\right)^2\right]$, which is zero if and only if $\mathbf{v}^\top\mathbf{s}(\boldsymbol{\theta}|X) = 0$ almost surely. For the second claim, differentiating $p(x|\boldsymbol{\theta} + t\mathbf{v}) = p(x|\boldsymbol{\theta})$ at $t = 0$ gives $\mathbf{v}^\top\nabla_{\boldsymbol{\theta}}\,p(x|\boldsymbol{\theta}) = 0$, so $\mathbf{v}^\top\mathbf{s}(\boldsymbol{\theta}|x) = 0$ for all $x$, and $\mathbf{F}(\boldsymbol{\theta})\,\mathbf{v} = \mathbb{E}_{\boldsymbol{\theta}}\left[\mathbf{s}(\boldsymbol{\theta}|X)\left(\mathbf{s}(\boldsymbol{\theta}|X)^\top\mathbf{v}\right)\right] = \mathbf{0}$.

**Example (softmax logits).** A categorical distribution over $K$ classes is often written with logits $\mathbf{z} \in \mathbb{R}^K$ and probabilities $q_k = e^{z_k}/\sum_j e^{z_j}$. For an outcome $c$ (a class index), $\log q_c = z_c - \log\sum_j e^{z_j}$, so the score with respect to $\mathbf{z}$ is $\nabla_{\mathbf{z}}\log q_c = \mathbf{e}_c - \mathbf{q}$, and $\mathbf{1}^\top(\mathbf{e}_c - \mathbf{q}) = 1 - 1 = 0$. Adding the same constant to all logits does not change $\mathbf{q}$, and indeed $\mathbf{F}(\mathbf{z})\,\mathbf{1} = \mathbf{0}$. The natural gradient below needs the inverse of the FIM, which is why CatCMA keeps only $K - 1$ free probabilities instead of all $K$ [28].

<aside>

**Property 12 (matrix versions of Properties 4 and 5).**

1. **Cramér–Rao.** If $\mathbf{F}(\boldsymbol{\theta}) \succ \mathbf{0}$ and $\hat{\boldsymbol{\theta}}(X)$ is an unbiased estimator of $\boldsymbol{\theta}$ whose mean can be differentiated under the integral sign, then $\operatorname{Cov}_{\boldsymbol{\theta}}\left[\hat{\boldsymbol{\theta}}(X)\right] \succeq \mathbf{F}(\boldsymbol{\theta})^{-1}$.
2. **No statistic creates information.** For a statistic $T = t(X)$ (discrete case, as in Property 4), $\mathbf{F}_X(\boldsymbol{\theta}) \succeq \mathbf{F}_T(\boldsymbol{\theta})$, with equality if $T$ is sufficient.

</aside>

<details>
<summary>Proof of Property 12</summary>

(1) Write $\hat{\theta}_i(X)$ for the $i$-th entry of $\hat{\boldsymbol{\theta}}(X)$. Differentiating $\mathbb{E}_{\boldsymbol{\theta}}[\hat{\theta}_i(X)] = \theta_i$ with respect to $\theta_j$ under the integral sign and using the second fact gives

$$
\mathbb{E}_{\boldsymbol{\theta}}\left[\hat{\theta}_i(X)\,s_j(\boldsymbol{\theta}|X)\right] = \int \hat{\theta}_i(x)\,\frac{\partial p(x|\boldsymbol{\theta})}{\partial\theta_j}\,d\mu(x) = \frac{\partial\theta_i}{\partial\theta_j} = \begin{cases} 1, & i = j, \\ 0, & i \neq j, \end{cases}
$$

that is, $\mathbb{E}_{\boldsymbol{\theta}}\left[\hat{\boldsymbol{\theta}}(X)\,\mathbf{s}(\boldsymbol{\theta}|X)^\top\right] = \mathbf{I}_d$. Since $\mathbb{E}_{\boldsymbol{\theta}}[\mathbf{s}(\boldsymbol{\theta}|X)] = \mathbf{0}$, this matrix is also the cross-covariance $\operatorname{Cov}_{\boldsymbol{\theta}}\left[\hat{\boldsymbol{\theta}}(X), \mathbf{s}(\boldsymbol{\theta}|X)\right]$. Fix $\mathbf{a} \in \mathbb{R}^d$ with $\mathbf{a} \neq \mathbf{0}$ (the case $\mathbf{a} = \mathbf{0}$ is trivial) and set $\mathbf{b} = \mathbf{F}(\boldsymbol{\theta})^{-1}\mathbf{a}$. Then

$$
\operatorname{Cov}_{\boldsymbol{\theta}}\left[\mathbf{a}^\top\hat{\boldsymbol{\theta}}(X), \mathbf{b}^\top\mathbf{s}(\boldsymbol{\theta}|X)\right] = \mathbf{a}^\top\mathbf{I}_d\,\mathbf{b} = \mathbf{a}^\top\mathbf{F}(\boldsymbol{\theta})^{-1}\mathbf{a}, \qquad \operatorname{Var}_{\boldsymbol{\theta}}\left[\mathbf{b}^\top\mathbf{s}(\boldsymbol{\theta}|X)\right] = \mathbf{b}^\top\mathbf{F}(\boldsymbol{\theta})\,\mathbf{b} = \mathbf{a}^\top\mathbf{F}(\boldsymbol{\theta})^{-1}\mathbf{a}.
$$

By the Cauchy–Schwarz inequality for covariances,

$$
\mathbf{a}^\top\operatorname{Cov}_{\boldsymbol{\theta}}\left[\hat{\boldsymbol{\theta}}(X)\right]\mathbf{a} = \operatorname{Var}_{\boldsymbol{\theta}}\left[\mathbf{a}^\top\hat{\boldsymbol{\theta}}(X)\right] \ge \frac{\operatorname{Cov}_{\boldsymbol{\theta}}\left[\mathbf{a}^\top\hat{\boldsymbol{\theta}}(X), \mathbf{b}^\top\mathbf{s}(\boldsymbol{\theta}|X)\right]^2}{\operatorname{Var}_{\boldsymbol{\theta}}\left[\mathbf{b}^\top\mathbf{s}(\boldsymbol{\theta}|X)\right]} = \frac{\left(\mathbf{a}^\top\mathbf{F}(\boldsymbol{\theta})^{-1}\mathbf{a}\right)^2}{\mathbf{a}^\top\mathbf{F}(\boldsymbol{\theta})^{-1}\mathbf{a}} = \mathbf{a}^\top\mathbf{F}(\boldsymbol{\theta})^{-1}\mathbf{a}.
$$

Since this holds for every $\mathbf{a}$, $\operatorname{Cov}_{\boldsymbol{\theta}}\left[\hat{\boldsymbol{\theta}}(X)\right] \succeq \mathbf{F}(\boldsymbol{\theta})^{-1}$.

(2) The decomposition $(14)$ from the proof of Property 4 holds coordinate by coordinate: $\mathbf{s}(\boldsymbol{\theta}|x) = \mathbf{s}_T(\boldsymbol{\theta}|x) + \mathbf{s}_{X|T}(\boldsymbol{\theta}|x)$, where $\mathbf{s}_T(\boldsymbol{\theta}|x) = \nabla_{\boldsymbol{\theta}}\log p_T(t(x)|\boldsymbol{\theta})$ and $\mathbf{s}_{X|T}(\boldsymbol{\theta}|x) = \nabla_{\boldsymbol{\theta}}\log p_{X|T}(x|t(x), \boldsymbol{\theta})$, with $\mathbb{E}_{\boldsymbol{\theta}}\left[\mathbf{s}_{X|T}(\boldsymbol{\theta}|X) \mid T\right] = \mathbf{0}$. The same tower argument gives $\mathbb{E}_{\boldsymbol{\theta}}\left[\mathbf{s}_T(\boldsymbol{\theta}|X)\,\mathbf{s}_{X|T}(\boldsymbol{\theta}|X)^\top\right] = \mathbf{0}$, hence

$$
\mathbf{F}_X(\boldsymbol{\theta}) = \mathbf{F}_T(\boldsymbol{\theta}) + \mathbb{E}_{\boldsymbol{\theta}}\left[\mathbf{s}_{X|T}(\boldsymbol{\theta}|X)\,\mathbf{s}_{X|T}(\boldsymbol{\theta}|X)^\top\right] \succeq \mathbf{F}_T(\boldsymbol{\theta}).
$$

If $T$ is sufficient, $\mathbf{s}_{X|T}(\boldsymbol{\theta}|x) = \mathbf{0}$ for every $x$, and the two matrices are equal.

</details>

### Examples of Fisher information matrices

**Example 4 (normal distribution, two parameters).** For $\mathcal{N}(m, \sigma^2)$ with $\boldsymbol{\theta} = (m, \sigma)$, the two components of the score are

$$
\frac{\partial \log p(x|m, \sigma)}{\partial m} = \frac{x - m}{\sigma^2}, \qquad \frac{\partial \log p(x|m, \sigma)}{\partial\sigma} = -\frac{1}{\sigma} + \frac{(x - m)^2}{\sigma^3},
$$

as in Examples 2 and 3. The diagonal entries of the FIM are $\frac{1}{\sigma^2}$ and $\frac{2}{\sigma^2}$ by Examples 2 and 3, and the off-diagonal entry is

$$
\mathbb{E}_{\boldsymbol{\theta}}\left[\frac{X - m}{\sigma^2}\left(-\frac{1}{\sigma} + \frac{(X - m)^2}{\sigma^3}\right)\right] = \frac{\mathbb{E}_{\boldsymbol{\theta}}\left[(X - m)^3\right] - \sigma^2\,\mathbb{E}_{\boldsymbol{\theta}}[X - m]}{\sigma^5} = 0,
$$

because the odd central moments of a normal distribution vanish. Hence $\mathbf{F}(m, \sigma) = \operatorname{diag}\left(\frac{1}{\sigma^2}, \frac{2}{\sigma^2}\right)$. With the variance $v = \sigma^2$ instead, the Jacobian of $(m, v) \mapsto (m, \sqrt{v})$ is $\mathbf{A} = \operatorname{diag}\left(1, \frac{1}{2\sqrt{v}}\right)$, and $(16)$ gives the FIM $\operatorname{diag}\left(\frac{1}{v}, \frac{1}{2v^2}\right)$ in the coordinates $(m, v)$. For a multivariate normal $\mathcal{N}(\mathbf{m}, \mathbf{C})$ with $\mathbf{C}$ known, the score with respect to $\mathbf{m}$ is $\mathbf{C}^{-1}(\mathbf{x} - \mathbf{m})$, so the FIM of the mean is $\mathbf{C}^{-1}\,\mathbb{E}\left[(\mathbf{x} - \mathbf{m})(\mathbf{x} - \mathbf{m})^\top\right]\mathbf{C}^{-1} = \mathbf{C}^{-1}$.

**Example 5 (categorical distribution).** Let $\mathbf{c} \in \{\mathbf{e}_1, \dots, \mathbf{e}_K\}$ be a one-hot vector with $P(\mathbf{c} = \mathbf{e}_k) = q_k$. To avoid the singularity of Property 11, use the $K - 1$ free parameters $\mathbf{q} = (q_1, \dots, q_{K-1})^\top$ and $q_K = 1 - \sum_{k<K} q_k$. Then

$$
\mathbf{F}(\mathbf{q}) = \operatorname{diag}\left(\frac{1}{q_1}, \dots, \frac{1}{q_{K-1}}\right) + \frac{1}{q_K}\mathbf{1}\mathbf{1}^\top, \qquad \mathbf{F}(\mathbf{q})^{-1} = \operatorname{diag}(\mathbf{q}) - \mathbf{q}\mathbf{q}^\top. \tag{17}
$$

*Proof.* From $\log p(\mathbf{c}|\mathbf{q}) = \sum_{k<K} c_k\log q_k + c_K\log\left(1 - \sum_{k<K} q_k\right)$, the $k$-th component of the score is

$$
\frac{\partial \log p(\mathbf{c}|\mathbf{q})}{\partial q_k} = \frac{c_k}{q_k} - \frac{c_K}{q_K}, \qquad k = 1, \dots, K - 1.
$$

For a one-hot vector, $c_k c_l = 0$ when $k \neq l$ and $c_k^2 = c_k$, so $\mathbb{E}[c_k c_l]$ equals $q_k$ if $k = l$ and $0$ otherwise. In particular $\mathbb{E}[c_k c_K] = 0$ for $k < K$. The $(k, l)$ entry of the FIM is therefore

$$
\mathbb{E}\left[\left(\frac{c_k}{q_k} - \frac{c_K}{q_K}\right)\left(\frac{c_l}{q_l} - \frac{c_K}{q_K}\right)\right] = \frac{\mathbb{E}[c_k c_l]}{q_k q_l} + \frac{\mathbb{E}[c_K^2]}{q_K^2} = \begin{cases} \dfrac{1}{q_k} + \dfrac{1}{q_K}, & k = l, \\[0.3cm] \dfrac{1}{q_K}, & k \neq l, \end{cases}
$$

which is the matrix in $(17)$.

For the inverse, multiply out and use $\mathbf{1}^\top\mathbf{q} = 1 - q_K$:

$$
\left(\operatorname{diag}(\mathbf{q})^{-1} + \frac{\mathbf{1}\mathbf{1}^\top}{q_K}\right)\left(\operatorname{diag}(\mathbf{q}) - \mathbf{q}\mathbf{q}^\top\right) = \mathbf{I}_{K-1} - \mathbf{1}\mathbf{q}^\top + \frac{\mathbf{1}\mathbf{q}^\top}{q_K} - \frac{1 - q_K}{q_K}\mathbf{1}\mathbf{q}^\top = \mathbf{I}_{K-1}.
$$

For $K = 2$, the FIM is the number $\frac{1}{q_1} + \frac{1}{q_2} = \frac{1}{q_1(1 - q_1)}$, which is Example 1.

**Example 6 (exponential families).** Many common distributions (normal, Bernoulli, categorical, Poisson, exponential) can be written in one common form, and for all of them the FIM has a simple expression. An exponential family has densities $p(x|\boldsymbol{\eta}) = h(x)\exp\left(\boldsymbol{\eta}^\top\mathbf{T}(x) - \psi(\boldsymbol{\eta})\right)$, with natural parameter $\boldsymbol{\eta}$, sufficient statistic $\mathbf{T}(x)$ and log-partition function $\psi$. Its score is $\mathbf{s}(\boldsymbol{\eta}|x) = \mathbf{T}(x) - \nabla\psi(\boldsymbol{\eta})$, so:

- by Proposition 2, $\mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}(X)] = \nabla\psi(\boldsymbol{\eta})$;
- by Property 7, $\mathbf{F}(\boldsymbol{\eta}) = \operatorname{Cov}_{\boldsymbol{\eta}}\left[\mathbf{T}(X)\right]$;
- by Property 8, $\mathbf{F}(\boldsymbol{\eta}) = -\mathbb{E}_{\boldsymbol{\eta}}\left[\nabla^2_{\boldsymbol{\eta}}\log p(X|\boldsymbol{\eta})\right] = \nabla^2\psi(\boldsymbol{\eta})$, because the Hessian $\nabla^2_{\boldsymbol{\eta}}\log p(x|\boldsymbol{\eta}) = -\nabla^2\psi(\boldsymbol{\eta})$ does not depend on $x$.

The Bernoulli distribution is the case $T(x) = x$, $\eta = \log\frac{q}{1 - q}$ and $\psi(\eta) = \log(1 + e^\eta)$, which gives $I_X(\eta) = \frac{d^2\psi(\eta)}{d\eta^2} = q(1 - q)$. This agrees with Example 1 through Property 3: $I_X(q) = I_X(\eta)\left(\frac{d\eta}{dq}\right)^2 = q(1 - q)\cdot\frac{1}{q^2(1 - q)^2} = \frac{1}{q(1 - q)}$.

## The Fisher information matrix as a metric

In the motivation, we wanted to constrain the KL divergence between the current distribution and the new one, $D_{\mathrm{KL}}\left(p(\cdot|\boldsymbol{\theta}) \,\|\, p(\cdot|\boldsymbol{\theta} + \boldsymbol{\delta})\right)$, viewed as a function of the step $\boldsymbol{\delta}$. Like any smooth function, it can be approximated near $\boldsymbol{\delta} = \mathbf{0}$ by its second-order Taylor expansion. At $\boldsymbol{\delta} = \mathbf{0}$ the function equals $0$, its smallest possible value since the KL divergence is never negative, so its gradient at $\boldsymbol{\delta} = \mathbf{0}$ is zero and the expansion starts with a quadratic term. The next theorem shows that the matrix of this quadratic term is the FIM.

<aside>

**Theorem 1 (the FIM is the curvature of the KL divergence) [4, 5, 17].** Assume (R1)–(R5) and

- **(R6)** $\log p(x|\boldsymbol{\theta})$ is three times continuously differentiable in $\boldsymbol{\theta}$, and there are a neighbourhood $\mathcal{B}$ of $\boldsymbol{\theta}$ and a function $M(x)$ with $\mathbb{E}_{\boldsymbol{\theta}}[M(X)] < \infty$ such that $\left\lvert\frac{\partial^3 \log p(x|\tilde{\boldsymbol{\theta}})}{\partial\theta_i\,\partial\theta_j\,\partial\theta_k}\right\rvert \le M(x)$ for all $i, j, k$ and all $\tilde{\boldsymbol{\theta}} \in \mathcal{B}$.

Then, as $\boldsymbol{\delta} \to \mathbf{0}$,

$$
D_{\mathrm{KL}}\left(p(\cdot|\boldsymbol{\theta}) \,\|\, p(\cdot|\boldsymbol{\theta} + \boldsymbol{\delta})\right) = \frac{1}{2}\,\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta})\,\boldsymbol{\delta} + O\left(\lVert\boldsymbol{\delta}\rVert_2^3\right). \tag{18}
$$

If, in addition, (R6) holds uniformly on a neighbourhood of $\boldsymbol{\theta}$ and $\mathbf{F}(\boldsymbol{\theta})$ is continuous in $\boldsymbol{\theta}$, the reverse divergence $D_{\mathrm{KL}}\left(p(\cdot|\boldsymbol{\theta} + \boldsymbol{\delta}) \,\|\, p(\cdot|\boldsymbol{\theta})\right)$ has the same quadratic term, with a remainder $o\left(\lVert\boldsymbol{\delta}\rVert_2^2\right)$.

</aside>

<details>
<summary>Proof of Theorem 1</summary>

Fix $x$ and let $\gamma(t) = \log p(x|\boldsymbol{\theta} + t\boldsymbol{\delta})$ for $t \in [0, 1]$, with $\boldsymbol{\delta}$ small enough that $\boldsymbol{\theta} + t\boldsymbol{\delta} \in \mathcal{B}$. Taylor's theorem with the Lagrange remainder gives, for some $\tau \in (0, 1)$,

$$
\gamma(1) = \gamma(0) + \frac{d\gamma}{dt}(0) + \frac{1}{2}\,\frac{d^2\gamma}{dt^2}(0) + \frac{1}{6}\,\frac{d^3\gamma}{dt^3}(\tau).
$$

By the chain rule, $\frac{d\gamma}{dt}(0) = \boldsymbol{\delta}^\top\mathbf{s}(\boldsymbol{\theta}|x)$ and $\frac{d^2\gamma}{dt^2}(0) = \boldsymbol{\delta}^\top\nabla^2_{\boldsymbol{\theta}}\log p(x|\boldsymbol{\theta})\,\boldsymbol{\delta}$, so

$$
\log p(x|\boldsymbol{\theta} + \boldsymbol{\delta}) = \log p(x|\boldsymbol{\theta}) + \boldsymbol{\delta}^\top\mathbf{s}(\boldsymbol{\theta}|x) + \frac{1}{2}\boldsymbol{\delta}^\top\nabla^2_{\boldsymbol{\theta}}\log p(x|\boldsymbol{\theta})\,\boldsymbol{\delta} + R(x),
$$

where the remainder is

$$
R(x) = \frac{1}{6}\,\frac{d^3\gamma}{dt^3}(\tau) = \frac{1}{6}\sum_{i=1}^{d}\sum_{j=1}^{d}\sum_{k=1}^{d}\frac{\partial^3 \log p(x|\boldsymbol{\theta} + \tau\boldsymbol{\delta})}{\partial\theta_i\,\partial\theta_j\,\partial\theta_k}\,\delta_i\delta_j\delta_k.
$$

Since $\lvert\delta_i\rvert \le \lVert\boldsymbol{\delta}\rVert_2$ for each $i$, (R6) gives $\lvert R(x)\rvert \le \frac{d^3}{6}M(x)\lVert\boldsymbol{\delta}\rVert_2^3$. Now take the expectation of $\log p(X|\boldsymbol{\theta}) - \log p(X|\boldsymbol{\theta} + \boldsymbol{\delta})$ for $X \sim p(\cdot|\boldsymbol{\theta})$:

$$
\begin{align*}
D_{\mathrm{KL}}\left(p(\cdot|\boldsymbol{\theta}) \,\|\, p(\cdot|\boldsymbol{\theta} + \boldsymbol{\delta})\right)
&= -\boldsymbol{\delta}^\top\,\mathbb{E}_{\boldsymbol{\theta}}\left[\mathbf{s}(\boldsymbol{\theta}|X)\right] - \frac{1}{2}\boldsymbol{\delta}^\top\,\mathbb{E}_{\boldsymbol{\theta}}\left[\nabla^2_{\boldsymbol{\theta}}\log p(X|\boldsymbol{\theta})\right]\boldsymbol{\delta} - \mathbb{E}_{\boldsymbol{\theta}}\left[R(X)\right] \\
&= 0 + \frac{1}{2}\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta})\,\boldsymbol{\delta} - \mathbb{E}_{\boldsymbol{\theta}}\left[R(X)\right] && \text{(Proposition 2 and Property 8)}
\end{align*}
$$

and $\left\lvert\mathbb{E}_{\boldsymbol{\theta}}[R(X)]\right\rvert \le \frac{d^3}{6}\,\mathbb{E}_{\boldsymbol{\theta}}[M(X)]\,\lVert\boldsymbol{\delta}\rVert_2^3 = O(\lVert\boldsymbol{\delta}\rVert_2^3)$. This proves $(18)$.

For the reverse divergence, apply the same expansion with base point $\boldsymbol{\theta} + \boldsymbol{\delta}$ and step $-\boldsymbol{\delta}$. With uniform constants, this gives $D_{\mathrm{KL}}\left(p(\cdot|\boldsymbol{\theta} + \boldsymbol{\delta}) \,\|\, p(\cdot|\boldsymbol{\theta})\right) = \frac{1}{2}\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta} + \boldsymbol{\delta})\,\boldsymbol{\delta} + O(\lVert\boldsymbol{\delta}\rVert_2^3)$, and continuity of the FIM gives $\boldsymbol{\delta}^\top\left(\mathbf{F}(\boldsymbol{\theta} + \boldsymbol{\delta}) - \mathbf{F}(\boldsymbol{\theta})\right)\boldsymbol{\delta} = o(\lVert\boldsymbol{\delta}\rVert_2^2)$.

</details>

The KL divergence is not symmetric, but to second order it is: both directions are governed by the same quadratic form. So $\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta})\boldsymbol{\delta}$ is (twice) the amount by which a small step $\boldsymbol{\delta}$ changes the distribution, measured in a way that has nothing to do with the coordinates. For the normal mean (Example 2), $\frac{1}{2}I_X(m)\,\delta^2 = \frac{\delta^2}{2\sigma^2}$ is exactly the KL divergence $(4)$ of the motivation, with no remainder.

**Example 7 (Bernoulli near the boundary).** Take the same Euclidean step $\delta = 0.001$ in $q$ at three points:

| $q$ | $I_X(q) = \frac{1}{q(1 - q)}$ | $\frac{1}{2}I_X(q)\,\delta^2$ | exact $D_{\mathrm{KL}}\left(p(\cdot \mid q) \,\Vert\, p(\cdot \mid q + \delta)\right)$ |
| --- | --- | --- | --- |
| $0.5$ | $4$ | $2.000 \times 10^{-6}$ | $2.000 \times 10^{-6}$ |
| $0.1$ | $11.11$ | $5.556 \times 10^{-6}$ | $5.523 \times 10^{-6}$ |
| $0.01$ | $101.0$ | $5.051 \times 10^{-5}$ | $4.740 \times 10^{-5}$ |

The same parameter step changes the distribution about $25$ times more at $q = 0.01$ than at $q = 0.5$ (about $24$ times with the exact values). The quadratic approximation is accurate as long as $\delta$ is small compared with $q$; with $\delta = 0.01$ at $q = 0.01$ it would overestimate the exact value ($3.12 \times 10^{-3}$) by about $60\%$.

### The Fisher–Rao metric

Theorem 1 says that, near $\boldsymbol{\theta}$, the size of a small step $\boldsymbol{\delta}$ measured by the change of the distribution is $\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta})\boldsymbol{\delta}$ (up to a factor $2$), instead of the Euclidean $\boldsymbol{\delta}^\top\boldsymbol{\delta}$. The matrix used to measure lengths changes from point to point. A rule that assigns to each point $\boldsymbol{\theta}$ an inner product that varies smoothly with $\boldsymbol{\theta}$ is called a **Riemannian metric**. With it, we can measure the length of any curve: cut the curve into small pieces, measure each piece with the inner product at its location, and add up; in the limit, the sum becomes an integral. When $\mathbf{F}(\boldsymbol{\theta}) \succ \mathbf{0}$ on $\Theta$ and depends smoothly on $\boldsymbol{\theta}$, the inner product

$$
\langle\mathbf{u}, \mathbf{v}\rangle_{\boldsymbol{\theta}} = \mathbf{u}^\top\mathbf{F}(\boldsymbol{\theta})\,\mathbf{v}
$$

is a **Riemannian metric** on $\Theta$, the **Fisher–Rao metric** [11, 17]. The length of a smooth curve $\boldsymbol{\theta}(t)$, $t \in [a, b]$, is $\int_a^b\sqrt{\left(\frac{d\boldsymbol{\theta}(t)}{dt}\right)^\top\mathbf{F}(\boldsymbol{\theta}(t))\,\frac{d\boldsymbol{\theta}(t)}{dt}}\,dt$, and the Fisher–Rao distance between two distributions is the infimum of the lengths of the curves joining them.

**These lengths do not depend on the parameterization.** If $\boldsymbol{\theta}(t) = \varphi(\boldsymbol{\xi}(t))$, then $\frac{d\boldsymbol{\theta}}{dt} = \mathbf{A}\frac{d\boldsymbol{\xi}}{dt}$ by the chain rule, and by $(16)$,

$$
\left(\frac{d\boldsymbol{\theta}}{dt}\right)^\top\mathbf{F}(\boldsymbol{\theta})\,\frac{d\boldsymbol{\theta}}{dt} = \left(\frac{d\boldsymbol{\xi}}{dt}\right)^\top\mathbf{A}^\top\mathbf{F}(\boldsymbol{\theta})\,\mathbf{A}\,\frac{d\boldsymbol{\xi}}{dt} = \left(\frac{d\boldsymbol{\xi}}{dt}\right)^\top\mathbf{F}_{\boldsymbol{\xi}}(\boldsymbol{\xi})\,\frac{d\boldsymbol{\xi}}{dt},
$$

so the integrand, and hence every length and distance, is the same in both coordinate systems. This is the multivariate version of the scalar invariance $(13)$.

**Example 8 (the Fisher–Rao distance between two coins).** Reparameterize the Bernoulli family by $q = \sin^2\phi$ with $\phi \in (0, \pi/2)$. Then $\frac{dq}{d\phi} = 2\sin\phi\cos\phi$, and Property 3 gives

$$
I_X(\phi) = I_X(q)\left(\frac{dq}{d\phi}\right)^2 = \frac{(2\sin\phi\cos\phi)^2}{\sin^2\phi\,\cos^2\phi} = 4,
$$

a constant: in the coordinate $\phi$ the metric is Euclidean (up to the factor $4$). In one dimension, every curve from $q_1$ to $q_2$ must cover the interval between them, so the shortest one is the monotone path and

$$
d_{\mathrm{FR}}(q_1, q_2) = \left\lvert\int_{q_1}^{q_2}\sqrt{I_X(q)}\,dq\right\rvert = 2\left\lvert\arcsin\sqrt{q_2} - \arcsin\sqrt{q_1}\right\rvert.
$$

Thus $d_{\mathrm{FR}}(0.01, 0.02) \approx 0.0835$ while $d_{\mathrm{FR}}(0.50, 0.51) \approx 0.0200$: two coins that differ by $0.01$ in $q$ are about four times farther apart near the boundary than near the middle. Equal steps in $q$ are not equal steps between distributions, exactly as equal steps in latitude on a Mercator map are not equal distances on the Earth.

<img src="https://upload.wikimedia.org/wikipedia/commons/2/24/Tissot_indicatrix_world_map_Mercator_proj.svg" alt="Mercator projection of the world with Tissot's indicatrices of distortion" style="background:#fff; padding:8px;" />

*Figure 2. A Mercator map with Tissot's indicatrices. Every red circle has the same radius of 500 km on the Earth, yet the map coordinates draw them larger and larger toward the poles. Parameter coordinates distort distances between distributions in the same way: by Theorem 1, the parameters within a small KL radius $\varepsilon$ of $\boldsymbol{\theta}$ form approximately the ellipse $\{\boldsymbol{\delta} : \boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta})\boldsymbol{\delta} \le 2\varepsilon\}$, whose size and shape change from point to point. Source: Eric Gaba (Sting), [File:Tissot indicatrix world map Mercator proj.svg](https://commons.wikimedia.org/wiki/File:Tissot_indicatrix_world_map_Mercator_proj.svg), Wikimedia Commons, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*

**Why this metric and not another?** Čencov's theorem states that, on the probability distributions over a finite sample space, the Fisher–Rao metric is the only Riemannian metric (up to a constant factor) that is invariant under sufficient statistics, that is, that gives the same lengths whether it is computed from the data or from a sufficient statistic of the data (the precise statement uses maps between sample spaces called Markov embeddings) [15, 16, 17]. We do not prove the uniqueness part here; it is the subject of [15] and [16]. The invariance part is Property 12(2): if $T$ is sufficient, $\mathbf{F}_T = \mathbf{F}_X$, so replacing the data by a sufficient statistic does not change any Fisher length.

## The natural gradient

We can now return to the question of the motivation: what is the best step when its size is measured by the change of the distribution?

### Steepest descent in the Fisher metric

Recall the local problem $(6)$: minimize the linear approximation of the loss, subject to a KL divergence of at most $\varepsilon$ between the current distribution and the new one. By Theorem 1, for small steps the constraint is, up to terms of order $\lVert\boldsymbol{\delta}\rVert_2^3$,

$$
\frac{1}{2}\,\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta}_t)\,\boldsymbol{\delta} \le \varepsilon.
$$

If we replace the KL constraint by this quadratic approximation, we obtain a problem of the same form as $(2)$, except that the length of a step is now measured by $\sqrt{\boldsymbol{\delta}^\top\mathbf{G}\boldsymbol{\delta}}$ with $\mathbf{G} = \mathbf{F}(\boldsymbol{\theta}_t)$, instead of $\lVert\boldsymbol{\delta}\rVert_2 = \sqrt{\boldsymbol{\delta}^\top\boldsymbol{\delta}}$. The next theorem solves this problem for any symmetric positive definite matrix $\mathbf{G}$.

Its proof uses the **square root of a symmetric positive definite matrix**. By the spectral theorem, such a matrix can be written $\mathbf{G} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^\top$, where $\mathbf{U}$ is orthogonal ($\mathbf{U}^\top\mathbf{U} = \mathbf{I}_d$) and $\boldsymbol{\Lambda}$ is diagonal with the eigenvalues of $\mathbf{G}$, all positive, on its diagonal. The matrix $\mathbf{G}^{1/2} = \mathbf{U}\boldsymbol{\Lambda}^{1/2}\mathbf{U}^\top$, where $\boldsymbol{\Lambda}^{1/2}$ takes the square root of each diagonal entry, is symmetric positive definite and satisfies $\mathbf{G}^{1/2}\mathbf{G}^{1/2} = \mathbf{G}$. Its inverse is $\mathbf{G}^{-1/2} = \mathbf{U}\boldsymbol{\Lambda}^{-1/2}\mathbf{U}^\top$, and $\boldsymbol{\delta}^\top\mathbf{G}\boldsymbol{\delta} = \lVert\mathbf{G}^{1/2}\boldsymbol{\delta}\rVert_2^2$.

<aside>

**Theorem 2 (steepest descent in a metric) [4, 29].** Let $\mathbf{G} \succ \mathbf{0}$ be a symmetric matrix, assume $\nabla \mathcal{L}(\boldsymbol{\theta}) \neq \mathbf{0}$, and let $r > 0$. Among all steps with $\boldsymbol{\delta}^\top\mathbf{G}\boldsymbol{\delta} \le r^2$, the first-order change $\nabla \mathcal{L}(\boldsymbol{\theta})^\top\boldsymbol{\delta}$ is minimized by the unique step

$$
\boldsymbol{\delta}^\star = -\,r\,\frac{\mathbf{G}^{-1}\nabla \mathcal{L}(\boldsymbol{\theta})}{\sqrt{\nabla \mathcal{L}(\boldsymbol{\theta})^\top\mathbf{G}^{-1}\nabla \mathcal{L}(\boldsymbol{\theta})}}.
$$

</aside>

*Proof.* Change variables to $\mathbf{u} = \mathbf{G}^{1/2}\boldsymbol{\delta}$, so that $\boldsymbol{\delta} = \mathbf{G}^{-1/2}\mathbf{u}$. The constraint becomes $\lVert\mathbf{u}\rVert_2 \le r$, and the objective becomes $\nabla \mathcal{L}(\boldsymbol{\theta})^\top\mathbf{G}^{-1/2}\mathbf{u} = \left(\mathbf{G}^{-1/2}\nabla \mathcal{L}(\boldsymbol{\theta})\right)^\top\mathbf{u}$, because $\mathbf{G}^{-1/2}$ is symmetric. This is problem $(2)$ in the variable $\mathbf{u}$, with the vector $\mathbf{G}^{-1/2}\nabla \mathcal{L}(\boldsymbol{\theta}) \neq \mathbf{0}$ in place of the gradient and $r$ in place of $\varepsilon$. By Proposition 1 (part 1), its unique minimizer is

$$
\mathbf{u}^\star = -r\,\frac{\mathbf{G}^{-1/2}\nabla \mathcal{L}(\boldsymbol{\theta})}{\left\lVert\mathbf{G}^{-1/2}\nabla \mathcal{L}(\boldsymbol{\theta})\right\rVert_2}.
$$

Since $\left\lVert\mathbf{G}^{-1/2}\nabla \mathcal{L}(\boldsymbol{\theta})\right\rVert_2^2 = \nabla \mathcal{L}(\boldsymbol{\theta})^\top\mathbf{G}^{-1/2}\mathbf{G}^{-1/2}\nabla \mathcal{L}(\boldsymbol{\theta}) = \nabla \mathcal{L}(\boldsymbol{\theta})^\top\mathbf{G}^{-1}\nabla \mathcal{L}(\boldsymbol{\theta})$, going back with $\boldsymbol{\delta}^\star = \mathbf{G}^{-1/2}\mathbf{u}^\star$ gives the formula.

Amari states this result as Theorem 1 of [4], and Section 9.4 of [29] gives it for the "quadratic norm" $\sqrt{\boldsymbol{\delta}^\top\mathbf{G}\boldsymbol{\delta}}$.

With $\mathbf{G} = \mathbf{I}_d$, Theorem 2 is part 1 of Proposition 1: ordinary gradient descent. With $\mathbf{G} = \mathbf{F}(\boldsymbol{\theta})$ and $r^2 = 2\varepsilon$, the constraint is $\frac{1}{2}\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta})\,\boldsymbol{\delta} \le \varepsilon$, the quadratic approximation of the KL constraint in $(6)$, and the optimal step is

$$
\boldsymbol{\delta}^\star = -\sqrt{\frac{2\varepsilon}{\nabla \mathcal{L}(\boldsymbol{\theta})^\top\mathbf{F}(\boldsymbol{\theta})^{-1}\nabla \mathcal{L}(\boldsymbol{\theta})}}\;\mathbf{F}(\boldsymbol{\theta})^{-1}\nabla \mathcal{L}(\boldsymbol{\theta}).
$$

This step points along $-\mathbf{F}(\boldsymbol{\theta})^{-1}\nabla \mathcal{L}(\boldsymbol{\theta})$. For the KL ball, the vector $\mathbf{F}(\boldsymbol{\theta})^{-1}\nabla \mathcal{L}(\boldsymbol{\theta})$ therefore plays the role that $\nabla \mathcal{L}(\boldsymbol{\theta})$ plays for the Euclidean ball: its opposite is the direction that decreases the loss fastest **per unit of KL divergence**, that is, the steepest-descent direction in the space of distributions rather than in the space of coordinates. It deserves a name.

<aside>

**Definition (natural gradient) [1, 4].** Let $\mathcal{L}(\boldsymbol{\theta})$ be a differentiable loss and assume $\mathbf{F}(\boldsymbol{\theta}) \succ \mathbf{0}$. The natural gradient of $\mathcal{L}$ is

$$
\widetilde{\nabla}_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}) = \mathbf{F}(\boldsymbol{\theta})^{-1}\,\nabla_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}), \tag{19}
$$

and natural gradient descent is the iteration $\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta\,\mathbf{F}(\boldsymbol{\theta}_t)^{-1}\nabla_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}_t)$.

</aside>

The penalized problem $(3)$ has a KL version as well, and its solution is exactly one step of natural gradient descent.

<aside>

**Proposition 3 (natural gradient as a KL-penalized step).** For $\eta > 0$ and $\mathbf{F}(\boldsymbol{\theta}) \succ \mathbf{0}$,

$$
\underset{\boldsymbol{\delta}}{\arg\min}\left\{\nabla \mathcal{L}(\boldsymbol{\theta})^\top\boldsymbol{\delta} + \frac{1}{\eta}\cdot\frac{1}{2}\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta})\,\boldsymbol{\delta}\right\} = -\eta\,\mathbf{F}(\boldsymbol{\theta})^{-1}\nabla \mathcal{L}(\boldsymbol{\theta}).
$$

</aside>

*Proof.* The objective is a strictly convex quadratic in $\boldsymbol{\delta}$, because its Hessian $\frac{1}{\eta}\mathbf{F}(\boldsymbol{\theta})$ is positive definite. Its unique minimizer is therefore the zero of its gradient: $\nabla \mathcal{L}(\boldsymbol{\theta}) + \frac{1}{\eta}\mathbf{F}(\boldsymbol{\theta})\,\boldsymbol{\delta} = \mathbf{0}$, that is, $\boldsymbol{\delta} = -\eta\,\mathbf{F}(\boldsymbol{\theta})^{-1}\nabla \mathcal{L}(\boldsymbol{\theta})$.

Since $\frac{1}{2}\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta})\,\boldsymbol{\delta} \approx D_{\mathrm{KL}}\left(p(\cdot|\boldsymbol{\theta}) \,\|\, p(\cdot|\boldsymbol{\theta} + \boldsymbol{\delta})\right)$ by Theorem 1, a natural gradient step with learning rate $\eta$ minimizes the linearized loss plus $\frac{1}{\eta}$ times the KL divergence from the current distribution. Replacing $\mathbf{F}(\boldsymbol{\theta})$ by $\mathbf{I}_d$ gives back the penalized problem $(3)$ and ordinary gradient descent (Proposition 1, part 2).

### Invariance to the parameterization

Problem 2 of the motivation showed that a gradient step changes when we rewrite the parameter. We now show that the natural gradient does not have this defect. Suppose the same family of distributions is described by two parameters related by $\boldsymbol{\theta} = \varphi(\boldsymbol{\xi})$; in Problem 2, $\theta = \sigma$, $\xi = v$ and $\sigma = \sqrt{v}$. We compare three things: the natural gradients themselves, the limit of the iterations as the learning rate tends to zero, and the actual steps. When the learning rate tends to zero, the iterates of natural gradient descent follow a continuous curve $\boldsymbol{\theta}(t)$ that solves the differential equation $\frac{d\boldsymbol{\theta}(t)}{dt} = -\widetilde{\nabla}_{\boldsymbol{\theta}}\mathcal{L}(\boldsymbol{\theta}(t))$, called the **natural gradient flow** (each step of size $\eta$ is one step of Euler's method for this equation).

<aside>

**Theorem 3 (parameterization invariance) [4, 5, 24].** Let $\boldsymbol{\theta} = \varphi(\boldsymbol{\xi})$ with $\varphi$ twice continuously differentiable and invertible Jacobian $\mathbf{A} = \frac{\partial\boldsymbol{\theta}}{\partial\boldsymbol{\xi}}$, and let $\tilde{\mathcal{L}}(\boldsymbol{\xi}) = \mathcal{L}(\varphi(\boldsymbol{\xi}))$.

1. The natural gradients in the two coordinate systems are related by $\mathbf{A}\,\widetilde{\nabla}_{\boldsymbol{\xi}}\tilde{\mathcal{L}} = \widetilde{\nabla}_{\boldsymbol{\theta}} \mathcal{L}$.
2. If $\boldsymbol{\xi}(t)$ follows the natural gradient flow $\frac{d\boldsymbol{\xi}}{dt} = -\widetilde{\nabla}_{\boldsymbol{\xi}}\tilde{\mathcal{L}}$, then $\boldsymbol{\theta}(t) = \varphi(\boldsymbol{\xi}(t))$ follows $\frac{d\boldsymbol{\theta}}{dt} = -\widetilde{\nabla}_{\boldsymbol{\theta}} \mathcal{L}$.
3. One step of size $\eta$ in $\boldsymbol{\xi}$, mapped to $\boldsymbol{\theta}$, agrees with one step in $\boldsymbol{\theta}$ up to second order: $\varphi\left(\boldsymbol{\xi} - \eta\,\widetilde{\nabla}_{\boldsymbol{\xi}}\tilde{\mathcal{L}}\right) = \boldsymbol{\theta} - \eta\,\widetilde{\nabla}_{\boldsymbol{\theta}} \mathcal{L} + O(\eta^2)$.

</aside>

*Proof.* (1) The chain rule gives $\nabla_{\boldsymbol{\xi}}\tilde{\mathcal{L}} = \mathbf{A}^\top\nabla_{\boldsymbol{\theta}} \mathcal{L}$, and $(16)$ gives $\mathbf{F}_{\boldsymbol{\xi}}(\boldsymbol{\xi}) = \mathbf{A}^\top\mathbf{F}(\boldsymbol{\theta})\,\mathbf{A}$. Hence

$$
\mathbf{A}\,\widetilde{\nabla}_{\boldsymbol{\xi}}\tilde{\mathcal{L}} = \mathbf{A}\left(\mathbf{A}^\top\mathbf{F}(\boldsymbol{\theta})\mathbf{A}\right)^{-1}\mathbf{A}^\top\nabla_{\boldsymbol{\theta}} \mathcal{L} = \mathbf{A}\mathbf{A}^{-1}\mathbf{F}(\boldsymbol{\theta})^{-1}\mathbf{A}^{-\top}\mathbf{A}^\top\nabla_{\boldsymbol{\theta}} \mathcal{L} = \mathbf{F}(\boldsymbol{\theta})^{-1}\nabla_{\boldsymbol{\theta}} \mathcal{L}.
$$

(2) By the chain rule and (1), $\frac{d\boldsymbol{\theta}}{dt} = \mathbf{A}\frac{d\boldsymbol{\xi}}{dt} = -\mathbf{A}\,\widetilde{\nabla}_{\boldsymbol{\xi}}\tilde{\mathcal{L}} = -\widetilde{\nabla}_{\boldsymbol{\theta}} \mathcal{L}$.

(3) A first-order Taylor expansion of $\varphi$ with a second-order remainder gives $\varphi(\boldsymbol{\xi} + \boldsymbol{\Delta}) = \varphi(\boldsymbol{\xi}) + \mathbf{A}\boldsymbol{\Delta} + O(\lVert\boldsymbol{\Delta}\rVert_2^2)$. With $\boldsymbol{\Delta} = -\eta\,\widetilde{\nabla}_{\boldsymbol{\xi}}\tilde{\mathcal{L}}$ and (1), this is $\boldsymbol{\theta} - \eta\,\widetilde{\nabla}_{\boldsymbol{\theta}} \mathcal{L} + O(\eta^2)$.

For the ordinary gradient, $\mathbf{A}\nabla_{\boldsymbol{\xi}}\tilde{\mathcal{L}} = \mathbf{A}\mathbf{A}^\top\nabla_{\boldsymbol{\theta}} \mathcal{L}$, which differs from $\nabla_{\boldsymbol{\theta}} \mathcal{L}$ unless $\mathbf{A}\mathbf{A}^\top = \mathbf{I}_d$ (for instance, a rotation). Part 3 is an important caveat: the invariance is exact for the continuous-time flow and for infinitesimal steps, but a practical algorithm with a finite learning rate is invariant only up to $O(\eta^2)$, and the error depends on how curved $\varphi$ is [5] (Section 12).

**Example 9 (Problem 2, solved).** Return to the normal spread, with $I_X(\sigma) = \frac{2}{\sigma^2}$ (Example 3) and $I_X(v) = \frac{1}{2v^2}$ (Property 3). For the loss $\mathcal{L} = -\log p(x|\cdot)$,

$$
-I_X(\sigma)^{-1}\frac{\partial \mathcal{L}}{\partial\sigma} = \frac{\sigma^2}{2}\cdot\frac{(x - m)^2 - \sigma^2}{\sigma^3} = \frac{(x - m)^2 - \sigma^2}{2\sigma}, \qquad -I_X(v)^{-1}\frac{\partial \mathcal{L}}{\partial v} = 2v^2\cdot\frac{(x - m)^2 - v}{2v^2} = (x - m)^2 - v.
$$

A natural step $\Delta v = \eta\left((x - m)^2 - \sigma^2\right)$ in $v$ corresponds to $\Delta\sigma \approx \frac{\Delta v}{2\sigma} = \eta\,\frac{(x - m)^2 - \sigma^2}{2\sigma}$, which is exactly the natural step computed directly in $\sigma$. The factor $\frac{1}{4\sigma^2}$ between the two updates in $(5)$ has disappeared, as Theorem 3 predicts.

**Example 10 (natural steps do not explode).** Ordinary gradients of a log-likelihood scale with the inverse of the "width" of the distribution, natural gradients do not:

- **Normal mean.** $\frac{\partial}{\partial m}\log p(x|m) = \frac{x - m}{\sigma^2}$, while $I_X(m)^{-1}\frac{\partial}{\partial m}\log p(x|m) = \sigma^2\cdot\frac{x - m}{\sigma^2} = x - m$. With $\sigma = 10^{-2}$ the ordinary gradient is $10^4(x - m)$ and a step overshoots by orders of magnitude; with $\sigma = 10^2$ it is $10^{-4}(x - m)$ and the mean barely moves. The natural gradient $x - m$ does not depend on $\sigma$ at all.
- **Bernoulli near the boundary.** For an observation $c = 1$, the ordinary gradient of $\log p(c|q)$ is $\frac{c - q}{q(1 - q)} = \frac{1}{q}$, and the natural gradient is $I_X(q)^{-1}\cdot\frac{c - q}{q(1 - q)} = q(1 - q)\cdot\frac{c - q}{q(1 - q)} = c - q$:

| $q$ | ordinary gradient $\frac{c - q}{q(1 - q)}$ | natural gradient $c - q$ |
| --- | --- | --- |
| $0.5$ | $2$ | $0.5$ |
| $0.1$ | $10$ | $0.9$ |
| $0.01$ | $100$ | $0.99$ |
| $0.001$ | $1000$ | $0.999$ |

With $\eta = 0.1$ at $q = 0.01$, an ordinary step gives $q = 0.01 + 0.1 \cdot 100 = 10.01$, which is not a probability. A natural step gives $q + \eta(c - q) = (1 - \eta)\,q + \eta\,c$, a convex combination of $q$ and $c \in \{0, 1\}$, so it stays in $[0, 1]$ for every $\eta \in [0, 1]$.

### Natural gradient, Newton's method and Gauss–Newton

**Newton's method** minimizes the full quadratic approximation of the loss, $\mathcal{L}(\boldsymbol{\theta} + \boldsymbol{\delta}) \approx \mathcal{L}(\boldsymbol{\theta}) + \nabla \mathcal{L}(\boldsymbol{\theta})^\top\boldsymbol{\delta} + \frac{1}{2}\boldsymbol{\delta}^\top\nabla^2 \mathcal{L}(\boldsymbol{\theta})\,\boldsymbol{\delta}$. When the Hessian $\nabla^2 \mathcal{L}(\boldsymbol{\theta})$ is positive definite, the argument of Proposition 1 (part 2) gives the step $\boldsymbol{\delta} = -\left(\nabla^2 \mathcal{L}(\boldsymbol{\theta})\right)^{-1}\nabla \mathcal{L}(\boldsymbol{\theta})$. By Proposition 3 with $\eta = 1$, a natural gradient step is the same computation with the Hessian replaced by $\mathbf{F}(\boldsymbol{\theta})$. The next proposition shows when the two matrices are close.

<aside>

**Proposition 4 (natural gradient and Newton's method).** Let $\mathcal{L}_n(\boldsymbol{\theta}) = -\frac{1}{n}\sum_{i=1}^{n}\log p(X_i|\boldsymbol{\theta})$ with $X_i$ i.i.d. from $p(\cdot|\boldsymbol{\theta}_0)$, and assume $\mathbb{E}_{\boldsymbol{\theta}_0}\left[\left\lvert\frac{\partial^2 \log p(X|\boldsymbol{\theta}_0)}{\partial\theta_i\,\partial\theta_j}\right\rvert\right] < \infty$ for all $i, j$. Then, almost surely,

$$
\nabla^2 \mathcal{L}_n(\boldsymbol{\theta}_0) \to \mathbf{F}(\boldsymbol{\theta}_0) \quad \text{as } n \to \infty.
$$

</aside>

*Proof.* $\nabla^2 \mathcal{L}_n(\boldsymbol{\theta}_0) = \frac{1}{n}\sum_{i}\left(-\nabla^2\log p(X_i|\boldsymbol{\theta}_0)\right)$ is an average of i.i.d. integrable matrices. By the strong law of large numbers [6] (Section 5.5), applied entry by entry, it converges almost surely to $-\mathbb{E}_{\boldsymbol{\theta}_0}\left[\nabla^2_{\boldsymbol{\theta}}\log p(X|\boldsymbol{\theta}_0)\right]$, which equals $\mathbf{F}(\boldsymbol{\theta}_0)$ by Property 8.

Near the true parameter of a correctly specified model and with plenty of data, the natural gradient direction $\mathbf{F}(\boldsymbol{\theta})^{-1}\nabla \mathcal{L}_n(\boldsymbol{\theta})$ is therefore close to the Newton direction $\left(\nabla^2 \mathcal{L}_n(\boldsymbol{\theta})\right)^{-1}\nabla \mathcal{L}_n(\boldsymbol{\theta})$ for $\boldsymbol{\theta}$ near $\boldsymbol{\theta}_0$. The two differ elsewhere, and the difference is in favour of the FIM: it is always positive semidefinite (Property 7), whereas the Hessian of $\mathcal{L}_n$ can be indefinite far from the optimum, and it depends only on the model, not on the particular sample.

**The generalized Gauss–Newton matrix.** In supervised learning, the loss of one example $(x, y)$ is often a function $\ell(y, \mathbf{z})$ of the model output $\mathbf{z} = f(x, \boldsymbol{\theta}) \in \mathbb{R}^k$, for example the output of a neural network. Write $f_j$ for the $j$-th output and $\mathbf{D}(x) = \frac{\partial f(x, \boldsymbol{\theta})}{\partial\boldsymbol{\theta}} \in \mathbb{R}^{k \times d}$ for the Jacobian matrix of the outputs with respect to $\boldsymbol{\theta}$, at fixed input $x$. By the chain rule, the gradient of the loss is $\nabla_{\boldsymbol{\theta}}\,\ell(y, f(x, \boldsymbol{\theta})) = \mathbf{D}(x)^\top\nabla_{\mathbf{z}}\ell(y, \mathbf{z}) = \sum_{j=1}^{k}\frac{\partial \ell(y, \mathbf{z})}{\partial z_j}\nabla_{\boldsymbol{\theta}} f_j(x, \boldsymbol{\theta})$. Differentiating once more, with the product rule and the chain rule,

$$
\nabla^2_{\boldsymbol{\theta}}\,\ell\left(y, f(x, \boldsymbol{\theta})\right) = \mathbf{D}(x)^\top\,\nabla^2_{\mathbf{z}}\ell(y, \mathbf{z})\,\mathbf{D}(x) + \sum_{j=1}^{k}\frac{\partial \ell(y, \mathbf{z})}{\partial z_j}\,\nabla^2_{\boldsymbol{\theta}} f_j(x, \boldsymbol{\theta}).
$$

The **generalized Gauss–Newton (GGN) matrix** keeps only the first term, averaged over the data. It avoids the second derivatives of the network, and it is positive semidefinite whenever $\ell$ is convex in $\mathbf{z}$, because $\mathbf{v}^\top\mathbf{D}(x)^\top\nabla^2_{\mathbf{z}}\ell\,\mathbf{D}(x)\mathbf{v} = (\mathbf{D}(x)\mathbf{v})^\top\nabla^2_{\mathbf{z}}\ell\,(\mathbf{D}(x)\mathbf{v}) \ge 0$.

**Supervised learning.** For a conditional model $p(y|x, \boldsymbol{\theta})$, the inputs come from the data distribution, which does not depend on $\boldsymbol{\theta}$. The score of the pair $(x, y)$ is then $\nabla_{\boldsymbol{\theta}}\log p(y|x, \boldsymbol{\theta})$, and the FIM averages over inputs from the data and over outputs from the *model*: $\mathbf{F}(\boldsymbol{\theta}) = \mathbb{E}_{x}\,\mathbb{E}_{y \sim p(\cdot|x, \boldsymbol{\theta})}\left[\nabla_{\boldsymbol{\theta}}\log p(y|x, \boldsymbol{\theta})\,\nabla_{\boldsymbol{\theta}}\log p(y|x, \boldsymbol{\theta})^\top\right]$.

<aside>

**Proposition 5 (Fisher = generalized Gauss–Newton) [5, 19].** With the notation above, let the output distribution be an exponential family in $\mathbf{z}$: $p(y|x, \boldsymbol{\theta}) = h(y)\exp\left(\mathbf{z}^\top\mathbf{T}(y) - \psi(\mathbf{z})\right)$. With the loss $\ell(y, \mathbf{z}) = -\log p(y|x, \boldsymbol{\theta})$,

$$
\mathbf{F}(\boldsymbol{\theta}) = \mathbb{E}_{x}\left[\mathbf{D}(x)^\top\,\nabla^2\psi(\mathbf{z})\,\mathbf{D}(x)\right] = \mathbb{E}_{x}\left[\mathbf{D}(x)^\top\,\nabla^2_{\mathbf{z}}\ell(y, \mathbf{z})\,\mathbf{D}(x)\right],
$$

and the right-hand side is the generalized Gauss–Newton matrix of the loss.

</aside>

*Proof.* By the chain rule, $\nabla_{\boldsymbol{\theta}}\log p(y|x, \boldsymbol{\theta}) = \mathbf{D}(x)^\top\left(\mathbf{T}(y) - \nabla\psi(\mathbf{z})\right)$. For a fixed $x$ and $Y \sim p(\cdot|x, \boldsymbol{\theta})$, Example 6 gives $\mathbb{E}\left[\left(\mathbf{T}(Y) - \nabla\psi(\mathbf{z})\right)\left(\mathbf{T}(Y) - \nabla\psi(\mathbf{z})\right)^\top\right] = \operatorname{Cov}\left[\mathbf{T}(Y)\right] = \nabla^2\psi(\mathbf{z})$, so $\mathbb{E}\left[\nabla_{\boldsymbol{\theta}}\log p(Y|x, \boldsymbol{\theta})\,\nabla_{\boldsymbol{\theta}}\log p(Y|x, \boldsymbol{\theta})^\top\right] = \mathbf{D}(x)^\top\nabla^2\psi(\mathbf{z})\,\mathbf{D}(x)$; averaging over $x$ gives the first equality. For the second, $\ell(y, \mathbf{z}) = \psi(\mathbf{z}) - \mathbf{z}^\top\mathbf{T}(y) - \log h(y)$, whose Hessian in $\mathbf{z}$ is $\nabla^2\psi(\mathbf{z})$, whatever the value of $y$.

Section 9.2 of [5] discusses this equivalence and its limits in detail. It covers the two most common losses: the squared error (a normal output with fixed variance $\sigma^2$, where $\nabla^2\psi(\mathbf{z}) = \mathbf{I}_k/\sigma^2$) and the softmax cross-entropy ($\mathbf{z}$ are the logits, and $\nabla^2\psi(\mathbf{z}) = \operatorname{diag}(\mathbf{q}) - \mathbf{q}\mathbf{q}^\top$). For the logits, $\nabla^2\psi(\mathbf{z})$ is singular, in agreement with Property 11, which is one reason why practical methods add damping (see below).

**True Fisher versus empirical Fisher.** In practice it is tempting to replace the model's outputs by the observed labels and use the **empirical Fisher**

$$
\widehat{\mathbf{F}}_{\mathrm{emp}}(\boldsymbol{\theta}) = \frac{1}{n}\sum_{i=1}^{n}\nabla_{\boldsymbol{\theta}}\log p(y_i|x_i, \boldsymbol{\theta})\,\nabla_{\boldsymbol{\theta}}\log p(y_i|x_i, \boldsymbol{\theta})^\top,
$$

because it reuses the per-example gradients that are already computed. It is not the FIM in general [5] (Section 11), [18].

<aside>

**Proposition 6 (when the empirical Fisher is the Fisher).** Let $\widehat{\mathbf{F}}(\boldsymbol{\theta}) = \frac{1}{n}\sum_{i=1}^{n}\mathbb{E}_{y \sim p(\cdot|x_i, \boldsymbol{\theta})}\left[\nabla_{\boldsymbol{\theta}}\log p(y|x_i, \boldsymbol{\theta})\,\nabla_{\boldsymbol{\theta}}\log p(y|x_i, \boldsymbol{\theta})^\top\right]$ be the FIM on the observed inputs. If the labels are generated by the model at $\boldsymbol{\theta}$, that is, $y_i \sim p(\cdot|x_i, \boldsymbol{\theta})$ independently, then $\mathbb{E}\left[\widehat{\mathbf{F}}_{\mathrm{emp}}(\boldsymbol{\theta})\right] = \widehat{\mathbf{F}}(\boldsymbol{\theta})$. In general, the two can be very different.

</aside>

*Proof.* The first claim is linearity of expectation: the $i$-th term of $\widehat{\mathbf{F}}_{\mathrm{emp}}(\boldsymbol{\theta})$ has expectation $\mathbb{E}_{y \sim p(\cdot|x_i, \boldsymbol{\theta})}\left[\nabla_{\boldsymbol{\theta}}\log p(y|x_i, \boldsymbol{\theta})\,\nabla_{\boldsymbol{\theta}}\log p(y|x_i, \boldsymbol{\theta})^\top\right]$, which is the $i$-th term of $\widehat{\mathbf{F}}(\boldsymbol{\theta})$. For the second claim, take linear regression with the model $y \sim \mathcal{N}(\boldsymbol{\theta}^\top\mathbf{x}, \sigma^2)$, whose score is $\nabla_{\boldsymbol{\theta}}\log p(y|\mathbf{x}, \boldsymbol{\theta}) = \frac{(y - \boldsymbol{\theta}^\top\mathbf{x})\,\mathbf{x}}{\sigma^2}$. Under the model, $\mathbb{E}\left[(y - \boldsymbol{\theta}^\top\mathbf{x})^2\right] = \sigma^2$, so

$$
\widehat{\mathbf{F}}(\boldsymbol{\theta}) = \frac{1}{n\sigma^2}\sum_{i=1}^{n}\mathbf{x}_i\mathbf{x}_i^\top, \qquad \widehat{\mathbf{F}}_{\mathrm{emp}}(\boldsymbol{\theta}) = \frac{1}{n\sigma^4}\sum_{i=1}^{n} r_i^2\,\mathbf{x}_i\mathbf{x}_i^\top, \quad r_i = y_i - \boldsymbol{\theta}^\top\mathbf{x}_i.
$$

The true Fisher does not depend on the residuals, but the empirical Fisher scales with them. When the model fits the training data closely, all $r_i$ are small, the empirical Fisher tends to $\mathbf{0}$, and preconditioning with its inverse blows the step up, while the true Fisher stays $\frac{1}{n\sigma^2}\sum_i\mathbf{x}_i\mathbf{x}_i^\top$.

Kunstner et al. [18] give further examples in which the empirical Fisher distorts the steps of natural gradient descent.

### Fisher efficiency

Amari proved that online natural gradient learning with learning rate $\eta_t = 1/t$ is **Fisher efficient**: asymptotically, its estimate has the covariance $\frac{1}{t}\mathbf{F}(\boldsymbol{\theta}^\star)^{-1}$ of the Cramér–Rao bound, where $\boldsymbol{\theta}^\star$ is the true parameter, like the MLE [4] (Theorem 2). The simplest case can be checked by hand.

<aside>

**Proposition 7 (online natural gradient for the normal mean).** Let $X_1, X_2, \dots$ be i.i.d. $\mathcal{N}(m^\star, \sigma^2)$ with $\sigma$ known. Starting from any $m_0$, update $m_t = m_{t-1} + \frac{1}{t}\,\widetilde{\nabla}_m\log p(X_t|m_{t-1})$. Then $m_t = \frac{1}{t}\sum_{i=1}^{t} X_i$ for every $t \ge 1$, so $m_t$ is unbiased for $m^\star$ with variance $\frac{\sigma^2}{t} = \frac{1}{t\,I_X(m^\star)}$, the Cramér–Rao bound.

</aside>

*Proof.* By Example 10, $\widetilde{\nabla}_m\log p(x|m) = x - m$, so $m_t = m_{t-1} + \frac{1}{t}(X_t - m_{t-1}) = \frac{t - 1}{t}m_{t-1} + \frac{1}{t}X_t$. For $t = 1$ this gives $m_1 = X_1$, whatever $m_0$ was. If $m_{t-1} = \frac{1}{t-1}\sum_{i<t}X_i$, then $m_t = \frac{1}{t}\sum_{i<t}X_i + \frac{1}{t}X_t = \frac{1}{t}\sum_{i\le t}X_i$, which completes the induction. The mean and variance follow, and $\frac{\sigma^2}{t} = \frac{1}{t\,I_X(m^\star)}$ by Example 2 and Property 5.

With the ordinary gradient $\frac{x - m}{\sigma^2}$ and the same learning rate, $m_1 = m_0 + \frac{X_1 - m_0}{\sigma^2}$, which is not even an average of the data unless $\sigma = 1$.

### The natural gradient in practice

The definition $(19)$ is simple, but $\mathbf{F}(\boldsymbol{\theta})$ is a $d \times d$ matrix: storing it costs $O(d^2)$ memory and solving a linear system with it costs $O(d^3)$ operations, which is impossible for a network with millions of parameters [5] (Sections 9–10). Practical methods therefore approximate it (see [2] for a survey):

- **Damping.** Use $(\mathbf{F}(\boldsymbol{\theta}) + \lambda\mathbf{I}_d)^{-1}\nabla \mathcal{L}(\boldsymbol{\theta})$ with $\lambda > 0$. By Proposition 3 with $\mathbf{F}(\boldsymbol{\theta})$ replaced by $\mathbf{F}(\boldsymbol{\theta}) + \lambda\mathbf{I}_d$, this is the step that minimizes the linearized loss plus the penalty $\frac{1}{\eta}\cdot\frac{1}{2}\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta})\boldsymbol{\delta} + \frac{\lambda}{2\eta}\lVert\boldsymbol{\delta}\rVert_2^2$, a mix of the KL penalty and the Euclidean one. It also makes the matrix invertible when $\mathbf{F}(\boldsymbol{\theta})$ is singular [5] (Section 10).
- **Matrix-free solvers.** Products $\mathbf{F}(\boldsymbol{\theta})\mathbf{v}$ can be computed without forming $\mathbf{F}(\boldsymbol{\theta})$, and the conjugate gradient method, an iterative method that solves a linear system with a symmetric positive definite matrix using only matrix–vector products, solves $\mathbf{F}(\boldsymbol{\theta})\boldsymbol{\delta} = \nabla \mathcal{L}(\boldsymbol{\theta})$ with such products [5] (Section 9.1). Trust region policy optimization (TRPO) uses this approach with an explicit KL constraint, as in Theorem 2 [22].
- **Structured approximations.** K-FAC approximates each layer's block of the FIM by a Kronecker product $\mathbf{B} \otimes \mathbf{C}$ of two small matrices, the block matrix whose $(i, j)$ block is $B_{ij}\mathbf{C}$. By the mixed-product rule $(\mathbf{B}_1 \otimes \mathbf{C}_1)(\mathbf{B}_2 \otimes \mathbf{C}_2) = \mathbf{B}_1\mathbf{B}_2 \otimes \mathbf{C}_1\mathbf{C}_2$, the inverse of $\mathbf{B} \otimes \mathbf{C}$ is $\mathbf{B}^{-1} \otimes \mathbf{C}^{-1}$, so only the two small matrices need to be inverted [20].
- **Reinforcement learning.** The natural policy gradient applies $(19)$ to the parameters of a policy [21].

## From the natural gradient to black-box optimization

This post is part of a series on black-box optimization, where we want to minimize a function $f$ that we can only evaluate: no formula and no gradient. Natural gradient methods enter through a *search distribution* $p(x|\boldsymbol{\theta})$ that generates candidate solutions. Instead of $f$ itself, they maximize the expected utility

$$
J(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\theta}}\left[W(X)\right] = \int_{\mathcal{X}} W(x)\,p(x|\boldsymbol{\theta})\,d\mu(x),
$$

where $W$ is a **utility**: a function that is large for good points. The simplest choice is $W = -f$. Practical algorithms prefer **rank-based weights**: they sort the sampled points by their values of $f$ and give a fixed weight to each rank (for example, positive weights to the better half and zero to the rest), so that the update depends only on the order of the $f$-values [24]. If the distribution concentrates on good points, $J$ becomes large.

<aside>

**Proposition 8 (log-likelihood trick).** If $W(x)\,p(x|\boldsymbol{\theta})$ satisfies the conditions of the first fact, then for every constant $b$,

$$
\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\theta}}\left[W(X)\,\mathbf{s}(\boldsymbol{\theta}|X)\right] = \mathbb{E}_{\boldsymbol{\theta}}\left[\left(W(X) - b\right)\mathbf{s}(\boldsymbol{\theta}|X)\right].
$$

</aside>

*Proof.* By the first and second facts,

$$
\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}) = \int_{\mathcal{X}} W(x)\,\nabla_{\boldsymbol{\theta}}\,p(x|\boldsymbol{\theta})\,d\mu(x) = \int_{\mathcal{X}} W(x)\,\mathbf{s}(\boldsymbol{\theta}|x)\,p(x|\boldsymbol{\theta})\,d\mu(x) = \mathbb{E}_{\boldsymbol{\theta}}\left[W(X)\,\mathbf{s}(\boldsymbol{\theta}|X)\right].
$$

Subtracting $b$ changes nothing, because $\mathbb{E}_{\boldsymbol{\theta}}\left[b\,\mathbf{s}(\boldsymbol{\theta}|X)\right] = b\,\mathbb{E}_{\boldsymbol{\theta}}\left[\mathbf{s}(\boldsymbol{\theta}|X)\right] = \mathbf{0}$ by Proposition 2.

The gradient requires values of $W$ only, never its derivative, so it can be estimated from samples $x_1, \dots, x_\lambda \sim p(\cdot|\boldsymbol{\theta})$ by $\frac{1}{\lambda}\sum_{i}W(x_i)\,\mathbf{s}(\boldsymbol{\theta}|x_i)$. Natural evolution strategies (NES) multiply this estimate by $\mathbf{F}(\boldsymbol{\theta})^{-1}$ [23]. For exponential families the natural gradient takes a remarkably simple form.

<aside>

**Lemma 1 (natural gradient in expectation parameters) [24, 25].** Let $p(x|\boldsymbol{\eta}) = h(x)\exp\left(\boldsymbol{\eta}^\top\mathbf{T}(x) - \psi(\boldsymbol{\eta})\right)$ with $\nabla^2\psi(\boldsymbol{\eta}) \succ \mathbf{0}$, and parameterize the family by its expectation parameter $\bar{\mathbf{T}} = \mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}(X)] = \nabla\psi(\boldsymbol{\eta})$. Write $p(x|\bar{\mathbf{T}})$ for the same density expressed in this parameter, $\mathbf{F}(\bar{\mathbf{T}})$ for the FIM in this parameter, and $J(\bar{\mathbf{T}}) = \mathbb{E}[W(X)]$ for the expected utility. Then

$$
\widetilde{\nabla}_{\bar{\mathbf{T}}}\log p(x|\bar{\mathbf{T}}) = \mathbf{T}(x) - \bar{\mathbf{T}}, \qquad \text{hence} \qquad \widetilde{\nabla}_{\bar{\mathbf{T}}} J(\bar{\mathbf{T}}) = \mathbb{E}\left[W(X)\left(\mathbf{T}(X) - \bar{\mathbf{T}}\right)\right].
$$

</aside>

*Proof.*

1. By Example 6, $\nabla_{\boldsymbol{\eta}}\log p(x|\boldsymbol{\eta}) = \mathbf{T}(x) - \bar{\mathbf{T}}$ and $\mathbf{F}(\boldsymbol{\eta}) = \nabla^2\psi(\boldsymbol{\eta})$.
2. The map $\boldsymbol{\eta} \mapsto \bar{\mathbf{T}} = \nabla\psi(\boldsymbol{\eta})$ has Jacobian $\nabla^2\psi(\boldsymbol{\eta}) = \mathbf{F}(\boldsymbol{\eta})$, which is invertible, so the inverse map has Jacobian $\mathbf{A} = \frac{\partial\boldsymbol{\eta}}{\partial\bar{\mathbf{T}}} = \mathbf{F}(\boldsymbol{\eta})^{-1}$.
3. By Property 10, $\mathbf{F}(\bar{\mathbf{T}}) = \mathbf{A}^\top\mathbf{F}(\boldsymbol{\eta})\mathbf{A} = \mathbf{F}(\boldsymbol{\eta})^{-1}$ and $\nabla_{\bar{\mathbf{T}}}\log p(x|\bar{\mathbf{T}}) = \mathbf{A}^\top(\mathbf{T}(x) - \bar{\mathbf{T}}) = \mathbf{F}(\boldsymbol{\eta})^{-1}(\mathbf{T}(x) - \bar{\mathbf{T}})$.
4. Therefore $\widetilde{\nabla}_{\bar{\mathbf{T}}}\log p(x|\bar{\mathbf{T}}) = \mathbf{F}(\bar{\mathbf{T}})^{-1}\nabla_{\bar{\mathbf{T}}}\log p(x|\bar{\mathbf{T}}) = \mathbf{F}(\boldsymbol{\eta})\,\mathbf{F}(\boldsymbol{\eta})^{-1}(\mathbf{T}(x) - \bar{\mathbf{T}}) = \mathbf{T}(x) - \bar{\mathbf{T}}$.

For $J$, Proposition 8 and the linearity of $\mathbf{F}(\bar{\mathbf{T}})^{-1}$ give $\widetilde{\nabla}_{\bar{\mathbf{T}}} J(\bar{\mathbf{T}}) = \mathbf{F}(\bar{\mathbf{T}})^{-1}\,\mathbb{E}\left[W(X)\,\nabla_{\bar{\mathbf{T}}}\log p(X|\bar{\mathbf{T}})\right] = \mathbb{E}\left[W(X)\,\widetilde{\nabla}_{\bar{\mathbf{T}}}\log p(X|\bar{\mathbf{T}})\right]$.

A natural gradient step in expectation parameters simply **moves the parameter toward the statistics of the samples**, weighted by their utility. There is no division by a variance or a probability, and no constant that depends on the coordinates.

<aside>

**Corollary 1 (Gaussian and categorical search distributions).**

- **Categorical** (one variable with $K$ classes, last class dropped): $\mathbf{T}(\mathbf{c}) = (c_1, \dots, c_{K-1})$ and $\bar{\mathbf{T}} = \mathbf{q}$, so $\widetilde{\nabla}_{\mathbf{q}}\log p(\mathbf{c}|\mathbf{q}) = \mathbf{c} - \mathbf{q}$.
- **Gaussian** $\mathcal{N}(\mathbf{m}, \mathbf{C})$: in the coordinates $(\mathbf{m}, \mathbf{C})$,

$$
\widetilde{\nabla}_{\mathbf{m}}\log p(\mathbf{x}|\mathbf{m}, \mathbf{C}) = \mathbf{x} - \mathbf{m}, \qquad \widetilde{\nabla}_{\mathbf{C}}\log p(\mathbf{x}|\mathbf{m}, \mathbf{C}) = (\mathbf{x} - \mathbf{m})(\mathbf{x} - \mathbf{m})^\top - \mathbf{C}.
$$

</aside>

*Proof.* The categorical case is Lemma 1 with $\mathbb{E}[c_k] = q_k$; it can also be checked directly from $(17)$: the $k$-th entry of $\left(\operatorname{diag}(\mathbf{q}) - \mathbf{q}\mathbf{q}^\top\right)\nabla_{\mathbf{q}}\log p(\mathbf{c}|\mathbf{q})$, where the $l$-th entry of the score is $\frac{c_l}{q_l} - \frac{c_K}{q_K}$ (Example 5), equals $c_k - q_k$, using $\sum_{l<K}c_l = 1 - c_K$. For the Gaussian, $\mathbf{T}(\mathbf{x}) = (\mathbf{x}, \mathbf{x}\mathbf{x}^\top)$ and $\bar{\mathbf{T}} = (\bar{\mathbf{T}}_1, \bar{\mathbf{T}}_2) = (\mathbf{m}, \mathbf{C} + \mathbf{m}\mathbf{m}^\top)$, where a symmetric matrix is identified with its entries on and above the diagonal so that the FIM is invertible; so Lemma 1 gives the natural gradient $(\mathbf{x} - \mathbf{m},\ \mathbf{x}\mathbf{x}^\top - \mathbf{C} - \mathbf{m}\mathbf{m}^\top)$ in expectation coordinates. By Theorem 3(1), the natural gradient is a tangent vector and is mapped to new coordinates by the Jacobian. With $\mathbf{C} = \bar{\mathbf{T}}_2 - \bar{\mathbf{T}}_1\bar{\mathbf{T}}_1^\top$, a tangent vector $(\delta\mathbf{m}, \delta\bar{\mathbf{T}}_2)$ maps to $\delta\mathbf{C} = \delta\bar{\mathbf{T}}_2 - \delta\mathbf{m}\,\mathbf{m}^\top - \mathbf{m}\,\delta\mathbf{m}^\top$, so

$$
\delta\mathbf{C} = \mathbf{x}\mathbf{x}^\top - \mathbf{C} - \mathbf{m}\mathbf{m}^\top - (\mathbf{x} - \mathbf{m})\,\mathbf{m}^\top - \mathbf{m}\,(\mathbf{x} - \mathbf{m})^\top = (\mathbf{x} - \mathbf{m})(\mathbf{x} - \mathbf{m})^\top - \mathbf{C}.
$$

With samples $x_1, \dots, x_\lambda$ and weights $w_i = W(x_i)/\lambda$, the Monte Carlo natural gradient steps are

$$
\mathbf{m} \leftarrow \mathbf{m} + \eta\sum_{i=1}^{\lambda} w_i\,(\mathbf{x}_i - \mathbf{m}), \qquad \mathbf{C} \leftarrow \mathbf{C} + \eta\sum_{i=1}^{\lambda} w_i\left((\mathbf{x}_i - \mathbf{m})(\mathbf{x}_i - \mathbf{m})^\top - \mathbf{C}\right), \qquad \mathbf{q} \leftarrow \mathbf{q} + \eta\sum_{i=1}^{\lambda} w_i\,(\mathbf{c}_i - \mathbf{q}).
$$

These are the building blocks of several well-known algorithms:

- CMA-ES samples candidates from a normal distribution $\mathcal{N}(\mathbf{m}, \sigma^2\mathbf{C})$ and updates $\mathbf{m}$, $\sigma$ and $\mathbf{C}$ from the best candidates [26]. With rank-based weights, the first two updates above are, up to the separate step size $\sigma$, its mean update and its rank-$\mu$ update of $\mathbf{C}$ (the update computed from the $\mu$ best samples of the current iteration). This is how Akimoto et al. showed that CMA-ES performs natural gradient steps [25];
- the information-geometric optimization (IGO) framework derives such updates in general and chooses quantile-based weights $W$ (the weight of a point depends only on the fraction of the population that is better than it), which makes the algorithms invariant to increasing transformations of $f$ [24];
- ASNG uses the categorical update to search over discrete choices, such as the operations of a neural network architecture [27];
- CatCMA combines the Gaussian and the categorical updates for mixed continuous and categorical variables; by Property 9(2), the FIM of the product distribution is block-diagonal, so the two natural gradients can be computed separately [28].

We will study these algorithms in detail in the next posts of the series.

## Summary

| Object | Formula | Key facts |
| --- | --- | --- |
| Score | $\mathbf{s}(\boldsymbol{\theta}\mid x) = \nabla_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta})$ | mean zero (Proposition 2) |
| Fisher information | $I_X(\theta) = \mathbb{E}_{\theta}\left[s(\theta \mid X)^2\right] = -\mathbb{E}_{\theta}\left[\frac{d^2}{d\theta^2}\log p(X \mid \theta)\right]$ | additive, sets the Cramér–Rao bound (Properties 1–5) |
| Fisher information matrix | $\mathbf{F}(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\theta}}\left[\mathbf{s}(\boldsymbol{\theta} \mid X)\,\mathbf{s}(\boldsymbol{\theta} \mid X)^\top\right] = -\mathbb{E}_{\boldsymbol{\theta}}\left[\nabla^2_{\boldsymbol{\theta}}\log p(X \mid \boldsymbol{\theta})\right]$ | covariance of the score, becomes $\mathbf{A}^\top\mathbf{F}(\boldsymbol{\theta})\,\mathbf{A}$ under reparameterization (Properties 7–12) |
| Fisher–Rao metric | $D_{\mathrm{KL}}\left(p(\cdot \mid \boldsymbol{\theta}) \,\Vert\, p(\cdot \mid \boldsymbol{\theta} + \boldsymbol{\delta})\right) \approx \frac{1}{2}\boldsymbol{\delta}^\top\mathbf{F}(\boldsymbol{\theta})\,\boldsymbol{\delta}$ | coordinate-free lengths (Theorem 1) |
| Natural gradient | $\widetilde{\nabla}_{\boldsymbol{\theta}}\mathcal{L}(\boldsymbol{\theta}) = \mathbf{F}(\boldsymbol{\theta})^{-1}\nabla_{\boldsymbol{\theta}}\mathcal{L}(\boldsymbol{\theta})$ | steepest descent per unit of KL, invariant to the parameterization (Theorems 2–3) |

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
29. Stephen Boyd, Lieven Vandenberghe, Section 9.4, "Steepest descent method", [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/), Cambridge University Press, 2004.
30. Thomas M. Cover, Joy A. Thomas, Theorem 2.6.3, "Information inequality", Elements of Information Theory, 2nd edition, Wiley, 2006.