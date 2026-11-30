---
title: "PAC learning framework vs PAC-Bayes"
description: ""
pubDate: 2026-11-11
tags: [statistical learning theory, machine learning theory, generalization]
series: "Statistical Learning Theory"
cover: ./assets/PAC-learning-pic.png
draft: true
---

# Introduction

Once a model has been trained, we are not able know neither our model is general or not, nor our desinged learning algorithms itself can learn efficienly or not.

In this blog, we will discover the topic Probably Approximately Correct (PAC) learning framework.

## Problem setup
Suppose that the set of all possible examples or instances is denoted by $\mathcal{X}$, which is refered as *input space*. Furthermore, we denote by $\mathcal{Y}$ a set of all possible labels or target values.

A *binary classification* is a special case wher the set of labels $\mathcal{Y}$ is reduced to two labels, $\mathcal{Y} = \{0, 1\}$.

A *concept* $c: \mathcal{X} \to \mathcal{Y}$ is mapping from $\mathcal{X}$ to $\mathcal{Y}$, our ultimate goal is to learn the concept $c$ from a concept class $\mathcal{C}$ which is set of concepts. In binary classification, we equivalently refer to a concept to learn as a mapping from $\mathcal{X}$ to $\{0, 1\}$.

Assume that there's an unknown distribution $\mathcal{D}$ that we draw examples independently from. Note that, these examples are i.i.d (independent and identically distributed). We call a sample of these examples as $\mathcal{S} = (x_1, x_2, \dots, x_m)$ as well as its labels $\left(c(x_1), c(x_2), \dots, c(x_m)\right)$

The learner must to decide what the architecture or model they want to fit. Then, a set of all possible concepts yeilded from each model (or architecture) is called a hypothesis set $\mathcal{H}$, which might not necessarily coincide with $\mathcal{C}$. It receives the labeled sample $\mathcal{S}$ and then select a hypothesis $h_\mathcal{S} \in \mathcal{H}$ that has a small *generalization error* with respect to the concept $c$, which is denoted by $R(h)$ and defined as follows.

<aside>

Note that, concept class is so different from the hypothesis set

- Hypothesis set is what architecture we chose. If decide to fit a linear model on $p$ features, then

$$
\mathcal{H}_p = \{h_\mathbf{b}: \mathbf{x} \mapsto \mathbf{b}^\top\mathbf{x} | \mathbf{b}\in \mathbb{R}^p\}
$$

- Concept class is an assumption on the problem we want to solve. Also, this class might be called the set of functions $f$ might be, and we do not choose it. Some examples:

- $\mathcal{C}_{\text{linear}} = \{\mathbf{x} \mapsto \mathbf{b}^\top \mathbf{x}\}$, when theory says the relationship is linear (for example Hooke's Law, force against extension).

- $\mathcal{C}_{\text{s-sparse}}$: linear functions with at most $\mathbf{s}$ non-zero coefficient.

- $\mathcal{S}_{\text{smooth}}$: Lipschitz functions.

- No assumtions at all: every $f$ with $\mathbb{E}\left[f(\mathbf{x})^2\right] < \infty$. This is agnostic setting.

</aside>

# Generalization Error and Empirical error
<aside>

Definition (Generalization error) Given a hypothesis $h\in \mathcal{H}$, a target concept $c\in \mathcal{C}$, and an underlying distribution $\mathcal{D}$, the generalization error or risk of $h$ is defined by

$$
R(h) \stackrel{\Delta}{=} \underset{x \sim \mathcal{D}}{\mathbb{P}}\left[h(x) \neq c(x)\right] = \underset{x\sim \mathcal{D}}{\mathbb{E}}\left[\boldsymbol{1}_{h(x) \neq c(x)}\right]
$$

where $\boldsymbol{1}_{\omega}$ is the indicator function of the event $\omega$, that is

$$
\boldsymbol{1}_{\omega} = \begin{cases}1, \text{ the event } \omega \text{ is true} \\ 0, \text{ otherwise}\end{cases}
$$

</aside>

There's impossible to access to the generalization error of a hypothesis since both distribution $\mathcal{D}$ and the target concept $c$ is unknown. Luckily, we can measure it by using epirical error (or empirical risk) of a hypothesis on the labeled sample $\mathcal{S}$.

<aside>

Definition (Empirical error) Given a hypothesis $h\in \mathcal{H}$, a target concept $c\in \mathcal{C}$, and a sample $\mathcal{S} = (x_1, x_2, \dots, x_m)$, the empirical error or empirical risk of $h$ is defind by

$$
\hat{R}_\mathcal{S}(h) \stackrel{\Delta}{=} \frac{1}{m} \sum_{i=1}^m \boldsymbol{1}_{h(x_i) \neq c(x_i)}
$$

Thus, the empirical error of $h \in \mathcal{H}$ is its average error over the sample $\mathcal{S}$. Moreover, if $h$ is **fixed**, the expectation of the empirical error based on an i.i.d, sample $\mathcal{S}$ is equal to the generalization error:

$$
\begin{align*}\underset{\mathcal{S}\sim \mathcal{D}^m}{\mathbb{E}}\left[\hat{R}_\mathcal{S}(h)\right] &= \underset{\mathcal{S}\sim \mathcal{D}^m}{\mathbb{E}}\left[\frac{1}{m}\sum_{i=1}^m \boldsymbol{1}_{h(x_i)\neq c(x_i)}\right] \\&= \frac{1}{m} \sum_{i=1}^m \underset{\mathcal{S}\sim \mathcal{D}^m}{\mathbb{E}}\left[\boldsymbol{1}_{h(x_i)\neq c(x_i)}\right] \\ &= \frac{1}{m} \sum_{i=1}^m \underset{x_i\sim \mathcal{D}}{\mathbb{E}}\left[\boldsymbol{1}_{h(x_i)\neq c(x_i)}\right] \\ &= \frac{1}{m} \cdot mR(h) = R(h)\end{align*}
$$

Thus, the expectation of empirical error is called the unbiased estimator of the generalization error.

</aside>

>Why does this make sense? **Law of Large Numbers** tells us the *empirical risk* would eventually **approach** to the *generalization error* as $m\to \infty$. 
 
The following introduces the Probably Approximately Correct (PAC) learning framework. Let $n$ be a number such that the computational cost of representing any element $x\in \mathcal{X}$ is at most $O(n)$ and denote by $\operatorname{size}(c)$ the maximal cost of the computational representation of $c\in \mathcal{C}$. For example, $x$ may be a vector in $\mathbb{R}^n$, for which the cost of an array-based representation would be in $O(n)$. In addition, let $h_\mathcal{S}$ denote the hypothesis returned by algorithm $\mathcal{A}$ after receiving a labeled sample $\mathcal{S}$.

## PAC-learning
<aside>A concept class $\mathcal{S}$</aside>







# References
1. Mehryar Mohri, section 2, "The PAC Learning Framework", Foundations of Machine Learning, 2nd edition.









