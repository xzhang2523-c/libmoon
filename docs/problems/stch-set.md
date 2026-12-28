# STCH-Set problems

[All problems](../../README.md#problems) · [Instance settings](../MANY_OBJECTIVE_WORKFLOW.md#stch-set) · [Implementation](../../libmoon/problem/stch_set.py) · [Training example](../../examples/stch_set.py) · [Lin et al.](https://arxiv.org/abs/2405.19650)

Each observation is one minimization objective. The seed fixes the features and targets. The PS consists of decisions for which no other decision reduces at least one loss without increasing any other loss. The PF is their image under $F$. There is no bundled reference front for these instances. The training loss for a finite population is described [separately](../../academic/finite.md#stch-set).

## Convex quadratic

`get_problem("quadratic_func", n_obj=128, seed=0)`. Each row $a_i$ is uniform in $[-1,1]^d$ and each $b_i$ uniform in $[-2,2]$. The example also uses 1,024 objectives.

$$
x\in\mathbb R^d,\quad f_i(x)=(a_i^\top x-b_i)^2,\quad i=1,\ldots,m.
$$

**PS** — For strictly positive weights $w$, the weighted least-squares solutions satisfy $A^\top W A x=A^\top Wb$ with $W=\mathrm{diag}(w)$. They are Pareto optimal. This construction can omit boundary solutions.

**PF** — Map each such solution to its vector of squared residuals. The result depends on the sampled instance.

## Mixed linear regression

`get_problem("mixed_linear_regression", seed=0)`. Default $m=1000$, $d=10$, five teachers. In the code protocol the teacher index cycles, $a_i$ is uniform in $[-1,1]^d$ and $c_l$ in $[-2,2]^d$.

$$
b_i=a_i^\top c_{\ell_i}+\sigma\epsilon_i,\quad
\epsilon_i\sim\mathcal N(0,1),\qquad f_i(x)=(a_i^\top x-b_i)^2.
$$

**PS** — Use positive weighted least squares on this mixture. The paper protocol samples teacher indices, uses Gaussian features and teachers, and adds $0.01I$ to $A^\top W A$ when weights sum to one.

**PF** — Evaluate the residual vector at nondominated coefficients. Under `protocol="paper"` each component becomes $(f_i+0.01\|x\|^2)/2$.

## Mixed nonlinear regression

`get_problem("mixed_nonlinear_regression", seed=0)`. The default 1,000 losses share a network with 10 inputs and 10 hidden units. Features and teacher parameters are standard Gaussian.

$$
\begin{aligned}
h_x(a)&=p^\top\max(0,Wa+q)+o,\quad x=(W,p,q,o),\\
b_i&=h_{c_{\ell_i}}(a_i)+\sigma\epsilon_i,\qquad f_i(x)=(h_x(a_i)-b_i)^2.
\end{aligned}
$$

**PS** — Search over $h(d+2)+1$ parameters for hidden width $h$. The default width gives 121 decision variables. Hidden-unit permutations can represent the same predictor. No analytic PS is supplied.

**PF** — Filter evaluated loss vectors by nondominance for a finite approximation. The paper protocol uses random teacher labels and $(f_i+0.01\|x\|^2)/2$.
