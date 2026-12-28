# DTLZ problems

[All problems](../../README.md#problems) · [Factory defaults](../PROBLEM_CATALOG.md#synthetic-benchmarks) · [Implementation](../../libmoon/problem/synthetic/dtlz.py) · [DTLZ background](https://pymoo.org/problems/many/dtlz.html)

## Shape functions

Let $m$ be the objective count, $u=(x_1,\ldots,x_{m-1})$ the position vector and $z=(x_m,\ldots,x_n)$ the tail. Coordinates lie in $[0,1]$ unless stated otherwise. Define

$$
\begin{aligned}
G&=\sum_j(z_j-1/2)^2,\qquad
R=100\sum_j\left[(z_j-1/2)^2+2\sin^2(10\pi(z_j-1/2))\right],\\
A_i(a,b)&=\left(\prod_{j=1}^{m-i}a_j\right)
\begin{cases}1&i=1\\ b_{m-i+1}&i>1,\end{cases}\\
L(u)&=A(u,1-u),\quad S(u)=A(\cos(\pi u/2),\sin(\pi u/2)),\\
D_g(u)&=\left(u_1,\frac{1/2+g u_2}{1+g},\ldots,\frac{1/2+g u_{m-1}}{1+g}\right).
\end{aligned}
$$

$L$ parametrizes the unit simplex and $S$ the positive orthant of the unit sphere. Write $\Delta$ for the nonnegative simplex with unit sum. A **PS** construction gives decisions that attain the stated **PF**. Where a reference curve is specified, it describes what `get_pf` samples.

## DTLZ1

[Shape functions](#shape-functions) · Minimize a multimodal linear-front problem.

$$
F(x)=\tfrac12(1+R)L(u).
$$

**PS** — $z_j=1/2$ for all tail coordinates, with $u$ free.

**PF** — $f_i\ge0$ and $\sum_i f_i=1/2$.

## DTLZ2

[Shape functions](#shape-functions) · Minimize spherical objectives.

$$
F(x)=(1+G)S(u).
$$

**PS** — $z_j=1/2$ for all tail coordinates, with $u$ free.

**PF** — $f_i\ge0$ and $\sum_i f_i^2=1$.

[Recorded hypervolume](../../results/moea/README.md#hypervolume)

## DTLZ3

[Shape functions](#shape-functions) · Minimize a multimodal spherical problem.

$$
F(x)=(1+R)S(u).
$$

**PS** — $z_j=1/2$ for all tail coordinates, with $u$ free.

**PF** — $f_i\ge0$ and $\sum_i f_i^2=1$.

## DTLZ4

[Shape functions](#shape-functions) · Minimize a biased spherical problem.

$$
F(x)=(1+G)S(u^{100}).
$$

**PS** — $z_j=1/2$ for all tail coordinates, with $u$ free.

**PF** — $f_i\ge0$ and $\sum_i f_i^2=1$. The exponent changes the density induced by uniform positions.

## DTLZ5

[Shape functions](#shape-functions) · Minimize a squared-distance angular problem.

$$
F(x)=(1+G)S(D_G(u)).
$$

**PS** — Reference decisions have $z_j=1/2$, $u_1=t$ and arbitrary other positions.

**PF** — The reference curve $S(t,1/2,\ldots,1/2)$ for $0\le t\le1$. This parameterization describes the sampled curve without asserting completeness in higher dimensions.

## DTLZ6

[Shape functions](#shape-functions) · Minimize a fractional-power angular problem.

$$
g=\sum_j z_j^{0.1},\qquad F(x)=(1+g)S(D_g(u)).
$$

**PS** — Reference decisions have $z=0$, $u_1=t$ and arbitrary other positions.

**PF** — The reference curve $S(t,1/2,\ldots,1/2)$ for $0\le t\le1$. This parameterization describes the sampled curve without asserting completeness in higher dimensions.

## DTLZ7

[Shape functions](#shape-functions) · Minimize a disconnected-front problem.

$$
g=1+9\,\mathrm{mean}(z),\qquad
F(x)=\left(u,\ m(1+g)-\sum_{j=1}^{m-1}u_j(1+\sin(3\pi u_j))\right).
$$

**PS** — $z=0$. Each $u_j$ sets a strict running maximum of $t(1+\sin(3\pi t))$ from the left, including the initial point. The ranges are approximately $[0,0.251412]$ and $(0.631627,0.859401]$.

**PF** — Substitute $g=1$ and those position ranges into $F$ to obtain $2^{m-1}$ patches.
