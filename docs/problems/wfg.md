# WFG problems

[All problems](../../README.md#problems) · [WFG implementation](../../libmoon/problem/synthetic/wfg.py) · [Huband et al.](https://doi.org/10.1109/TEVC.2005.861417)

## Coordinates and reductions

Minimize all $m$ objectives. Normalize physical coordinates to $y_i=x_i/(2i)\in[0,1]$. The first $k$ entries form the position vector, with $k$ a multiple of $m-1$. The remaining $n-k$ entries form the distance tail. Split the transformed positions into $m-1$ equal consecutive blocks. Reduce each block and the transformed tail to obtain $p_1,\ldots,p_{m-1}$ and $d$, respectively. The default reduction is the arithmetic mean.

$$
f_i=d+2i\,h_i(p),\qquad i=1,\ldots,m.
$$

For a block $b$ of length $q$ the nonseparable reduction uses $c=\lceil q/2\rceil$.

$$
N(b)=\frac{\sum_j b_j+2\sum_{j<l}|b_j-b_l|}{c(1+2(q-c))}.
$$

## Transformations

The scalar transformations below act coordinate by coordinate. Mean-based biases always use the original normalized vector $y$.

$$
\begin{aligned}
T(y)&=|y-0.35|/\begin{cases}0.35&y\le0.35\\0.65&y>0.35,\end{cases}\\
M_b(y)&=\frac{1+\cos(61\pi(1-T(y)))+bT(y)^2}{b+2},\\
B(y,u)&=y^{e(u)},\quad e(u)=\begin{cases}0.02+1.96u&u\le1/2\\1+98(u-1/2)&u>1/2.\end{cases}
\end{aligned}
$$

For the deceptive transform, let $a=|y-0.35|$.

$$
D(y)=\begin{cases}
a/0.001&a\le0.001\\
1-0.95(a-0.001)/0.349&y<0.349\\
1-0.95(a-0.001)/0.649&y>0.351 .
\end{cases}
$$

## Shapes

Write $A_i(a,b)=(\prod_{j=1}^{m-i}a_j)$ multiplied by $b_{m-i+1}$ if $i>1$. With $\theta=\pi p/2$, define

$$
C=A(1-\cos\theta,1-\sin\theta),\qquad L=A(p,1-p),\qquad H=A(\sin\theta,\cos\theta).
$$

The reference PF uses $d=0$. The PS descriptions below give corresponding normalized designs. Convert back via $x_i=2i\,y_i$.

## WFG1

[Coordinates](#coordinates-and-reductions) · [Transforms](#transformations) · [Shapes](#shapes). Use weighted means with weights $2j$ in each block. Let $q=T(y_j)$ for the tail.

$$
\begin{aligned}
U(q)&=\begin{cases}0.8q/0.75&q<0.75\\0.8&0.75\le q\le0.85\\
0.8+0.2(q-0.85)/0.15&q>0.85,\end{cases}\\
t_j&=\begin{cases}y_j^{0.02}&j\le k\\U(T(y_j))^{0.02}&j>k,\end{cases}\\
h_i&=C_i\quad(i<m),\qquad h_m=1-p_1+\sin(10\pi p_1)/(10\pi).
\end{aligned}
$$

**PS** — Set all tail coordinates $y_j=0.35$ for $j>k$. Positions are free.

**PF** — $f_i=2i\,h_i(p)$ on the mixed convex surface, $p\in[0,1]^{m-1}$.

## WFG2

[Coordinates](#coordinates-and-reductions) · [Transforms](#transformations) · [Shapes](#shapes). Keep the positions unchanged and replace consecutive tail pairs $(a,b)$ by $V(a,b)$ before averaging. The tail length must be even.

$$
\begin{aligned}
V(a,b)&=(T(a)+T(b)+2|T(a)-T(b)|)/3,\\
h_i&=C_i\quad(i<m),\qquad h_m=1-p_1\cos^2(5\pi p_1).
\end{aligned}
$$

**PS** — Set $y_{k+1:n}=0.35$. Keep $p_1=0$ and positions where $p_1\cos^2(5\pi p_1)$ strictly exceeds all earlier values.

**PF** — $f_i=2i\,h_i(p)$ on the disconnected record intervals. `get_pf` computes the interval boundaries numerically.

## WFG3

[Coordinates](#coordinates-and-reductions) · [Transforms](#transformations) · [Shapes](#shapes). Keep the positions unchanged and replace consecutive tail pairs $(a,b)$ by $V(a,b)$ before averaging. The tail length must be even.

$$
\begin{aligned}
V(a,b)&=(T(a)+T(b)+2|T(a)-T(b)|)/3,\\
h&=L(p_1,1/2+d(p_2-1/2),\ldots,1/2+d(p_{m-1}-1/2)).
\end{aligned}
$$

**PS** — Set all tail coordinates $y_j=0.35$ for $j>k$. Positions are free.

**PF** — A line segment given by $f_i=2i L_i(p_1,1/2,\ldots,1/2)$.

## WFG4

[Coordinates](#coordinates-and-reductions) · [Transforms](#transformations) · [Shapes](#shapes). Apply the same transformation to all coordinates, then average each block.

$$
t_j=M_{10}(y_j),\qquad f_i=d+2iH_i(p).
$$

**PS** — Set all tail coordinates $y_j=0.35$ for $j>k$. Positions are free.

**PF** — The nonnegative scaled sphere $\sum_i(f_i/(2i))^2=1$.

## WFG5

[Coordinates](#coordinates-and-reductions) · [Transforms](#transformations) · [Shapes](#shapes). Apply the same transformation to all coordinates, then average each block.

$$
t_j=D(y_j),\qquad f_i=d+2iH_i(p).
$$

**PS** — Set all tail coordinates $y_j=0.35$ for $j>k$. Positions are free.

**PF** — The nonnegative scaled sphere $\sum_i(f_i/(2i))^2=1$.

## WFG6

[Coordinates](#coordinates-and-reductions) · [Transforms](#transformations) · [Shapes](#shapes). Reduce every block with $N$.

$$
t_j=\begin{cases}y_j&j\le k\\T(y_j)&j>k,\end{cases}\qquad f_i=d+2iH_i(p).
$$

**PS** — Set all tail coordinates $y_j=0.35$ for $j>k$. Positions are free.

**PF** — The nonnegative scaled sphere $\sum_i(f_i/(2i))^2=1$.

## WFG7

[Coordinates](#coordinates-and-reductions) · [Transforms](#transformations) · [Shapes](#shapes). Bias positions using suffix means $u_j=\mathrm{mean}(y_{j+1:n})$.

$$
t_j=\begin{cases}B(y_j,u_j)&j\le k\\T(y_j)&j>k,\end{cases}\qquad f_i=d+2iH_i(p).
$$

**PS** — Set all tail coordinates $y_j=0.35$ for $j>k$. Positions are free.

**PF** — The nonnegative scaled sphere $\sum_i(f_i/(2i))^2=1$.

## WFG8

[Coordinates](#coordinates-and-reductions) · [Transforms](#transformations) · [Shapes](#shapes). Bias distance variables using prefix means $u_j=\mathrm{mean}(y_{1:j-1})$.

$$
t_j=\begin{cases}y_j&j\le k\\T(B(y_j,u_j))&j>k,\end{cases}\qquad f_i=d+2iH_i(p).
$$

**PS** — Choose positions first. For $j=k+1,\ldots,n$ in ascending order, set $y_j=0.35^{1/e(u_j)}$.

**PF** — The nonnegative scaled sphere $\sum_i(f_i/(2i))^2=1$.

## WFG9

[Coordinates](#coordinates-and-reductions) · [Transforms](#transformations) · [Shapes](#shapes). Use suffix means $u_j=\mathrm{mean}(y_{j+1:n})$ and reduce every block with $N$.

$$
\begin{aligned}
b_j&=B(y_j,u_j)\quad(j<n),\quad b_n=y_n,\\
t_j&=\begin{cases}D(b_j)&j\le k\\M_{95}(b_j)&j>k,\end{cases}\quad f_i=d+2iH_i(p).
\end{aligned}
$$

**PS** — Start with $y_n=0.35$. For $j=n-1,\ldots,k+1$ in descending order, set $y_j=0.35^{1/e(u_j)}$. Positions are free.

**PF** — The nonnegative scaled sphere $\sum_i(f_i/(2i))^2=1$.
