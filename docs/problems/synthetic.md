# ZDT, VLMOP and UF problems

[All problems](../../README.md#problems) · [Dimensions and bounds](../PROBLEM_CATALOG.md#synthetic-benchmarks) · [ZDT implementation](../../libmoon/problem/synthetic/zdt.py) · [VLMOP implementation](../../libmoon/problem/synthetic/vlmop.py) · [UF implementation](../../libmoon/problem/synthetic/uf.py)

All objectives are minimized. **PS** denotes the nondominated decisions in the feasible domain. **PF** is their image in objective space. Indices start at 1. The formulas use raw objectives. For example, `get_problem("ZDT3").get_pf(200)` samples the five pieces of the front.

## ZDT notation

Write $t=x_1$ and $G=1+9\sum_{j=2}^n x_j/(n-1)$. Continuous problems default to $n=10$. See the [ZDT definitions](https://pymoo.org/problems/multi/zdt.html).

## ZDT1

$x\in[0,1]^n$. Use $t=x_1$ and $G=1+9\,\mathrm{mean}(x_{2:n})$.

$$
F(x)=(t,\,G(1-\sqrt{t/G})).
$$

**PS** — $x_{2:n}=0$, $0\le t\le1$.

**PF** — $(t,1-\sqrt t)$ for $0\le t\le1$.

[Recorded objective pairs](../../results/zero-order/README.md#objective-pairs)

## ZDT2

$x\in[0,1]^n$. Use $t=x_1$ and $G=1+9\,\mathrm{mean}(x_{2:n})$.

$$
F(x)=(t,\,G(1-(t/G)^2)).
$$

**PS** — $x_{2:n}=0$, $0\le t\le1$.

**PF** — $(t,1-t^2)$ for $0\le t\le1$.

## ZDT3

$x\in[0,1]^n$. Use $t=x_1$ and $G=1+9\,\mathrm{mean}(x_{2:n})$.

$$
F(x)=(t,\,G-\sqrt{tG}-t\sin(10\pi t)).
$$

**PS** — $x_{2:n}=0$ and $t$ sets a new strict low in $1-\sqrt t-t\sin(10\pi t)$ as $t$ increases from zero.

**PF** — $(t,1-\sqrt t-t\sin(10\pi t))$ on five pieces. Approximate $t$ ranges are $[0,0.08300]$, $(0.18223,0.25776]$, $(0.40931,0.45388]$, $(0.61840,0.65251]$ and $(0.82333,0.85183]$.

## ZDT4

$t=x_1\in[0,1]$ and $x_{2:n}\in[-5,5]^{n-1}$.

$$
\begin{aligned}
g&=1+10(n-1)+\sum_{j=2}^n(x_j^2-10\cos(4\pi x_j)),\\
F(x)&=(t,g-\sqrt{tg}).
\end{aligned}
$$

**PS** — $x_{2:n}=0$, with $t$ free.

**PF** — $(t,1-\sqrt t)$ for $0\le t\le1$.

## ZDT5

The first block has 30 bits, followed by $b$ blocks of five bits each ($b=10$ by default). Let $u_0,\ldots,u_b$ count the ones in each block.

$$
f_1=1+u_0,\qquad f_2=\frac{\sum_{j=1}^b v(u_j)}{f_1},\quad
v(u)=\begin{cases}1&u=5\\2+u&u<5.\end{cases}
$$

**PS** — All trailing bits equal one. The first 30 bits are arbitrary.

**PF** — 31 distinct points $(k,b/k)$ for integers $1\le k\le31$.

## ZDT6

$x\in[0,1]^n$, $t=x_1$.

$$
\begin{aligned}
f_1&=1-e^{-4t}\sin^6(6\pi t),\\
g&=1+9\left(\frac{\sum_{j=2}^n x_j}{n-1}\right)^{1/4},\qquad f_2=g-f_1^2/g.
\end{aligned}
$$

**PS** — $x_{2:n}=0$, with $t$ free.

**PF** — $(s,1-s^2)$ for $s\in[f_1(t_*),1]$, where $t_*=\arctan(9\pi)/(6\pi)$ and $f_1(t_*)\approx0.280775$.

## VLMOP1

$x\in[-1,1]^n$, $a=(1,\ldots,1)/\sqrt n$, $n=10$ by default.

$$
F(x)=\tfrac14(\|x-a\|_2^2,\ \|x+a\|_2^2).
$$

**PS** — The segment $x=(2t-1)a$ for $0\le t\le1$.

**PF** — $((1-t)^2,t^2)$ on the same interval.

[Recorded objective pairs](../../results/zero-order/README.md#objective-pairs)

## VLMOP2

$x\in[-1,1]^n$, $a=(1,\ldots,1)/\sqrt n$, $n=10$ by default.

$$
F(x)=(1-e^{-\|x-a\|_2^2},\ 1-e^{-\|x+a\|_2^2}).
$$

**PS** — The segment $x=(2t-1)a$ for $0\le t\le1$.

**PF** — $(1-e^{-4(1-t)^2},1-e^{-4t^2})$ on the same interval.

[Solver comparison](../../README.md#pareto-solutions-on-vlmop2)

## UF notation

[CEC 2009 report](https://al-roomi.org/multimedia/CEC_Database/CEC2009/MultiObjectiveEA/CEC2009_MultiObjectiveEA_TechnicalReport.pdf) · [Implementation](../../libmoon/problem/synthetic/uf.py)

Let $t=x_1$, $v=x_2$ and $n=30$ by default. With $m$ objectives, group $J_i$ contains indices $j=m,\ldots,n$ congruent to $i$ modulo $m$. Define two group penalties for residuals $r_j$.

$$
\begin{aligned}
P_i(h)&=\frac{2}{|J_i|}\sum_{j\in J_i}h(r_j),\\
Q_i&=\frac{2}{|J_i|}\left(4\sum_{j\in J_i}r_j^2+2-2\prod_{j\in J_i}\cos(20\pi r_j/\sqrt j)\right).
\end{aligned}
$$

$P(h)$ and $Q$ denote the corresponding vectors. For UF1–7 set $\theta_j=6\pi t+j\pi/n$. For UF8–10 let

$$
S(t,v)=(\cos(\pi t/2)\cos(\pi v/2),\ \cos(\pi t/2)\sin(\pi v/2),\ \sin(\pi t/2)).
$$

## UF1

[Group notation](#uf-notation) · $t\in[0,1]$, $x_{2:n}\in[-1,1]^{n-1}$.

$$
\begin{aligned}
r_j&=x_j-\sin\theta_j,\\
F(x)&=(t,1-\sqrt t)+P(r^2).
\end{aligned}
$$

**PS** — $r_j=0$ for every $j\ge2$ and $0\le t\le1$.

**PF** — $(t,1-\sqrt t)$ for $0\le t\le1$.

## UF2

[Group notation](#uf-notation) · $t\in[0,1]$, $x_{2:n}\in[-1,1]^{n-1}$.

$$
\begin{aligned}
r_j&=x_j-(0.3t^2\cos(4\theta_j)+0.6t)
\begin{cases}\cos\theta_j&j\text{ odd}\\\sin\theta_j&j\text{ even}\end{cases},\\
F(x)&=(t,1-\sqrt t)+P(r^2).
\end{aligned}
$$

**PS** — $r_j=0$ for every $j\ge2$ and $0\le t\le1$.

**PF** — $(t,1-\sqrt t)$ for $0\le t\le1$.

## UF3

[Group notation](#uf-notation) · $t\in[0,1]$, $x_{2:n}\in[0,1]^{n-1}$.

$$
\begin{aligned}
r_j&=x_j-t^{1/2+1.5(j-2)/(n-2)},\\
F(x)&=(t,1-\sqrt t)+Q.
\end{aligned}
$$

**PS** — $r_j=0$ for every $j\ge2$ and $0\le t\le1$.

**PF** — $(t,1-\sqrt t)$ for $0\le t\le1$.

## UF4

[Group notation](#uf-notation) · $t\in[0,1]$, $x_{2:n}\in[-2,2]^{n-1}$.

$$
\begin{aligned}
r_j&=x_j-\sin\theta_j,\\
F(x)&=(t,1-t^2)+P\!\left(\frac{|r|}{1+e^{2|r|}}\right).
\end{aligned}
$$

**PS** — $r_j=0$ for every $j\ge2$ and $0\le t\le1$.

**PF** — $(t,1-t^2)$ for $0\le t\le1$.

## UF5

[Group notation](#uf-notation) · $t\in[0,1]$, $x_{2:n}\in[-1,1]^{n-1}$.

$$
\begin{aligned}
r_j&=x_j-\sin\theta_j,\\
F(x)&=(t,1-t)+0.15|\sin(20\pi t)|\mathbf1+P(2r^2+2\sin^2(2\pi r)).
\end{aligned}
$$

**PS** — $r_j=0$ for every $j\ge2$ and $t=k/20$ for integers $k=0,\ldots,20$.

**PF** — 21 points $(t,1-t)$ for those values of $t$.

## UF6

[Group notation](#uf-notation) · $t\in[0,1]$, $x_{2:n}\in[-1,1]^{n-1}$.

$$
\begin{aligned}
r_j&=x_j-\sin\theta_j,\\
F(x)&=(t,1-t)+0.7\max(0,\sin(4\pi t))\mathbf1+Q.
\end{aligned}
$$

**PS** — $r_j=0$ for every $j\ge2$ and $t\in\{0\}\cup[1/4,1/2]\cup[3/4,1]$.

**PF** — $(t,1-t)$ on the two intervals plus the isolated point $(0,1)$.

## UF7

[Group notation](#uf-notation) · $t\in[0,1]$, $x_{2:n}\in[-1,1]^{n-1}$.

$$
\begin{aligned}
r_j&=x_j-\sin\theta_j,\\
F(x)&=(t^{1/5},1-t^{1/5})+P(r^2).
\end{aligned}
$$

**PS** — $r_j=0$ for every $j\ge2$ and $0\le t\le1$.

**PF** — $(s,1-s)$ for $0\le s\le1$.

## UF8

[Group notation](#uf-notation) · $(t,v)=(x_1,x_2)\in[0,1]^2$, $x_{3:n}\in[-2,2]^{n-2}$.

$$
\begin{aligned}
r_j&=x_j-2v\sin(2\pi t+j\pi/n),\\
F(x)&=S(t,v)+P(r^2).
\end{aligned}
$$

**PS** — $r_j=0$ for all $j\ge3$ with both position variables free.

**PF** — The nonnegative unit sphere in three objectives, $\sum_i f_i^2=1$.

## UF9

[Group notation](#uf-notation) · $(t,v)=(x_1,x_2)\in[0,1]^2$, $x_{3:n}\in[-2,2]^{n-2}$.

$$
\begin{aligned}
r_j&=x_j-2v\sin(2\pi t+j\pi/n),\\
h&=0.55\max(0,1-4(2t-1)^2),\\
F(x)&=((h+t)v,(h+1-t)v,1-v)+P(r^2).
\end{aligned}
$$

**PS** — $r_j=0$ for all $j\ge3$, with $t\in[0,1/4]\cup[3/4,1]$ or $v=0$.

**PF** — $(tv,(1-t)v,1-v)$ on two triangular patches meeting at $(0,0,1)$.

## UF10

[Group notation](#uf-notation) · $(t,v)=(x_1,x_2)\in[0,1]^2$, $x_{3:n}\in[-2,2]^{n-2}$.

$$
\begin{aligned}
r_j&=x_j-2v\sin(2\pi t+j\pi/n),\\
F(x)&=S(t,v)+P(4r^2+2\sin^2(4\pi r)).
\end{aligned}
$$

**PS** — $r_j=0$ for all $j\ge3$ with both position variables free.

**PF** — The nonnegative unit sphere in three objectives, $\sum_i f_i^2=1$.
