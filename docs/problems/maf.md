# MaF problems

[All problems](../../README.md#problems) · [Implementation](../../libmoon/problem/synthetic/maf.py) · [CEC 2018 report](https://www.tech.dmu.ac.uk/~syang/TR-CEC2018-MaOO-Competition.pdf)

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

## MaF1

[Shape functions](#shape-functions) · Inverted simplex.

$$
F(x)=(1+G)(\mathbf1-L(u)).
$$

**PS** — $z_j=1/2$ for all tail coordinates, with $u$ free.

**PF** — $\mathbf1-s$ for $s\in\Delta$. The default scale is one.

## MaF2

[Shape functions](#shape-functions) · Split the tail into $m$ consecutive groups $I_i$ of equal floor width, assigning any remainder to the last group.

$$
g_i=\tfrac14\sum_{j\in I_i}(z_j-1/2)^2,\quad f_i=(1+g_i)S_i(1/4+u/2).
$$

**PS** — $z_j=1/2$ for all tail coordinates, with $u$ free.

**PF** — A spherical patch with each normalized angle in $[1/4,3/4]$.

## MaF3

[Shape functions](#shape-functions) · Convex transformation of the spherical coordinates.

$$
a=(1+R)S(u),\qquad F(x)=(a_1^4,\ldots,a_{m-1}^4,a_m^2).
$$

**PS** — $z_j=1/2$ for all tail coordinates, with $u$ free.

**PF** — $f_i\ge0$ and $\sum_{i<m}\sqrt{f_i}+f_m=1$.

## MaF4

[Shape functions](#shape-functions) · Inverted sphere with increasing scales.

$$
f_i=2^i(1+R)(1-S_i(u)).
$$

**PS** — $z_j=1/2$ for all tail coordinates, with $u$ free.

**PF** — $f_i=2^i(1-s_i)$ with $s\ge0$ and $\|s\|_2=1$.

## MaF5

[Shape functions](#shape-functions) · Biased angles with decreasing scales.

$$
f_i=2^{m-i+1}(1+G)S_i(u^{100}).
$$

**PS** — $z_j=1/2$ for all tail coordinates, with $u$ free.

**PF** — $f\ge0$ with $\sum_i(f_i/2^{m-i+1})^2=1$.

## MaF6

[Shape functions](#shape-functions) · Degenerate angular coordinates.

$$
F(x)=(1+100G)S(D_G(u)).
$$

**PS** — $z_j=1/2$ for all tail coordinates, with $u$ free.

**PF** — The reference curve $S(t,1/2,\ldots,1/2)$ for $0\le t\le1$. This parameterization describes the sampled curve without asserting completeness in higher dimensions.

## MaF7

[Shape functions](#shape-functions) · Disconnected regions as in DTLZ7.

$$
g=1+9\,\mathrm{mean}(z),\qquad
F(x)=\left(u,\ m(1+g)-\sum_{j=1}^{m-1}u_j(1+\sin(3\pi u_j))\right).
$$

**PS** — $z=0$. Each $u_j$ sets a strict running maximum of $t(1+\sin(3\pi t))$ from the left, including the initial point. The ranges are approximately $[0,0.251412]$ and $(0.631627,0.859401]$.

**PF** — Substitute $g=1$ and those position ranges into $F$ to obtain $2^{m-1}$ patches.

## MaF8

$x\in[-10^4,10^4]^2$. Let $v_i=(\sin(2\pi i/m),\cos(2\pi i/m))$ with cyclic indices.

$$
f_i(x)=\|x-v_i\|_2.
$$

**PS** — The filled regular polygon spanned by the $v_i$ supplies the reference designs.

**PF** — The image of that polygon under the vector of vertex distances.

## MaF9

$x\in[-10^4,10^4]^2$. Let $v_i=(\sin(2\pi i/m),\cos(2\pi i/m))$ with cyclic indices.

$$
n_i=\frac{v_i+v_{i+1}}{\|v_i+v_{i+1}\|_2},\qquad f_i(x)=|n_i^\top x-\cos(\pi/m)|.
$$

**PS** — The filled regular polygon spanned by the $v_i$ supplies the reference designs. Use `invalid_mask` and `repair` for excluded outer polygons before evaluating candidate designs.

**PF** — The vector of distances to the supporting lines on the central polygon. There $\sum_i f_i=m\cos(\pi/m)$.

## MaF10

[WFG1 transformations and shape](wfg.md#wfg1) · $x_i\in[0,2i]$, $n=m+9$ by default.

$$
F(x)=\mathrm{WFG}1(x\,;\ k=m-1),\quad f_i=d+2i\,h_i(p).
$$

**PS** — $x_i=0.7i$ for $i>m-1$. The other variables are free.

**PF** — The WFG1 mixed shape with zero distance.

## MaF11

[WFG2 transformations and shape](wfg.md#wfg2) · $x_i\in[0,2i]$, $n=m+9$ by default.

$$
F(x)=\mathrm{WFG}2(x\,;\ k=m-1),\quad f_i=d+2i\,h_i(p).
$$

**PS** — $x_i=0.7i$ for $i>m-1$. Keep only the WFG2 record intervals for the first position.

**PF** — The disconnected WFG2 shape with zero distance.

## MaF12

[WFG9 transformations and shape](wfg.md#wfg9) · $x_i\in[0,2i]$, $n=m+9$ by default.

$$
F(x)=\mathrm{WFG}9(x\,;\ k=m-1),\quad f_i=d+2i\,h_i(p).
$$

**PS** — Set normalized tail coordinates recursively from the last one so their biased values equal $0.35$, as in [WFG9](wfg.md#wfg9).

**PF** — $f\ge0$, $\sum_i(f_i/(2i))^2=1$.

## MaF13

[Shape functions](#shape-functions) · $x_1,x_2\in[0,1]$ and $x_{3:n}\in[-2,2]^{n-2}$. For $i=1,2,3$, $J_i$ contains indices $j\ge3$ congruent to $i$ modulo 3.

$$
\begin{aligned}
r_j&=x_j-2x_2\sin(2\pi x_1+j\pi/n),\\
f_i&=S_{4-i}(x_1,x_2)+\frac{2}{|J_i|}\sum_{j\in J_i}r_j^2,\quad i\le3,\\
f_i&=f_1^2+f_2^{10}+f_3^{10}+\frac2{n-3}\sum_{j=4}^n r_j^2,\quad i>3.
\end{aligned}
$$

**PS** — Set $r_j=0$ for all $j\ge3$.

**PF** — The first three objectives lie on the nonnegative unit sphere. Each extra objective equals $f_1^2+f_2^{10}+f_3^{10}$.

## Large-scale groups

MaF14 and MaF15 use $n=20m$ by default, $u\in[0,1]^{m-1}$, $x_{m:n}\in[0,10]^{n-m+1}$. Set $c_0=0.1$, $c_i=3.8c_{i-1}(1-c_{i-1})$ and $s_i=\lfloor c_i(n-m+1)/(2\sum_{j=1}^m c_j)\rfloor$. For group $i$ take two consecutive blocks of length $s_i$ from the transformed tail. Average the two block costs and divide by $s_i$ to form $g_i$. Leftover entries do not affect $F$.

## MaF14

[Large-scale groups](#large-scale-groups) · [Shape functions](#shape-functions). The block cost $B_i$ alternates between Rastrigin and Rosenbrock.

$$
\begin{aligned}
y_j&=(1+j/n)x_j-10x_1,\quad j\ge m,\\
B_i(b)&=\begin{cases}\sum_l (b_l^2+20\sin^2(\pi b_l)) & i\text{ odd}\\
\sum_{l<s_i}(100(b_l^2-b_{l+1})^2+(b_l-1)^2)&i\text{ even},\end{cases}\\
f_i&=(1+g_i)L_i(u).
\end{aligned}
$$

**PS** — A zero-cost construction sets transformed blocks to zero in odd groups and one in even groups. Invert $y_j$ within the bounds. A one-entry Rosenbrock block contributes zero for any value.

**PF** — The reference sample uses $\Delta$. The box can restrict which zero-cost designs are attainable at a chosen position.

## MaF15

[Large-scale groups](#large-scale-groups) · [Shape functions](#shape-functions). The block cost alternates between Griewank and squared norm.

$$
\begin{aligned}
y_j&=(1+\cos(\pi j/(2n)))x_j-10x_1,\quad j\ge m,\\
B_i(b)&=\begin{cases}1+\sum_l b_l^2/4000-\prod_l\cos(b_l/\sqrt l)&i\text{ odd}\\
\sum_l b_l^2&i\text{ even},\end{cases}\\
f_i&=(1+g_i+g_{i+1})(1-S_i(u)),\qquad g_{m+1}=0.
\end{aligned}
$$

**PS** — Set every used $y_j=0$, leaving the position variables free.

**PF** — $\mathbf1-s$ with $s\ge0$ and $\|s\|_2=1$.
