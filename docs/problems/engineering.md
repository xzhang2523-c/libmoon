# Engineering design problems

[All problems](../../README.md#problems) · [RE suite](https://github.com/ryojitanabe/reproblems) · [Implementation and discrete choices](../../libmoon/problem/engineering/benchmarks.py) · [Normalization](../PROBLEM_CATALOG.md#objective-normalization)

Each section gives the raw objectives to minimize. The input is $z$ with componentwise bounds. Use $x_j=z_j$ unless a formula specifies a transformation. Rounding breaks ties to even. `nearest` selects the closest entry from the problem's `feasible_vals` list. Where present, a final violation objective adds the negative parts of constraint margins, with $[v]_+=\max(0,v)$.

The Pareto set (PS) contains the designs for which no other design improves one objective without worsening another. The Pareto front (PF) is their image. The linked files contain approximate fronts in physical units, without matching designs.

For each objective $i$, LibMOON takes the minimum and maximum over the bundled reference rows $R$ and returns

$$
\widehat f_i(z)=\frac{f_i(z)-\min_{r\in R}r_i}{\max_{r\in R}r_i-\min_{r\in R}r_i}.
$$

This puts the reference front in $[0,1]^m$. New evaluations can fall outside this range. For instance, `get_problem("RE21").get_pf()` returns normalized rows and `get_problem("RE21", normalize=False).get_pf()` returns the raw values.

## RE21

**Four-bar truss** · 4 variables · 2 objectives

$$
(1, \sqrt{2}, \sqrt{2}, 1)\le z\le (3, 3, 3, 3).
$$

**PS** — Nondominated four-bar truss designs in the domain above.

**PF** — [1,000 raw reference vectors](../../libmoon/third_party/reproblems/RE21.txt) · `get_problem("RE21").get_pf()`

$$
\begin{aligned}
F&=10 \\
E&=2\cdot 100000 \\
L&=200 \\
f_{1}&=L\,\left(2\,x_{1}+\sqrt{2}\,x_{2}+\sqrt{x_{3}}+x_{4}\right) \\
f_{2}&=\frac{F\,L}{E}\,\left(\frac{2}{x_{1}}+\frac{2\,\sqrt{2}}{x_{2}}-\frac{2\,\sqrt{2}}{x_{3}}+\frac{2}{x_{4}}\right)
\end{aligned}
$$

## RE22

**Reinforced concrete beam** · 3 variables · 2 objectives

$$
(0.2, 0, 0)\le z\le (15, 20, 40).
$$

Use the nearest available reinforcement area for $z_1$ and exclude $z_2=0$.

**PS** — Nondominated reinforced concrete beam designs in the domain above.

**PF** — [1,000 raw reference vectors](../../libmoon/third_party/reproblems/RE22.txt) · `get_problem("RE22").get_pf()`

$$
\begin{aligned}
x_{1}&=\operatorname{nearest}(z_{1}) \\
f_{1}&=29.4\,x_{1}+0.6\,x_{2}\,x_{3} \\
c_{1}&=x_{1}\,x_{3}-7.735\,\frac{x_{1}^{2}}{x_{2}}-180 \\
c_{2}&=4-\frac{x_{3}}{x_{2}} \\
f_{2}&=\sum_{j=1}^{2}[-c_j]_+
\end{aligned}
$$

## RE23

**Pressure vessel** · 4 variables · 2 objectives

$$
(1, 1, 10, 10)\le z\le (100, 100, 200, 240).
$$

The first two variables count thickness increments of $1/16$.

**PS** — Nondominated pressure vessel designs in the domain above.

**PF** — [1,000 raw reference vectors](../../libmoon/third_party/reproblems/RE23.txt) · `get_problem("RE23").get_pf()`

$$
\begin{aligned}
x_{1}&=0.0625\,\operatorname{round}(z_{1}) \\
x_{2}&=0.0625\,\operatorname{round}(z_{2}) \\
f_{1}&=0.6224\,x_{1}\,x_{3}\,x_{4}+1.7781\,x_{2}\,x_{3}^{2} \\
&\quad +3.1661\,x_{1}^{2}\,x_{4}+19.84\,x_{1}^{2}\,x_{3} \\
c_{1}&=x_{1}-0.0193\,x_{3} \\
c_{2}&=x_{2}-0.00954\,x_{3}
\end{aligned}
$$

$$
\begin{aligned}
c_{3}&=\pi\,x_{3}^{2}\,x_{4}+\frac{4}{3}\,\pi\,x_{3}^{3}-1296000 \\
f_{2}&=\sum_{j=1}^{3}[-c_j]_+
\end{aligned}
$$

## RE24

**Hatch cover** · 2 variables · 2 objectives

$$
(0.5, 0.5)\le z\le (4, 50).
$$

**PS** — Nondominated hatch cover designs in the domain above.

**PF** — [1,000 raw reference vectors](../../libmoon/third_party/reproblems/RE24.txt) · `get_problem("RE24").get_pf()`

$$
\begin{aligned}
f_{1}&=x_{1}+120\,x_{2} \\
E&=700000 \\
\sigma_{b,\max}&=700 \\
\tau_{\max}&=450 \\
\delta_{\max}&=1.5 \\
\sigma_k&=\frac{E\,x_{1}^{2}}{100}
\end{aligned}
$$

$$
\begin{aligned}
\sigma_b&=\frac{4500}{x_{1}\,x_{2}} \\
\tau&=\frac{1800}{x_{2}} \\
\delta&=\frac{56.2\cdot 10000}{E\,x_{1}\,x_{2}^{2}} \\
c_{1}&=1-\frac{\sigma_b}{\sigma_{b,\max}} \\
c_{2}&=1-\frac{\tau}{\tau_{\max}} \\
c_{3}&=1-\frac{\delta}{\delta_{\max}}
\end{aligned}
$$

$$
\begin{aligned}
c_{4}&=1-\frac{\sigma_b}{\sigma_k} \\
f_{2}&=\sum_{j=1}^{4}[-c_j]_+
\end{aligned}
$$

## RE25

**Coil spring** · 3 variables · 2 objectives

$$
(1, 0.6, 0.09)\le z\le (70, 3, 0.5).
$$

Round the coil count and snap the wire diameter to the nearest available gauge.

**PS** — Nondominated coil spring designs in the domain above.

**PF** — [1,000 raw reference vectors](../../libmoon/third_party/reproblems/RE25.txt) · `get_problem("RE25").get_pf()`

$$
\begin{aligned}
x_{1}&=\operatorname{round}(z_{1}) \\
x_{3}&=\operatorname{nearest}(z_{3}) \\
f_{1}&=\frac{\pi^{2}\,x_{2}\,x_{3}^{2}\,\left(x_{1}+2\right)}{4} \\
\mathrm{Cf}&=\frac{4\,\frac{x_{2}}{x_{3}}-1}{4\,\frac{x_{2}}{x_{3}}-4} \\
&\quad +\frac{0.615\,x_{3}}{x_{2}} \\
\mathrm{Fmax}&=1000
\end{aligned}
$$

$$
\begin{aligned}
S&=189000 \\
G&=11.5\cdot 1000000 \\
K&=\frac{G\,x_{3}^{4}}{8\,x_{1}\,x_{2}^{3}} \\
\mathrm{lmax}&=14 \\
\mathrm{lf}&=\frac{\mathrm{Fmax}}{K}+1.05\,\left(x_{1}+2\right)\,x_{3} \\
\mathrm{Fp}&=300
\end{aligned}
$$

$$
\begin{aligned}
\mathrm{sigmaP}&=\frac{\mathrm{Fp}}{K} \\
\mathrm{sigmaPM}&=6 \\
\mathrm{sigmaW}&=1.25 \\
c_{1}&=-\frac{8\,\mathrm{Cf}\,\mathrm{Fmax}\,x_{2}}{\pi\,x_{3}^{3}}+S \\
c_{2}&=-\mathrm{lf}+\mathrm{lmax} \\
c_{3}&=-3+\frac{x_{2}}{x_{3}}
\end{aligned}
$$

$$
\begin{aligned}
c_{4}&=-\mathrm{sigmaP}+\mathrm{sigmaPM} \\
c_{5}&=-\mathrm{sigmaP}-\frac{\mathrm{Fmax}-\mathrm{Fp}}{K} \\
&\quad -1.05\,\left(x_{1}+2\right)\,x_{3}+\mathrm{lf} \\
c_{6}&=\mathrm{sigmaW}-\frac{\mathrm{Fmax}-\mathrm{Fp}}{K} \\
f_{2}&=\sum_{j=1}^{6}[-c_j]_+
\end{aligned}
$$

## RE31

**Two-bar truss** · 3 variables · 3 objectives

$$
(0.00001, 0.00001, 1)\le z\le (100, 100, 3).
$$

**PS** — Nondominated two-bar truss designs in the domain above.

**PF** — [1,500 raw reference vectors](../../libmoon/third_party/reproblems/RE31.txt) · `get_problem("RE31").get_pf()`

$$
\begin{aligned}
f_{1}&=x_{1}\,\sqrt{16+x_{3}^{2}}+x_{2}\,\sqrt{1+x_{3}^{2}} \\
f_{2}&=\frac{20\,\sqrt{16+x_{3}^{2}}}{x_{1}\,x_{3}} \\
c_{1}&=0.1-f_{1} \\
c_{2}&=100000-f_{2} \\
c_{3}&=100000-\frac{80\,\sqrt{1+x_{3}^{2}}}{x_{3}\,x_{2}} \\
f_{3}&=\sum_{j=1}^{3}[-c_j]_+
\end{aligned}
$$

## RE32

**Welded beam** · 4 variables · 3 objectives

$$
(0.125, 0.1, 0.1, 0.125)\le z\le (5, 10, 10, 5).
$$

**PS** — Nondominated welded beam designs in the domain above.

**PF** — [1,500 raw reference vectors](../../libmoon/third_party/reproblems/RE32.txt) · `get_problem("RE32").get_pf()`

$$
\begin{aligned}
P&=6000 \\
L&=14 \\
E&=30\cdot 1000000 \\
G&=12\cdot 1000000 \\
\tau_{\max}&=13600 \\
\sigma_{\max}&=30000
\end{aligned}
$$

$$
\begin{aligned}
f_{1}&=1.10471\,x_{1}^{2}\,x_{2} \\
&\quad +0.04811\,x_{3}\,x_{4}\,\left(14+x_{2}\right) \\
f_{2}&=\frac{4\,P\,L^{3}}{E\,x_{4}\,x_{3}^{3}} \\
M&=P\,\left(L+\frac{x_{2}}{2}\right) \\
t_{1}&=\frac{x_{2}^{2}}{4}+\left(\frac{x_{1}+x_{3}}{2}\right)^{2} \\
R&=\sqrt{t_{1}}
\end{aligned}
$$

$$
\begin{aligned}
t_{2}&=\frac{x_{2}^{2}}{12}+\left(\frac{x_{1}+x_{3}}{2}\right)^{2} \\
J&=2\,\sqrt{2}\,x_{1}\,x_{2}\,t_{2} \\
\tau''&=\frac{M\,R}{J} \\
\tau'&=\frac{P}{\sqrt{2}\,x_{1}\,x_{2}} \\
t_{3}&=\tau'^{2}+\frac{2\,\tau'\,\tau''\,x_{2}}{2\,R}+\tau''^{2} \\
\tau&=\sqrt{t_{3}}
\end{aligned}
$$

$$
\begin{aligned}
\sigma&=\frac{6\,P\,L}{x_{4}\,x_{3}^{2}} \\
t_{4}&=\frac{4.013\,E\,\sqrt{\frac{x_{3}^{2}\,x_{4}^{6}}{36}}}{L^{2}} \\
u&=\frac{x_{3}}{2\,L}\,\sqrt{\frac{E}{4\,G}} \\
\mathrm{PC}&=t_{4}\,\left(1-u\right) \\
c_{1}&=\tau_{\max}-\tau \\
c_{2}&=\sigma_{\max}-\sigma
\end{aligned}
$$

$$
\begin{aligned}
c_{3}&=x_{4}-x_{1} \\
c_{4}&=\mathrm{PC}-P \\
f_{3}&=\sum_{j=1}^{4}[-c_j]_+
\end{aligned}
$$

## RE33

**Disc brake** · 4 variables · 3 objectives

$$
(55, 75, 1000, 11)\le z\le (80, 110, 3000, 20).
$$

Exclude $z_1=z_2$ because the radius difference appears in a denominator.

**PS** — Nondominated disc brake designs in the domain above.

**PF** — [1,500 raw reference vectors](../../libmoon/third_party/reproblems/RE33.txt) · `get_problem("RE33").get_pf()`

$$
\begin{aligned}
f_{1}&=4.9\cdot 0.00001\,\left(x_{2}^{2}-x_{1}^{2}\right)\,\left(x_{4}-1\right) \\
f_{2}&=\frac{9.82\cdot 1000000\,\left(x_{2}^{2}-x_{1}^{2}\right)}{x_{3}\,x_{4}\,\left(x_{2}^{3}-x_{1}^{3}\right)} \\
c_{1}&=x_{2}-x_{1}-20 \\
c_{2}&=0.4-\frac{x_{3}}{3.14\,\left(x_{2}^{2}-x_{1}^{2}\right)} \\
c_{3}&=1 \\
&\quad -\frac{2.22\cdot 0.001\,x_{3}\,\left(x_{2}^{3}-x_{1}^{3}\right)}{\left(x_{2}^{2}-x_{1}^{2}\right)^{2}}
\end{aligned}
$$

$$
\begin{aligned}
c_{4}&=\frac{2.66\cdot 0.01\,x_{3}\,x_{4}\,\left(x_{2}^{3}-x_{1}^{3}\right)}{x_{2}^{2}-x_{1}^{2}} \\
&\quad -900 \\
f_{3}&=\sum_{j=1}^{4}[-c_j]_+
\end{aligned}
$$

## RE34

**Vehicle crashworthiness** · 5 variables · 3 objectives

$$
(1, 1, 1, 1, 1)\le z\le (3, 3, 3, 3, 3).
$$

**PS** — Nondominated vehicle crashworthiness designs in the domain above.

**PF** — [1,500 raw reference vectors](../../libmoon/third_party/reproblems/RE34.txt) · `get_problem("RE34").get_pf()`

$$
\begin{aligned}
f_{1}&=1640.2823+2.3573285\,x_{1}+2.3220035\,x_{2}+4.5688768\,x_{3} \\
&\quad +7.7213633\,x_{4}+4.4559504\,x_{5} \\
f_{2}&=6.5856+1.15\,x_{1}-1.0427\,x_{2}+0.9738\,x_{3}+0.8364\,x_{4} \\
&\quad -0.3695\,x_{1}\,x_{4}+0.0861\,x_{1}\,x_{5}+0.3628\,x_{2}\,x_{4} \\
&\quad -0.1106\,x_{1}^{2}-0.3437\,x_{3}^{2}+0.1764\,x_{4}^{2} \\
f_{3}&=-0.0551+0.0181\,x_{1}+0.1024\,x_{2}+0.0421\,x_{3} \\
&\quad -0.0073\,x_{1}\,x_{2}+0.024\,x_{2}\,x_{3}-0.0118\,x_{2}\,x_{4} \\
&\quad -0.0204\,x_{3}\,x_{4}-0.008\,x_{3}\,x_{5}-0.0241\,x_{2}^{2} \\
&\quad +0.0109\,x_{4}^{2}
\end{aligned}
$$

## RE35

**Speed reducer** · 7 variables · 3 objectives

$$
(2.6, 0.7, 17, 7.3, 7.3, 2.9, 5)\le z\le (3.6, 0.8, 28, 8.3, 8.3, 3.9, 5.5).
$$

Round the third variable to an integer tooth count.

**PS** — Nondominated speed reducer designs in the domain above.

**PF** — [1,500 raw reference vectors](../../libmoon/third_party/reproblems/RE35.txt) · `get_problem("RE35").get_pf()`

$$
\begin{aligned}
x_{3}&=\operatorname{round}(z_{3}) \\
f_{1}&=0.7854\,x_{1}\,x_{2}^{2}\,\left(\frac{10\,x_{3}^{2}}{3}+14.933\,x_{3}-43.0934\right) \\
&\quad -1.508\,x_{1}\,\left(x_{6}^{2}+x_{7}^{2}\right) \\
&\quad +7.477\,\left(x_{6}^{3}+x_{7}^{3}\right) \\
&\quad +0.7854\,\left(x_{4}\,x_{6}^{2}+x_{5}\,x_{7}^{2}\right) \\
t_{1}&=\left(\frac{745\,x_{4}}{x_{2}\,x_{3}}\right)^{2}+1.69\cdot 10000000
\end{aligned}
$$

$$
\begin{aligned}
f_{2}&=\frac{\sqrt{t_{1}}}{0.1\,x_{6}^{3}} \\
c_{1}&=-\frac{1}{x_{1}\,x_{2}^{2}\,x_{3}}+\frac{1}{27} \\
c_{2}&=-\frac{1}{x_{1}\,x_{2}^{2}\,x_{3}^{2}}+\frac{1}{397.5} \\
c_{3}&=\frac{-x_{4}^{3}}{x_{2}\,x_{3}\,x_{6}^{4}}+\frac{1}{1.93} \\
c_{4}&=\frac{-x_{5}^{3}}{x_{2}\,x_{3}\,x_{7}^{4}}+\frac{1}{1.93} \\
c_{5}&=-x_{2}\,x_{3}+40
\end{aligned}
$$

$$
\begin{aligned}
c_{6}&=-\frac{x_{1}}{x_{2}}+12 \\
c_{7}&=-5+\frac{x_{1}}{x_{2}} \\
c_{8}&=-1.9+x_{4}-1.5\,x_{6} \\
c_{9}&=-1.9+x_{5}-1.1\,x_{7} \\
c_{10}&=-f_{2}+1300 \\
t_{2}&=\left(\frac{745\,x_{5}}{x_{2}\,x_{3}}\right)^{2}+1.575\cdot 100000000
\end{aligned}
$$

$$
\begin{aligned}
c_{11}&=\frac{-\sqrt{t_{2}}}{0.1\,x_{7}^{3}}+1100 \\
f_{3}&=\sum_{j=1}^{11}[-c_j]_+
\end{aligned}
$$

## RE36

**Gear train** · 4 variables · 3 objectives

$$
(12, 12, 12, 12)\le z\le (60, 60, 60, 60).
$$

Round all four gear tooth counts to integers.

**PS** — Nondominated gear train designs in the domain above.

**PF** — [28 raw reference vectors](../../libmoon/third_party/reproblems/RE36.txt) · `get_problem("RE36").get_pf()`

$$
\begin{aligned}
x_{1}&=\operatorname{round}(z_{1}) \\
x_{2}&=\operatorname{round}(z_{2}) \\
x_{3}&=\operatorname{round}(z_{3}) \\
x_{4}&=\operatorname{round}(z_{4}) \\
f_{1}&=\left|6.931-\frac{x_{3}}{x_{1}}\,\frac{x_{4}}{x_{2}}\right| \\
f_{2}&=\max_{j=1,\ldots,4} x_j
\end{aligned}
$$

$$
\begin{aligned}
c_{1}&=0.5-\frac{f_{1}}{6.931} \\
f_{3}&=\sum_{j=1}^{1}[-c_j]_+
\end{aligned}
$$

## RE37

**Rocket injector** · 4 variables · 3 objectives

$$
(0, 0, 0, 0)\le z\le (1, 1, 1, 1).
$$

**PS** — Nondominated rocket injector designs in the domain above.

**PF** — [1,500 raw reference vectors](../../libmoon/third_party/reproblems/RE37.txt) · `get_problem("RE37").get_pf()`

$$
\begin{aligned}
f_{1}&=0.692+0.477\,x_{1}-0.687\,x_{2}-0.08\,x_{3}-0.065\,x_{4} \\
&\quad -0.167\,x_{1}^{2}-0.0129\,x_{2}\,x_{1}+0.0796\,x_{2}^{2} \\
&\quad -0.0634\,x_{3}\,x_{1}-0.0257\,x_{3}\,x_{2}+0.0877\,x_{3}^{2} \\
&\quad -0.0521\,x_{4}\,x_{1}+0.00156\,x_{4}\,x_{2}+0.00198\,x_{4}\,x_{3} \\
&\quad +0.0184\,x_{4}^{2} \\
f_{2}&=0.153-0.322\,x_{1}+0.396\,x_{2}+0.424\,x_{3}+0.0226\,x_{4} \\
&\quad +0.175\,x_{1}^{2}+0.0185\,x_{2}\,x_{1}-0.0701\,x_{2}^{2} \\
&\quad -0.251\,x_{3}\,x_{1}+0.179\,x_{3}\,x_{2}+0.015\,x_{3}^{2} \\
&\quad +0.0134\,x_{4}\,x_{1}+0.0296\,x_{4}\,x_{2}+0.0752\,x_{4}\,x_{3} \\
&\quad +0.0192\,x_{4}^{2}
\end{aligned}
$$

$$
\begin{aligned}
f_{3}&=0.37-0.205\,x_{1}+0.0307\,x_{2}+0.108\,x_{3}+1.019\,x_{4} \\
&\quad -0.135\,x_{1}^{2}+0.0141\,x_{2}\,x_{1}+0.0998\,x_{2}^{2} \\
&\quad +0.208\,x_{3}\,x_{1}-0.0301\,x_{3}\,x_{2}-0.226\,x_{3}^{2} \\
&\quad +0.353\,x_{4}\,x_{1}-0.0497\,x_{4}\,x_{3}-0.423\,x_{4}^{2} \\
&\quad +0.202\,x_{2}\,x_{1}^{2}-0.281\,x_{3}\,x_{1}^{2} \\
&\quad -0.342\,x_{2}^{2}\,x_{1}-0.245\,x_{2}^{2}\,x_{3} \\
&\quad +0.281\,x_{3}^{2}\,x_{2}-0.184\,x_{4}^{2}\,x_{1} \\
&\quad -0.281\,x_{2}\,x_{1}\,x_{3}
\end{aligned}
$$

## RE41

**Car side impact** · 7 variables · 4 objectives

$$
(0.5, 0.45, 0.5, 0.5, 0.875, 0.4, 0.4)\le z\le (1.5, 1.35, 1.5, 1.5, 2.625, 1.2, 1.2).
$$

**PS** — Nondominated car side impact designs in the domain above.

**PF** — [2,000 raw reference vectors](../../libmoon/third_party/reproblems/RE41.txt) · `get_problem("RE41").get_pf()`

$$
\begin{aligned}
f_{1}&=1.98+4.9\,x_{1}+6.67\,x_{2}+6.98\,x_{3}+4.01\,x_{4}+1.78\,x_{5} \\
&\quad +0.00001\,x_{6}+2.73\,x_{7} \\
f_{2}&=4.72-0.5\,x_{4}-0.19\,x_{2}\,x_{3} \\
\mathrm{Vmbp}&=10.58-0.674\,x_{1}\,x_{2}-0.67275\,x_{2} \\
\mathrm{Vfd}&=16.45-0.489\,x_{3}\,x_{7}-0.843\,x_{5}\,x_{6} \\
f_{3}&=0.5\,\left(\mathrm{Vmbp}+\mathrm{Vfd}\right)
\end{aligned}
$$

$$
\begin{aligned}
c_{1}&=1-1.16+0.3717\,x_{2}\,x_{4}+0.0092928\,x_{3} \\
c_{2}&=0.32-0.261+0.0159\,x_{1}\,x_{2}+0.06486\,x_{1}+0.019\,x_{2}\,x_{7} \\
&\quad -0.0144\,x_{3}\,x_{5}-0.0154464\,x_{6} \\
c_{3}&=0.32-0.214-0.00817\,x_{5}+0.045195\,x_{1}+0.0135168\,x_{1} \\
&\quad -0.03099\,x_{2}\,x_{6}+0.018\,x_{2}\,x_{7}-0.007176\,x_{3} \\
&\quad -0.023232\,x_{3}+0.00364\,x_{5}\,x_{6}+0.018\,x_{2}^{2}
\end{aligned}
$$

$$
\begin{aligned}
c_{4}&=0.32-0.74+0.61\,x_{2}+0.031296\,x_{3}+0.031872\,x_{7} \\
&\quad -0.227\,x_{2}^{2} \\
c_{5}&=32-28.98-3.818\,x_{3}+4.2\,x_{1}\,x_{2}-1.27296\,x_{6}+2.68065\,x_{7} \\
c_{6}&=32-33.86-2.95\,x_{3}+5.057\,x_{1}\,x_{2}+3.795\,x_{2}+3.4431\,x_{7} \\
&\quad -1.45728 \\
c_{7}&=32-46.36+9.9\,x_{2}+4.4505\,x_{1}
\end{aligned}
$$

$$
\begin{aligned}
c_{8}&=4-f_{2} \\
c_{9}&=9.9-\mathrm{Vmbp} \\
c_{10}&=15.7-\mathrm{Vfd} \\
f_{4}&=\sum_{j=1}^{10}[-c_j]_+
\end{aligned}
$$

## RE42

**Marine vessel** · 6 variables · 4 objectives

$$
(150, 20, 13, 10, 14, 0.63)\le z\le (274.32, 32.31, 25, 11.71, 18, 0.75).
$$

**PS** — Nondominated marine vessel designs in the domain above.

**PF** — [1,999 raw reference vectors](../../libmoon/third_party/reproblems/RE42.txt) · `get_problem("RE42").get_pf()`

$$
\begin{aligned}
\mathrm{displacement}&=1.025\,x_{1}\,x_{2}\,x_{4}\,x_{6} \\
V&=0.5144\,x_{5} \\
g&=9.8065 \\
\mathrm{Fn}&=\frac{V}{\left(g\,x_{1}\right)^{0.5}} \\
a&=4977.06\,x_{6}^{2}-8105.61\,x_{6}+4456.51 \\
b&=-10847.2\,x_{6}^{2}+12817\,x_{6}-6960.32
\end{aligned}
$$

$$
\begin{aligned}
\mathrm{power}&=\frac{\mathrm{displacement}^{\frac{2}{3}}\,x_{5}^{3}}{a+b\,\mathrm{Fn}} \\
\mathrm{outfit\,weight}&=1\,x_{1}^{0.8}\,x_{2}^{0.6}\,x_{3}^{0.3}\,x_{6}^{0.1} \\
\mathrm{steel\,weight}&=0.034\,x_{1}^{1.7}\,x_{2}^{0.7}\,x_{3}^{0.4}\,x_{6}^{0.5} \\
\mathrm{machinery\,weight}&=0.17\,\mathrm{power}^{0.9} \\
\mathrm{light\,ship\,weight}&=\mathrm{steel\,weight}+\mathrm{outfit\,weight} \\
&\quad +\mathrm{machinery\,weight}
\end{aligned}
$$

$$
\begin{aligned}
\mathrm{ship\,cost}&=1.3\,\left(2000\,\mathrm{steel\,weight}^{0.85}+3500\,\mathrm{outfit\,weight}+2400\,\mathrm{power}^{0.8}\right) \\
\mathrm{capital\,costs}&=0.2\,\mathrm{ship\,cost} \\
\mathrm{DWT}&=\mathrm{displacement}-\mathrm{light\,ship\,weight} \\
\mathrm{running\,costs}&=40000\,\mathrm{DWT}^{0.3} \\
\mathrm{round\,trip\,miles}&=5000 \\
\mathrm{sea\,days}&=\frac{\mathrm{round\,trip\,miles}}{24}\,x_{5}
\end{aligned}
$$

$$
\begin{aligned}
\mathrm{handling\,rate}&=8000 \\
\mathrm{daily\,consumption}&=\frac{0.19\,\mathrm{power}\cdot 24}{1000}+0.2 \\
\mathrm{fuel\,price}&=100 \\
\mathrm{fuel\,cost}&=1.05\,\mathrm{daily\,consumption}\,\mathrm{sea\,days}\,\mathrm{fuel\,price} \\
\mathrm{port\,cost}&=6.3\,\mathrm{DWT}^{0.8} \\
\mathrm{fuel\,carried}&=\mathrm{daily\,consumption}\,\left(\mathrm{sea\,days}+5\right)
\end{aligned}
$$

$$
\begin{aligned}
\mathrm{miscellaneous\,DWT}&=2\,\mathrm{DWT}^{0.5} \\
\mathrm{cargo\,DWT}&=\mathrm{DWT}-\mathrm{fuel\,carried}-\mathrm{miscellaneous\,DWT} \\
\mathrm{port\,days}&=2\,\left(\frac{\mathrm{cargo\,DWT}}{\mathrm{handling\,rate}}+0.5\right) \\
\mathrm{RTPA}&=\frac{350}{\mathrm{sea\,days}+\mathrm{port\,days}} \\
\mathrm{voyage\,costs}&=\left(\mathrm{fuel\,cost}+\mathrm{port\,cost}\right)\,\mathrm{RTPA} \\
\mathrm{annual\,costs}&=\mathrm{capital\,costs}+\mathrm{running\,costs} \\
&\quad +\mathrm{voyage\,costs}
\end{aligned}
$$

$$
\begin{aligned}
\mathrm{annual\,cargo}&=\mathrm{cargo\,DWT}\,\mathrm{RTPA} \\
f_{1}&=\frac{\mathrm{annual\,costs}}{\mathrm{annual\,cargo}} \\
f_{2}&=\mathrm{light\,ship\,weight} \\
f_{3}&=-\mathrm{annual\,cargo} \\
c_{1}&=\frac{x_{1}}{x_{2}}-6 \\
c_{2}&=-\frac{x_{1}}{x_{3}}+15
\end{aligned}
$$

$$
\begin{aligned}
c_{3}&=-\frac{x_{1}}{x_{4}}+19 \\
c_{4}&=0.45\,\mathrm{DWT}^{0.31}-x_{4} \\
c_{5}&=0.7\,x_{3}+0.7-x_{4} \\
c_{6}&=500000-\mathrm{DWT} \\
c_{7}&=\mathrm{DWT}-3000 \\
c_{8}&=0.32-\mathrm{Fn}
\end{aligned}
$$

$$
\begin{aligned}
\mathrm{KB}&=0.53\,x_{4} \\
\mathrm{BMT}&=\frac{\left(0.085\,x_{6}-0.002\right)\,x_{2}^{2}}{x_{4}\,x_{6}} \\
\mathrm{KG}&=1+0.52\,x_{3} \\
c_{9}&=\mathrm{KB}+\mathrm{BMT}-\mathrm{KG}-0.07\,x_{2} \\
f_{4}&=\sum_{j=1}^{9}[-c_j]_+
\end{aligned}
$$

## RE61

**Water resources** · 3 variables · 6 objectives

$$
(0.01, 0.01, 0.01)\le z\le (0.45, 0.1, 0.1).
$$

**PS** — Nondominated water resources designs in the domain above.

**PF** — [2,999 raw reference vectors](../../libmoon/third_party/reproblems/RE61.txt) · `get_problem("RE61").get_pf()`

$$
\begin{aligned}
f_{1}&=106780.37\,\left(z_{2}+z_{3}\right)+61704.67 \\
f_{2}&=3000\,z_{1} \\
f_{3}&=\frac{305700\cdot 2289\,z_{2}}{\left(0.06\cdot 2289\right)^{0.65}} \\
f_{4}&=250\cdot 2289\,\exp\!\left(-39.75\,z_{2}+9.9\,z_{3}+2.74\right) \\
f_{5}&=25\,\left(\frac{1.39}{z_{1}\,z_{2}}+4940\,z_{3}-80\right) \\
c_{1}&=1-\frac{0.00139}{z_{1}\,z_{2}}-4.94\,z_{3}+0.08
\end{aligned}
$$

$$
\begin{aligned}
c_{2}&=1-\frac{0.000306}{z_{1}\,z_{2}}-1.082\,z_{3}+0.0986 \\
c_{3}&=50000-\frac{12.307}{z_{1}\,z_{2}}-49408.24\,z_{3}-4051.02 \\
c_{4}&=16000-\frac{2.098}{z_{1}\,z_{2}}-8046.33\,z_{3}+696.71 \\
c_{5}&=10000-\frac{2.138}{z_{1}\,z_{2}}-7883.39\,z_{3}+705.04 \\
c_{6}&=2000-0.417\,z_{1}\,z_{2}-1721.26\,z_{3}+136.54 \\
c_{7}&=550-\frac{0.164}{z_{1}\,z_{2}}-631.13\,z_{3}+54.48
\end{aligned}
$$

$$
\begin{aligned}
f_{6}&=\sum_{j=1}^{7}[-c_j]_+
\end{aligned}
$$

## RE91

**Stochastic car side impact** · 7 variables · 9 objectives

$$
(0.5, 0.45, 0.5, 0.5, 0.875, 0.4, 0.4)\le z\le (1.5, 1.35, 1.5, 1.5, 2.625, 1.2, 1.2).
$$

Each design uses four independent standard normal draws $\xi_1,\ldots,\xi_4$. The default `seed=0` replays the sequence for each batch. Use `seed=None` for fresh draws.

**PS** — Nondominated stochastic car side impact designs in the domain above. Their ranking depends on the noise realization.

**PF** — [4,500 raw reference vectors](../../libmoon/third_party/reproblems/RE91.txt) · `get_problem("RE91").get_pf()`

$$
\begin{aligned}
x_{8}&=0.006\,\xi_{1}+0.345 \\
x_{9}&=0.006\,\xi_{2}+0.192 \\
x_{10}&=10\,\xi_{3}+0 \\
x_{11}&=10\,\xi_{4}+0 \\
f_{1}&=1.98+4.9\,x_{1}+6.67\,x_{2}+6.98\,x_{3}+4.01\,x_{4}+1.75\,x_{5} \\
&\quad +0.00001\,x_{6}+2.73\,x_{7}
\end{aligned}
$$

$$
\begin{aligned}
a_{2}&=1.16-0.3717\,x_{2}\,x_{4}-0.00931\,x_{2}\,x_{10}-0.484\,x_{3}\,x_{9} \\
&\quad +0.01343\,x_{6}\,x_{10} \\
f_{2}&=\left[a_{2}/1\right]_+ \\
a_{3}&=0.261-0.0159\,x_{1}\,x_{2}-0.188\,x_{1}\,x_{8}-0.019\,x_{2}\,x_{7} \\
&\quad +0.0144\,x_{3}\,x_{5}+0.87570001\,x_{5}\,x_{10}+0.08045\,x_{6}\,x_{9} \\
&\quad +0.00139\,x_{8}\,x_{11}+0.00001575\,x_{10}\,x_{11} \\
f_{3}&=\left[a_{3}/0.32\right]_+
\end{aligned}
$$

$$
\begin{aligned}
a_{4}&=0.214+0.00817\,x_{5}-0.131\,x_{1}\,x_{8}-0.0704\,x_{1}\,x_{9} \\
&\quad +0.03099\,x_{2}\,x_{6}-0.018\,x_{2}\,x_{7}+0.0208\,x_{3}\,x_{8} \\
&\quad +0.121\,x_{3}\,x_{9}-0.00364\,x_{5}\,x_{6}+0.0007715\,x_{5}\,x_{10} \\
&\quad -0.0005354\,x_{6}\,x_{10}+0.00121\,x_{8}\,x_{11} \\
&\quad +0.00184\,x_{9}\,x_{10}-0.018\,x_{2}^{2} \\
f_{4}&=\left[a_{4}/0.32\right]_+
\end{aligned}
$$

$$
\begin{aligned}
a_{5}&=0.74-0.61\,x_{2}-0.163\,x_{3}\,x_{8}+0.001232\,x_{3}\,x_{10} \\
&\quad -0.166\,x_{7}\,x_{9}+0.227\,x_{2}^{2} \\
f_{5}&=\left[a_{5}/0.32\right]_+ \\
a_6&=28.98+3.818\,x_{3}-4.2\,x_{1}\,x_{2}+0.0207\,x_{5}\,x_{10} \\
&\quad +6.63\,x_{6}\,x_{9}-7.77\,x_{7}\,x_{8}+0.32\,x_{9}\,x_{10}+33.86 \\
&\quad +2.95\,x_{3}+0.1792\,x_{10}-5.057\,x_{1}\,x_{2}-11\,x_{2}\,x_{8} \\
&\quad -0.0215\,x_{5}\,x_{10}-9.98\,x_{7}\,x_{8}+22\,x_{8}\,x_{9}+46.36 \\
&\quad -9.9\,x_{2}-12.9\,x_{1}\,x_{8}+0.1107\,x_{3}\,x_{10} \\
u&=a_6/3
\end{aligned}
$$

$$
\begin{aligned}
f_{6}&=\left[\frac{u}{32}\right]_+ \\
a_{7}&=4.72-0.5\,x_{4}-0.19\,x_{2}\,x_{3}-0.0122\,x_{4}\,x_{10} \\
&\quad +0.009325\,x_{6}\,x_{10}+0.000191\,x_{11}^{2} \\
f_{7}&=\left[a_{7}/4\right]_+ \\
a_{8}&=10.58-0.674\,x_{1}\,x_{2}-1.95\,x_{2}\,x_{8}+0.02054\,x_{3}\,x_{10} \\
&\quad -0.0198\,x_{4}\,x_{10}+0.028\,x_{6}\,x_{10} \\
f_{8}&=\left[a_{8}/9.9\right]_+
\end{aligned}
$$

$$
\begin{aligned}
a_{9}&=16.45-0.489\,x_{3}\,x_{7}-0.843\,x_{5}\,x_{6}+0.0432\,x_{9}\,x_{10} \\
&\quad -0.0556\,x_{9}\,x_{11}-0.000786\,x_{11}^{2} \\
f_{9}&=\left[a_{9}/15.7\right]_+
\end{aligned}
$$
