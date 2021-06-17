## Nico Schlömer
# On the conversion from OSA-UCS to CIEXYZ

```plotly
{
  "data": [{
    "x": [4.0, 4.02, 4.04, 4.06, 4.08, 4.1, 4.12, 4.14, 4.16, 4.18, 4.2, 4.22, 4.24, 4.26, 4.28, 4.3, 4.32, 4.34, 4.36, 4.38, 4.4, 4.42, 4.44, 4.46, 4.48, 4.5, 4.52, 4.54, 4.56, 4.58, 4.6, 4.62, 4.64, 4.66, 4.68, 4.7, 4.72, 4.74, 4.76, 4.78, 4.8, 4.82, 4.84, 4.86, 4.88, 4.9, 4.92, 4.94, 4.96, 4.98, 5.0, 5.02, 5.04, 5.06, 5.08, 5.1, 5.12, 5.14, 5.16, 5.18, 5.2, 5.22, 5.24, 5.26, 5.28, 5.3, 5.32, 5.34, 5.36, 5.38, 5.4, 5.42, 5.44, 5.46, 5.48, 5.5, 5.52, 5.54, 5.56, 5.58, 5.6, 5.62, 5.64, 5.66, 5.68, 5.7, 5.72, 5.74, 5.76, 5.78, 5.8, 5.82, 5.84, 5.86, 5.88, 5.9, 5.92, 5.94, 5.96, 5.98, 6.0],
    "y":  [0.785235946109928, 0.735087280230532, 0.687106436386218, 0.641245411020767, 0.59745620057795, 0.555690801501548, 0.515901210235332, 0.478039423223082, 0.442057436908571, 0.407907247735577, 0.375540852147875, 0.344910246589242, 0.315967427503453, 0.288664391334285, 0.262953134525512, 0.238785653520913, 0.216113944764262, 0.194890004699335, 0.175065829769908, 0.156593416419758, 0.13942476109266, 0.123511860232391, 0.108806710282726, 0.0952613076874412, 0.0828276488903126, 0.0714577303351169, 0.0611035484656296, 0.0517170997256262, 0.0432503805588832, 0.0356553874091769, 0.028884116720283, 0.0228885649359772, 0.017620728500036, 0.0130326038562349, 0.00907618744835042, 0.00570347572015815, 0.00286646511543439, 0.000517152077954889, -0.00139246694850414, -0.00291039552016687, -0.00408463719325717, -0.00496319552399913, -0.00559407406861669, -0.0060252763833339, -0.00630480602437471, -0.00648066654796317, -0.00660086151032324, -0.00671339446767894, -0.00686626897625427, -0.00710748859227323, -0.0074850568719598, -0.00804697737153799, -0.00884125364723183, -0.00991588925526531, -0.0113188877518624, -0.013098252693247, -0.0153019876356434, -0.0179780961352754, -0.021174581748367, -0.0249394480311421, -0.029320698539825, -0.0343663368306394, -0.0401243664598096, -0.0466427909835592, -0.0539696139581127, -0.0621528389396935, -0.0712404694845263, -0.0812805091488343, -0.0923209614888424, -0.104409830060774, -0.117595118420853, -0.131924830125303, -0.147446968730349, -0.164209537792216, -0.182260540867126, -0.201647981511303, -0.222419863280971, -0.244624189732356, -0.268308964421681, -0.293522190905168, -0.320311872739043, -0.34872601347953, -0.378812616682854, -0.410619685905235, -0.4441952247029, -0.479587236632074, -0.516843725248979, -0.55601269410984, -0.59714214677088, -0.640280086788325, -0.685474517718396, -0.73277344311732, -0.782224866541318, -0.833876791546617, -0.887777221689438, -0.943974160526009, -1.00251561161255, -1.06344957850529, -1.12682406476044, -1.19268707393425, -1.26108660958291],
    "type": "scatter"
    }]
}
```

> This article revisits Kobayasi's and Yosiki's algorithm for conversion of OSA-UCS into
> XYZ cooordinates. It corrects some mistakes on the involved functions and initial
> guesses and shows that that hundreds of thousands of coordinates can be converted in
> less than a second with full accuracy.

In 1974, [MacAdam]({https://doi.org/10.1364/josa.64.001691) published the definition of the OSA-UCS color space that
tries to adhere particularly well to experimentally measured color distances. It
combines work that had been going on since the late 1940s. One aspect of OSA-UCS is
that, while the conversion from CIEXYZ coordinates into OSA-UCS $`Lgj`$ coordinates is
straightforward, the conversion the other way around is not. In fact, there is no
conversion method that works solely in elementary functions. Apparently, this had not
been a design goal of OSA-UCS although is severely limits the usability of OSA-UCS.

In 2002, [Kobayasi and Yosiki](https://doi.org/10.1117/12.464524) presented an algorithm
for conversion from $`Lgj`$ to $`XYZ`$ coordinates that leverages Newton's method for
solving nonlinear equation systems. Unfortunately, the article remains vague at
important points and also contains false assertions about the nature of the involved
functions.

In 2013, [Cao et al.](https://doi.org/10.1364/josaa.30.001508) compared Kobayasi's and
Yosiki's approach with some other, more complex methods based on artificial neural
networks and found the latter to be superior.

In the present note, the author aims to iron out the inaccuracies in Kobayasi's article
and improves the efficiency of the algorithm.

## The forward conversion

The conversion from CIEXYZ-100 coordinates to OSA-UCS $`Lgj`$ coordinates is defined as
follows:

* Compute $`x`$, $`y`$ coordinates via
  ```math
  x = \frac{X}{X + Y + Z},\quad y = \frac{Y}{X + Y + Z}.
  ```
* Compute $`K`$ and $`Y_0`$ as
  ```math
  \begin{split}
    K &= 4.4934 x^2 + 4.3034 y^2 - 4.276 x y - 1.3744 x - 2.5643 y + 1.8103,\\
    Y_0 &= Y K.
  \end{split}
  ```
* Compute $`L'`$ and $`C`$ as
  ```math
  \begin{split}
  \label{ly0}\tag{1}
  L' &= 5.9 \left(\sqrt[3]{Y_0} - \frac{2}{3} + 0.042 \sqrt[3]{Y_0 - 30}\right),\\
  C &= \frac{L'}{5.9 \left(\sqrt[3]{Y_0} - \frac{2}{3}\right)}.
  \end{split}
  ```
  (Note that $`L'`$ is $`L`$ in [the original
  article]({https://doi.org/10.1364/josa.64.001691).)

* Compute RGB as
  ```math
  \begin{bmatrix}
    R\\
    G\\
    B
  \end{bmatrix}
  =
  M
  \begin{bmatrix}
    X\\
    Y\\
    Z
  \end{bmatrix}
  \quad\text{with}\quad
  M=\begin{bmatrix}
    +0.7990 & 0.4194 & -0.1648\\
    -0.4493 & 1.3265 & +0.0927\\
    -0.1149 & 0.3394 & +0.7170
  \end{bmatrix}.
  ```

* Compute $`a`$, $`b`$ as
  ```math
  \begin{bmatrix}
    a\\
    b
  \end{bmatrix}
  =
  A
  \begin{bmatrix}
    \sqrt[3]{R}\\
    \sqrt[3]{G}\\
    \sqrt[3]{B}
  \end{bmatrix}
  \quad\text{with}\quad
  A = \begin{bmatrix}
    -13.7 & +17.7 & -4\\
    1.7 & +8 & -9.7
  \end{bmatrix}.
  ```

* Compute $`L`$, $`g`$, $`j`$ as
  ```math
  L = \frac{L' - 14.3993}{\sqrt{2}},\quad g = Ca,\quad j = Cb.
  ```

## The backward conversion

This section describes the conversion from the  $`Lgj`$ to the $`XYZ`$ coordinates.

Given $`L`$, we can first compute
```math
L' = L \sqrt{2} + 14.3993.
```
Equation $`\eqref{ly0}`$ gives the nonlinear relationship between $`L'`$ and $`Y_0`$ from
which we will retrieve $`Y_0`$. First set $`t\coloneqq \sqrt[3]{Y_0}`$ and consider
```math
0 = f(t) \coloneqq {\left(\frac{L'}{5.9} + \frac{2}{3} - t\right)}^3 - 0.042^3 (t^3 - 30).
```
$`f`$ is a monotonically decreasing cubic polynomial (see figure \ref{fig:singularity}).

Hence, it has exactly one root that can be found using the classical Cardano formula:

* Expand $`f(t) = at^3 + bt^2 + ct + d`$ with
  ```math
  \begin{split}
    &u = \frac{L'}{5.9} + \frac{2}{3},\quad v = 0.042^3,\\
    &a = -(v + 1),\quad  b = 3u,\quad  c = -3u^2, \quad d = u^3 + 30v.
  \end{split}
  ```

* Compute the depressed form $`\tilde{f}(x)=a(x^3 + px + q)`$:
  ```math
  p = \frac{3ac - b^2}{3a^2},\quad q = \frac{2b^3 - 9abc + 27a^2d}{27a^3}.
  ```

* Compute the root as
  ```math
  t = -\frac{b}{3a} + \sqrt[3]{
    -\frac{q}{2} + \sqrt{{\left(\frac{q}{2}\right)}^2 + {\left(\frac{p}{3}\right)}^3}
  }
  + \sqrt[3]{
    -\frac{q}{2} - \sqrt{{\left(\frac{q}{2}\right)}^2 + {\left(\frac{p}{3}\right)}^3}
  }.
  ```
  Note that the expression in the square root, $`{\left(q/2\right)}^2 +
  {\left(p/3\right)}^3`$ is always positive since, as argued above, $f$ has
  exactly one root.

###### Remark
*Kobayasi and Yosiki find the root of $`f`$ using Newton's method.  A good initial
guess here is $`t = \frac{L'}{5.9} + \frac{2}{3}`$ since the second term in $`f(t)`$,
containing $`0.042^3`$, is comparatively small. Indeed it typically only takes around
10 iterations to converge to machine precision.*

*Cardano's method finds the root at once at the expense of computing one square root
and two cube roots. This approach is found to be about 15 times faster.*


<table>
<tr>
<td>
<pre lang="plotly">
{
  "data": [{
    "x": [4.0, 4.02, 4.04, 4.06],
    "y": [0.785235946109928, 0.735087280230532, 0.687106436386218, 0.641245411020767],
    "type": "scatter"
    }]
}
</pre>
</td>
<td>
<pre lang="chartjs">
b + 1
</pre>
</td>
</tr>
<tr>
<td>
Graph of $<code>f(t)</code>$ \eqref{eq:f} for $<code>L'=25</code>$. Note that the root
is not in the turning point, but close to it. This is because of the small second term
in $<code>f</code>$.
</td>
<td>
Graph of the function $<code>\phi</code>$ for $<code>L</code>$, $<code>g</code>$,
$<code>j</code>$ computed from $<code>X=12</code>$, $<code>Y=67</code>$,
$<code>Z=20</code>$. The singularity is at $<code>w\approx 0.59652046418</code>$.  Note
that the function has three roots only the largest of which is of interest.
</td>
</tr>
</table>


\begin{figure}
  \centering
  \hfill
  \input{f.tex}
  \hfill
  \input{phi.tex}
  \hfill
  \caption{Left:
  Right: Graph of the function $\phi$ for $L$, $g$, $j$ computed from $X=12$, $Y=67$,
  $Z=20$. The singularity is at $w\approx 0.59652046418$.  Note that the function has
  three roots only the largest of which is of interest.}\label{fig:singularity}
\end{figure}

From here, one can compute
```math
  Y_0 = t^3,\quad
  C = \frac{L'}{5.9 \left(t - \frac{2}{3}\right)},\quad
  a = \frac{g}{C},\quad
  b = \frac{j}{C}.
```
With $`a`$ and $`b`$ at hand, it is now possible via equation \eqref{eq:ab} to pin down
$`(\sqrt[3]{R}, \sqrt[3]{G}, \sqrt[3]{B})`$ to only one degree of freedom, $`w`$.
The exact value of $`w`$ will be found by Newton iteration. The function $`\phi(w)`$
of which a root needs to be found is defined as follows.

> Append the matrix $`A`$ \eqref{eq:ab} with a row such that the new $`3\times3`$-matrix
> $`\tilde{A}`$ is nonsingular and solve
> ```math
>   \begin{bmatrix}
>     a\\
>     b\\
>     w
>   \end{bmatrix}
>   =
>   \tilde{A}
>   \begin{bmatrix}
>     \sqrt[3]{R}\\
>     \sqrt[3]{G}\\
>     \sqrt[3]{B}
>   \end{bmatrix}
> ```
> (Kobayasi, for instance, appends $`[1, 0, 0]`$ which corresponds to setting
> $`w=\sqrt[3]{R}`$.) Then compute the tentative $`\tilde{X}`$, $`\tilde{Y}`$, $`\tilde{Z}`$
> via \eqref{eq:m} and further get the corresponding tentative $`\tilde{Y}_0`$
> from \eqref{eq:KY0}. Then $`\phi(w) = \tilde{Y}_0(w) - Y_0`$.

If the difference between $`\tilde{Y}_0(w)`$ and $`Y_0`$ from \eqref{eq:gather} is 0,
the correct $`w`$ has been found.  Kobayasi states the function $`\phi`$ is "monotone
increasing, convex downward, and smooth". Unfortunately, none of this is true (see
figure \ref{fig:singularity}). In fact, the function has a singularity at $`w`$ chosen
such that the computed tentative $`\tilde{X}`$, $`\tilde{Y}`$, $`\tilde{Z}`$ sum up to 0
while the individual values of $`|\tilde{X}|, |\tilde{Y}|, |\tilde{Z}| > 0`$. This
happens if the tentative $`[R, G, B]`$ is orthogonal on $`[1,1,1] M^{-1}`$.

Fortunately, it seems that the function is indeed convex to the right of the
singularity.  Newton's method will hence find the correct (largest) root if the initial
guess $`w_0`$ is chosen larger than the root. Since $`w`$ corresponds to
$`\sqrt[3]{R}`$, it is reasonable to chose $`w_0`$ to be the maximum possible value that
$`\sqrt[3]{R}`$ can take, namely that corresponding to $`X=Y=100`$, $`Z=0`$
(see \eqref{eq:m}), $`w_0=\sqrt[3]{79.9 + 41.94}\approx 4.9575`$.

> [Cao et al.](https://doi.org/10.1364/josaa.30.001508) found that the conversion to from $`Lgj`$ to $`XYZ`$ takes so
> long that alternative methods need to be researched. They even find that the Newton
> iterations sometimes do not converge, or find the correct result only to a few digits
> of accuracy.  The author cannot confirm these observations. The computation of
> hundreds of thousands of coordinates at once merely takes a second of computation time
> on a recent computer (figure \ref{fig:speed}).
>
> To achieve this speed, it is important to vectorize all computation, i.e., not to
> perform the conversion for each $`Lgj`$-tuple individually one after another, but to
> perform all steps on the array. This also means to perform the Newton iteration on all
> tuples until the last one of them has converged successfully, even if some already
> converge in the first step. The redundant work inflicted by this approach is far
> outweighed by the advantages of vectorization.
>
> All code is published as open-source in [colorio](https://github.com/nschloe/colorio/).

\begin{figure}
  \centering
  \hfill
  \input{speed-absolute.tex}
  \hfill
  \input{speed-relative.tex}
  \hfill
  \caption{Computation speed for arrays of $Lgj$ values measured with
  colorio \cite{colorio}. Left: Comparison with CIELAB and CIECAM02.
  The conversion of several hundred thousand $Lgj$ values takes about 1 second. Right:
  Computation speed relative to the evaluation of the cubic root. For large arrays, the
  conversion to $XYZ$ is about as costly as the evaluation of 35 cubic roots.}\label{fig:speed}
\end{figure}