## Nico Schlömer
# On the conversion from OSA-UCS to CIEXYZ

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
<pre lang="chartjs">
{
   "config":{
      "type":"scatter",
      "data":{
         "datasets":[
            {
               "label":"Test",
               "data":[
                  {
                     "x":4,
                     "y":0.785235946109928
                  },
                  {
                     "x":4.02,
                     "y":0.735087280230532
                  },
                  {
                     "x":4.04,
                     "y":0.687106436386218
                  },
                  {
                     "x":4.06,
                     "y":0.641245411020767
                  },
                  {
                     "x":4.08,
                     "y":0.59745620057795
                  },
                  {
                     "x":4.1,
                     "y":0.555690801501548
                  },
                  {
                     "x":4.12,
                     "y":0.515901210235332
                  },
                  {
                     "x":4.14,
                     "y":0.478039423223082
                  },
                  {
                     "x":4.16,
                     "y":0.442057436908571
                  },
                  {
                     "x":4.18,
                     "y":0.407907247735577
                  },
                  {
                     "x":4.2,
                     "y":0.375540852147875
                  },
                  {
                     "x":4.22,
                     "y":0.344910246589242
                  },
                  {
                     "x":4.24,
                     "y":0.315967427503453
                  },
                  {
                     "x":4.26,
                     "y":0.288664391334285
                  },
                  {
                     "x":4.28,
                     "y":0.262953134525512
                  },
                  {
                     "x":4.3,
                     "y":0.238785653520913
                  },
                  {
                     "x":4.32,
                     "y":0.216113944764262
                  },
                  {
                     "x":4.34,
                     "y":0.194890004699335
                  },
                  {
                     "x":4.36,
                     "y":0.175065829769908
                  },
                  {
                     "x":4.38,
                     "y":0.156593416419758
                  },
                  {
                     "x":4.4,
                     "y":0.13942476109266
                  },
                  {
                     "x":4.42,
                     "y":0.123511860232391
                  },
                  {
                     "x":4.44,
                     "y":0.108806710282726
                  },
                  {
                     "x":4.46,
                     "y":0.0952613076874412
                  },
                  {
                     "x":4.48,
                     "y":0.0828276488903126
                  },
                  {
                     "x":4.5,
                     "y":0.0714577303351169
                  },
                  {
                     "x":4.52,
                     "y":0.0611035484656296
                  },
                  {
                     "x":4.54,
                     "y":0.0517170997256262
                  },
                  {
                     "x":4.56,
                     "y":0.0432503805588832
                  },
                  {
                     "x":4.58,
                     "y":0.0356553874091769
                  },
                  {
                     "x":4.6,
                     "y":0.028884116720283
                  },
                  {
                     "x":4.62,
                     "y":0.0228885649359772
                  },
                  {
                     "x":4.64,
                     "y":0.017620728500036
                  },
                  {
                     "x":4.66,
                     "y":0.0130326038562349
                  },
                  {
                     "x":4.68,
                     "y":0.00907618744835042
                  },
                  {
                     "x":4.7,
                     "y":0.00570347572015815
                  },
                  {
                     "x":4.72,
                     "y":0.00286646511543439
                  },
                  {
                     "x":4.74,
                     "y":0.000517152077954889
                  },
                  {
                     "x":4.76,
                     "y":-0.00139246694850414
                  },
                  {
                     "x":4.78,
                     "y":-0.00291039552016687
                  },
                  {
                     "x":4.8,
                     "y":-0.00408463719325717
                  },
                  {
                     "x":4.82,
                     "y":-0.00496319552399913
                  },
                  {
                     "x":4.84,
                     "y":-0.00559407406861669
                  },
                  {
                     "x":4.86,
                     "y":-0.0060252763833339
                  },
                  {
                     "x":4.88,
                     "y":-0.00630480602437471
                  },
                  {
                     "x":4.9,
                     "y":-0.00648066654796317
                  },
                  {
                     "x":4.92,
                     "y":-0.00660086151032324
                  },
                  {
                     "x":4.94,
                     "y":-0.00671339446767894
                  },
                  {
                     "x":4.96,
                     "y":-0.00686626897625427
                  },
                  {
                     "x":4.98,
                     "y":-0.00710748859227323
                  },
                  {
                     "x":5,
                     "y":-0.0074850568719598
                  },
                  {
                     "x":5.02,
                     "y":-0.00804697737153799
                  },
                  {
                     "x":5.04,
                     "y":-0.00884125364723183
                  },
                  {
                     "x":5.06,
                     "y":-0.00991588925526531
                  },
                  {
                     "x":5.08,
                     "y":-0.0113188877518624
                  },
                  {
                     "x":5.1,
                     "y":-0.013098252693247
                  },
                  {
                     "x":5.12,
                     "y":-0.0153019876356434
                  },
                  {
                     "x":5.14,
                     "y":-0.0179780961352754
                  },
                  {
                     "x":5.16,
                     "y":-0.021174581748367
                  },
                  {
                     "x":5.18,
                     "y":-0.0249394480311421
                  },
                  {
                     "x":5.2,
                     "y":-0.029320698539825
                  },
                  {
                     "x":5.22,
                     "y":-0.0343663368306394
                  },
                  {
                     "x":5.24,
                     "y":-0.0401243664598096
                  },
                  {
                     "x":5.26,
                     "y":-0.0466427909835592
                  },
                  {
                     "x":5.28,
                     "y":-0.0539696139581127
                  },
                  {
                     "x":5.3,
                     "y":-0.0621528389396935
                  },
                  {
                     "x":5.32,
                     "y":-0.0712404694845263
                  },
                  {
                     "x":5.34,
                     "y":-0.0812805091488343
                  },
                  {
                     "x":5.36,
                     "y":-0.0923209614888424
                  },
                  {
                     "x":5.38,
                     "y":-0.104409830060774
                  },
                  {
                     "x":5.4,
                     "y":-0.117595118420853
                  },
                  {
                     "x":5.42,
                     "y":-0.131924830125303
                  },
                  {
                     "x":5.44,
                     "y":-0.147446968730349
                  },
                  {
                     "x":5.46,
                     "y":-0.164209537792216
                  },
                  {
                     "x":5.48,
                     "y":-0.182260540867126
                  },
                  {
                     "x":5.5,
                     "y":-0.201647981511303
                  },
                  {
                     "x":5.52,
                     "y":-0.222419863280971
                  },
                  {
                     "x":5.54,
                     "y":-0.244624189732356
                  },
                  {
                     "x":5.56,
                     "y":-0.268308964421681
                  },
                  {
                     "x":5.58,
                     "y":-0.293522190905168
                  },
                  {
                     "x":5.6,
                     "y":-0.320311872739043
                  },
                  {
                     "x":5.62,
                     "y":-0.34872601347953
                  },
                  {
                     "x":5.64,
                     "y":-0.378812616682854
                  },
                  {
                     "x":5.66,
                     "y":-0.410619685905235
                  },
                  {
                     "x":5.68,
                     "y":-0.4441952247029
                  },
                  {
                     "x":5.7,
                     "y":-0.479587236632074
                  },
                  {
                     "x":5.72,
                     "y":-0.516843725248979
                  },
                  {
                     "x":5.74,
                     "y":-0.55601269410984
                  },
                  {
                     "x":5.76,
                     "y":-0.59714214677088
                  },
                  {
                     "x":5.78,
                     "y":-0.640280086788325
                  },
                  {
                     "x":5.8,
                     "y":-0.685474517718396
                  },
                  {
                     "x":5.82,
                     "y":-0.73277344311732
                  },
                  {
                     "x":5.84,
                     "y":-0.782224866541318
                  },
                  {
                     "x":5.86,
                     "y":-0.833876791546617
                  },
                  {
                     "x":5.88,
                     "y":-0.887777221689438
                  },
                  {
                     "x":5.9,
                     "y":-0.943974160526009
                  },
                  {
                     "x":5.92,
                     "y":-1.00251561161255
                  },
                  {
                     "x":5.94,
                     "y":-1.06344957850529
                  },
                  {
                     "x":5.96,
                     "y":-1.12682406476044
                  },
                  {
                     "x":5.98,
                     "y":-1.19268707393425
                  },
                  {
                     "x":6,
                     "y":-1.26108660958291
                  }
               ]
            }
         ]
      }
   }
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