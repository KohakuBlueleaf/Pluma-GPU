# The BOLT formulation

The mathematics of BOLT in one place. TeX in `\( \)` and `\[ \]`.
Every equation has a name in bold; the articles refer to an equation by that name.
Status marks: **[exact]** (proved here under the stated assumptions), **[derivation]** (a complete argument; where an experiment checked it, the line says so), **[checked]** (a program of the research behind the articles, on a toy room; the check is named), **[argument, not a proof]**.
Statements are numbered in the order they were introduced, so Proposition 5 stands in 6.4 before Proposition 4 of section 7.
The method was first written up as a research page; a reference of the form "old 2.2" points to a section of that page and marks where a symbol, a scheme or a measurement first appeared. That page is not part of this repository.
The contract document (`contract.md`) holds the cell-contract study whose checks are quoted in sections 4, 6.3, 6.4 and 7.

## 0. Conventions and symbols

Colour channels are independent and never mix.
Light is written as **fields** (radiance as a function on rays) so that the reformulation is exact; the old page's vectors \(x,y,z,a\) are the **flux** forms, the bin integrals of these fields.
Flux form and radiance form differ by the diagonal similarity \(D_\nu=\mathrm{diag}(A_i\mu_k)\) (\(x=D_\nu L_{\cdot}\), old 2.2); non-negativity, column sums and spectra are the same in both.
\(\langle u,g\rangle_\nu=\int u\,g\,d\nu\); \(A^{\ast}\) is the \(\nu\)-adjoint of \(A\); \(\mathbf1\) is the constant function one.

**0.1 Old-page symbols used (symbol, meaning, where the old page defines it).**

| symbol | meaning | old |
|---|---|---|
| \(L,\ L_e,\ \mathcal K\) | radiance; emitted radiance; transport operator (\(L=L_e+\mathcal KL\)); written \(K\) below | 1.2 |
| \(c\) | a cell | 1.3, 2.3 |
| \(f\) | a face of a cell (as an index of \(x,y\)) | 2.2 |
| \(i,\ A_i,\ P_f,\ P_c\) | position bin on a face; its area; number of position bins of a face / of a cell | 2.2 |
| \(k,\ D,\ \Omega_k,\ \mu_k\) | direction bin; \(D=64\); its solid angle; its projected solid angle \(\int_{\Omega_k}\cos\theta\,d\omega\) | 2.2 |
| \(x,\ y\) | light on faces entering / leaving a cell (flux per (face, position bin, direction bin)) | 2.2 |
| \(p,\ \sigma,\ a,\ z\) | patch; its side; light arriving at / leaving a patch side | 2.2 |
| \(L_{i,k}=x_{f,i,k}/(A_i\mu_k)\) | mean radiance of a face entry | 2.2 |
| \(s,\ d,\ \tau_{ds}\) | source / destination entry; fraction of the flux of \(s\) whose first event is \(d\) | 2.2 |
| \(S_z,\ S_x,\ E_z,\ E_x\) | the four geometry blocks of a cell's table: \(z\to a,\ x\to a,\ z\to y,\ x\to y\) | 2.2 |
| \(B,\ B^{\mathrm{rad}},\ \rho\) | material matrix (flux form, radiance form); albedo | 2.2, 2.5.3 |
| \(M_c,\ s_c\) | the cell map \(y_c=M_cx_c+s_c\) and its source term | 2.2 |
| \(H\) | hand-over \(x=Hy\) | 2.8 |
| \(Q\) | direction-bin resampling at a rotated face | 2.12.1 |
| \(e,\ b\) | lamp light placed on patches (direct light reflected once); right-hand side of the solve | 2.9, 2.10 |
| \(v=[z;x],\ T,\ v^{\ast}\) | whole state; one round \(v'=Tv+b\); solved state | 2.9 |
| \(h_n,\ r_n,\ \lambda_1\) | relative change in round \(n\); its contraction estimate; largest absolute eigenvalue of \(T\) | 2.9 |
| \(E_{\mathrm{dir}},\ E_{\mathrm{ind}},\ L(p),\ L_{\mathrm{pix}}\) | direct / indirect irradiance; radiance of a point; pixel value | 2.10, 2.11 |
| \(W,\ S,\ S_{\mathrm{dir}},\ D_{\mathrm{land}}\) | read-out weights; solved light \([x\vert y\vert z]\); binned first bounce; exact direct light at landing points | 2.11.5 |
| \(t,\ \beta\) | flux fraction still carried by a view ray or particle; a branch | 2.10, 2.11.1 |
| \(\delta,\ G,\ \gamma_\ell\) | line spacing; pair matrix of the empty cell; line weight | 2.4, 2.7 |
| \(\Theta,\ \Delta\) | rigid rotation, translation | 2.12.1 |

**0.2 New symbols (the old page has none for these).**
- \(f_{\mathrm r}(q;l,v)\): the BSDF (the old page writes \(f\), which clashes with its face index).
- \(\mathrm{hit}(q,\omega)\), \(\mathrm{hit}_c\), \(\mathrm{exit}_c\): first surface point met by a ray; first surface point of cell \(c\) met; point where the ray leaves \(C_c\).
- \(C_c\): the region of cell \(c\); \(\Sigma_c\): the surface points owned by \(c\) (\(\Sigma\): the set of all surfaces, section 1).
- \(\Gamma_c=\partial C_c\); \(\Gamma_c^{\mathrm{in}},\Gamma_c^{\mathrm{out}}\): rays through the boundary into / out of \(c\); \(\Gamma=\bigcup_c\Gamma_c\).
- \(\nu\): flux measure \(\vert\omega\cdot n_f\vert\,d\omega\,dA\) on interface rays (the old \(\cos\theta\,d\omega\,dA\)).
- \(K_c:=BS_z\): the cell's own transport operator (surface to surface inside \(c\)).
- \(M:=\bigoplus_cM_c\), \(s:=(s_c)_c\), \(\mathcal A:=MH\): stacked quantities.
- \(\psi_j\): sensor response of pixel \(j\).
- \(\bar x=(x_0,\dots,x_m)\): a path; \(\varsigma(\bar x)\): number of smoothing vertices; \(\Lambda_0,\Lambda_1,\Lambda_2,\Lambda_{\ge3}\): pixel contributions of the path classes (6.4).
- \(P_h\): bin-averaging projection; \(w=(z,a,y,x)\), \(\mathcal Q\): the extended state and its one-step operator (6.1).
- \(n_0,\kappa\): contraction constants; \(N_\Gamma\): bound on face crossings of a segment.
- \(p,\alpha\): sampling density and survival probability of the random walk (7); \(\hat L\): a one-sample estimator.
- \(k_c(r'\leftarrow r)\): the kernel of \(M_c\) on pairs of boundary rays; \(F_c:=P_hM_cP_h\): the field form of a cell (4).
- \(\varsigma,\sigma\): the mark of a ray, the number of smoothing events so far and of sharp events since the last smoothing event (6.4); \(M_c^{S},M_c^{R}\): the part of the cell's operator with no smoothing event and with at least one; \(y^0,u\): the light carried by rays and by the field (CARRY).

## 1. The rendering equation, the pixel, the Neumann series

Scene: a finite set \(\Sigma\) of piecewise smooth surfaces in vacuum.
Emitters are the points of \(\Sigma\) with \(L_e\ge0\); \(f_{\mathrm r}\ge0\) is the BSDF (\(l\): direction the light comes from, \(v\): direction it leaves); \(H_q\) is the hemisphere of \(q\) on which light arrives.
\(\mathrm{hit}(q,l)\) is the first point of \(\Sigma\) met by the ray from \(q\) in direction \(l\) (\(\infty\) if none; \(L(\infty,\cdot)=0\); background light is an emitter).

**(RE)** \[ L(q,v)=L_e(q,v)+\int_{H_q}f_{\mathrm r}(q;l,v)\,L\bigl(\mathrm{hit}(q,l),-l\bigr)\cos\theta_l\,dl \]

Radiance is constant on a segment in vacuum, so \(L(\mathrm{hit}(q,l),-l)\) is the radiance arriving at \(q\) from \(l\).
Define \(K\) by the integral: **(RE-OP)** \(L=L_e+KL\) (old 1.2).

**(A1) passive, reciprocal.** \(\int f_{\mathrm r}\cos\theta_l\,dl\le1\) and \(\int f_{\mathrm r}\cos\theta_v\,dv\le1\), equivalent under reciprocity \(f_{\mathrm r}(q;l,v)=f_{\mathrm r}(q;v,l)\).
The second is the old column sum \(\sum_{k'}B_{k'k}=\rho\le1\).
Refractive interiors are handled with basic radiance \(L/n^2\); the old page ignores this because entering and leaving cancel.

**(A2) the series converges.** There are \(n_0\) and \(\kappa<1\) with \(\Vert K^{n_0}\Vert_{\infty}\le\kappa\) (albedos below one, or light escapes).
Equivalently, by positivity, \(\Vert(K^{\ast})^{n_0}\Vert_{L^1(\nu)}\le\kappa\).

**(NS)** \[ L=\sum_{m\ge0}K^mL_e \]

\(K^mL_e\) is the light that has scattered exactly \(m\) times.
Over paths with emitter vertex \(x_0\), scattering vertices \(x_1,\dots,x_m\), and \(x_{m+1}\equiv\) the leaving direction \(v\):

**(PATH)** \[ (K^mL_e)(x_m,v)=\int_{\Sigma^m}L_e(x_0\!\to\!x_1)\prod_{i=1}^{m}f_{\mathrm r}(x_i;\,x_{i-1}\!\to\!x_{i+1})\prod_{i=0}^{m-1}G(x_i,x_{i+1})\,dA(x_0)\cdots dA(x_{m-1}) \]

with \(G(x,x')=\cos\theta_x\cos\theta_{x'}V(x,x')/\vert x-x'\vert^2\) (area form; the same integral as (RE) by a change of variables).

**(PIX)** \[ L_{\mathrm{pix},j}=\int\psi_j(r)\,L\bigl(\mathrm{hit}(r),-\omega_r\bigr)\,dr=:\langle\psi_j,L\rangle \]

\(r\) runs over camera rays (origin, direction \(\omega_r\)); \(\psi_j\ge0\) is the pixel's filter and sensor response.
Hence **(PIX-NS)** \(L_{\mathrm{pix},j}=\sum_{m\ge0}\langle\psi_j,K^mL_e\rangle\); under (A2) the sum converges and all terms are non-negative.

## 2. The interface light field

**(A3) cells.** The scene domain is covered by finitely many closed polyhedral cells \(C_c\) with disjoint interiors.
Empty-space cells may be non-convex; the exterior is one extra cell with no surfaces whose map is \(M=0\) (a sink).
Faces are planar polygons; after taking overlaps, every face belongs to exactly two cells.
A segment meets a face at most once, so it crosses at most \(N_\Gamma\) faces.

**(A4) ownership.** Every scattering or emitting point of \(\Sigma\) is owned by exactly one cell, \(\Sigma_c=\Sigma\cap C_c\) (owned).
A surface that lies on a face of \(c\) is treated as lying just inside \(c\) (the old 2.3 convention: the wall's cell is the slab behind the wall).
A ray leaving such a point into the room crosses the face at distance \(0\).

**(A5) null sets.** The rays that lie in a face plane or pass through an edge or a vertex of the complex form a \(\nu\)-null set of ray space.
The paths that contain a segment of this kind form a null set for \(dA^{m}\) (for a fixed \(x_i\) the directions to an edge form a curve on the sphere).
Grazing is therefore irrelevant for every integral below.

The radiance is extended to every ray by constancy: **(EXT)** \(L(q,\omega):=L(\mathrm{hit}^{-}(q,\omega),\omega)\), with \(\mathrm{hit}^{-}\) the first surface point met going back from \(q\) along \(-\omega\) (\(0\) if none).
So \(L(q+t\omega,\omega)\) does not depend on \(t\) between surface points.

For a face \(f\) of cell \(c\) with outward normal \(n_{f,c}\): \(\Gamma_{c,f}^{\mathrm{in}}=\{(q,\omega):q\in f,\ \omega\cdot n_{f,c}<0\}\), \(\Gamma_{c,f}^{\mathrm{out}}\) the same with \(>0\); \(d\nu=\vert\omega\cdot n_f\vert\,d\omega\,dA(q)\).
The **interface fields** are

**(IFC)** \[ x_c:=L\vert_{\Gamma_c^{\mathrm{in}}},\qquad y_c:=L\vert_{\Gamma_c^{\mathrm{out}}},\qquad x=(x_c)_c,\ y=(y_c)_c \]

Position \(q\) and direction \(\omega\) are both coordinates of the field.
The old page's entries are its bin integrals, **(BIN)** \(x_{f,i,k}=\int_{a_i\times\Omega_k}L\,d\nu\), with mean radiance \(L_{i,k}=x_{f,i,k}/(A_i\mu_k)\) (old 2.2).
The bin-averaging projection is **(AVG)** \((P_hu)\vert_{a_i\times\Omega_k}=(A_i\mu_k)^{-1}\int_{a_i\times\Omega_k}u\,d\nu\), so \(\nu(a_i\times\Omega_k)=A_i\mu_k\) and \(L_{i,k}=(P_hL)\vert_{a_i\times\Omega_k}\).
\(P_h\) is positive, has \(\Vert P_h\Vert_{L^p(\nu)\to L^p(\nu)}\le1\), preserves \(\int u\,d\nu\), and \(P_hu\to u\) in \(L^p(\nu)\), \(p<\infty\), when the bins are refined (not in \(L^\infty\) at a discontinuity).

**(HAND)** \[ (Hy)_c(q,\omega)=y_{c'}(q,\omega)\quad\text{for }(q,\omega)\in\Gamma_{c,f}^{\mathrm{in}},\ c'=\text{the other cell of }f \]

An in-ray of \(c\) at \(f\) and an out-ray of \(c'\) at \(f\) are the same point \((q,\omega)\) of ray space; \(H\) only renames it.
So \(H\) is the identity on the field (a \(\nu\)-preserving bijection of labels), and \(\sum_{\text{in}}\int x\,d\nu=\sum_{\text{out}}\int y\,d\nu\).
The old page's \(H\) (overlap weights \(\vert a_i\cap a'_j\vert/\vert a_i\vert\) on flux) is the bin form \(P_h'HP_h\); in radiance coefficients the weight is \(\vert a_i\cap a_j'\vert/\vert a_j'\vert\).
\(\sum_j\vert a_i\cap a'_j\vert/\vert a_i\vert=1\) is the conservation of flux at a face with unaligned bins (old 2.8).

## 3. THE EXACT REFORMULATION

**3.1 The cell's blocks as ray pullbacks.**
For a cell \(c\) and a leaving ray \((p,l)\) of a point \(p\in \Sigma_c\) (either side), set \(t_S=\inf\{t>0:p+tl\in \Sigma_c\}\) and \(t_\Gamma=\inf\{t\ge0:p+tl\in\Gamma_c\text{ and the ray leaves }C_c\text{ there}\}\) (equal only on a null set).
\(\mathrm{hit}_c(p,l)=p+t_Sl\) if \(t_S<t_\Gamma\); otherwise \(\mathrm{exit}_c(p,l)=p+t_\Gamma l\) (with \(t_\Gamma=0\) for an owned point on a face that looks out).
The light arriving at \(p\) from \(l\) is the light on the first event:

**(PULL-a)** \[ a_c(p,l)=\begin{cases}z_c(\mathrm{hit}_c(p,l),-l)&t_S<t_\Gamma\\ x_c(\mathrm{exit}_c(p,l),-l)&\text{otherwise}\end{cases}\qquad\text{i.e. }a_c=S_zz_c+S_xx_c \]

For an out-ray \((q,\omega)\in\Gamma_c^{\mathrm{out}}\), trace back along \(-\omega\) into \(c\): the first event is a surface point \(q-t'_S\omega\in \Sigma_c\) or the boundary again at \(q-t'_\Gamma\omega\), where the ray entered:

**(PULL-y)** \[ y_c(q,\omega)=\begin{cases}z_c(q-t'_S\omega,\omega)&t'_S<t'_\Gamma\\ x_c(q-t'_\Gamma\omega,\omega)&\text{otherwise}\end{cases}\qquad\text{i.e. }y_c=E_zz_c+E_xx_c \]

The scattering at the cell's surfaces: **(MAT-c)** \(z_c=L_e\vert_{\Sigma_c}+Ba_c\), with \((Ba)(p,v)=\int f_{\mathrm r}(p;l,v)\,a(p,l)\cos\theta_l\,dl\).
\(S_z,S_x,E_z,E_x\) are the old page's geometry blocks in field form: pure pullbacks along rays, no material, no lamp.
In flux form they are the push-forwards (the \(\nu\)-adjoints) with the table entries \(\tau_{ds}\).

**3.2 Response and source.**
Put \(K_c:=BS_z\) (the cell's own transport operator).
\(K_c\) keeps only the paths that stay inside \(c\), so \(0\le K_c^n\le K^n\) pointwise and (A2) gives \(\sum_nK_c^n<\infty\).
Eliminating \(a_c\) and \(z_c\) from (PULL-a), (MAT-c):

**(RESP)** \[ z_c=(I-K_c)^{-1}\bigl(L_e\vert_{\Sigma_c}+BS_xx_c\bigr),\qquad M_c:=E_x+E_z(I-K_c)^{-1}BS_x \]

**(SRC)** \[ s_c:=E_z(I-K_c)^{-1}L_e\vert_{\Sigma_c} \]

\(E_x\): free passage through the cell.
\(E_zK_c^{n}BS_x\): enter, scatter \(n+1\) times on the cell's own surfaces, leave.
\(s_c\): the light of the cell's own emitters after \(n\ge0\) scatterings on its own surfaces, leaving through its boundary.
This is the old 2.2, \(M_c=E_x+E_z(I-BS_z)^{-1}BS_x\), \(s_c=E_z(I-BS_z)^{-1}e_c\), with \(e_c\) replaced by the emission itself (see section 9).

**Proposition 1 (exact cell equation) [exact].** Under (A1)-(A5), for every cell \(c\) and \(x,y\) of (IFC):

**(CELL)** \[ y_c=M_cx_c+s_c,\qquad x=Hy,\qquad\text{hence}\quad y=MHy+s \]

*Proof.*
(i) For \(p\in \Sigma_c\), (RE) uses \(L(\mathrm{hit}(p,l),-l)\).
If \(t_S<t_\Gamma\), then \(\mathrm{hit}(p,l)=\mathrm{hit}_c(p,l)\); otherwise the ray crosses \(\Gamma_c\) at \(\mathrm{exit}_c\) before any owned surface, and by (EXT) \(L(\mathrm{hit}(p,l),-l)=L(\mathrm{exit}_c,-l)=x_c(\mathrm{exit}_c,-l)\).
This is (PULL-a) with \(z_c=L\vert_{\Sigma_c}\), and (RE) is (MAT-c).
(ii) (PULL-y) is (EXT) applied to the out-ray.
(iii) (RESP) and (SRC) are algebra; \(x=Hy\) is (HAND).
The only null sets used are those of (A5). \(\square\)

**Lemma 2 (crossing count) [exact].** A path with \(m\) scatterings crosses \(\Gamma\) at most \((m+1)N'\) times, \(N'=N_\Gamma+1\).
*Proof.* Each of the \(m+1\) segments crosses at most \(N_\Gamma\) faces (A3); each vertex adds at most one crossing, an owned vertex on a face (A4). \(\square\)

**Theorem 3 (regrouping) [exact; (b) proved as a change of variables on path space].** Under (A1)-(A5):
(a) \(\rho(\mathcal A)<1\) on \(L^\infty(\nu)\), and \(y^{\ast}=(I-\mathcal A)^{-1}s=\sum_{j\ge0}\mathcal A^js\) is the unique solution of (CELL); \(y^{\ast}=L\vert_{\Gamma^{\mathrm{out}}}\).
(b) For every out-ray \(r'\), the \(j\)-th term \((\mathcal A^js)(r')\) is the sum of the contributions \(P_{m,j}\ge0\) of all paths ending at \(r'\) that cross \(\Gamma\) exactly \(j\) times before \(r'\), over all scattering numbers \(m\):

**(SER)** \[ \sum_{j\ge0}(\mathcal A^js)(r')=\sum_{j,m\ge0}P_{m,j}(r')=\sum_{m\ge0}(K^mL_e)(r') \]

*Proof of (b).*
**(CUT)** A path from emitter \(x_0\) to \(r'=(q,\omega)\) meets \(\Gamma\) in a sequence \(q_1,\dots,q_j\) (then \(q_{j+1}=q\)), unique and finite by Lemma 2 and (A5).
It is cut into pieces \(\pi_0\) (emitter to \(q_1\)) and \(\pi_i\) (\(q_i\) to \(q_{i+1}\)), each inside one cell \(c_i\); a revisit of a cell is a separate piece.
The weight (PATH) is a product of vertex factors and \(G\)-factors, and the measure splits at the crossing points (the field is constant on each segment, \(\nu\) is preserved along lines); so the weight of the path is the product of the pieces' weights.
Summing all pieces of one cell with a given number of scatterings gives, in order: \(s_{c_0}\) for \(\pi_0\) (SRC); \(M_{c_i}\) for \(\pi_i\) (RESP: \(E_x\) for no scattering, \(E_zK_c^{n-1}BS_x\) for \(n\ge1\)); (HAND) between pieces.
Hence the paths with exactly \(j\) crossings contribute \(M_{c_j}H\cdots M_{c_1}Hs_{c_0}\), that is \((\mathcal A^js)(r')\), and the scattering number of the whole path is the sum over its pieces.
All terms are \(\ge0\), so by Tonelli the double sum over \((m,j)\) can be taken in either order; for fixed \(m\) the sum over \(j\) is \((K^mL_e)(r')\) by (PATH).
*Proof of (a).*
By Lemma 2, \((\mathcal A^j\mathbf1)(r')\le\sum_{m\ge j/N'-1}(K^m\mathbf1)(r')\): the paths counted by \(\mathcal A^j\mathbf1\) have \(m+1\ge j/N'\) segments and their weights are parts of those of \(K^m\mathbf1\).
By (A2), \(\sum_{m\ge m_0}\Vert K^m\Vert_\infty\le n_0\kappa^{\lfloor m_0/n_0\rfloor}/(1-\kappa)\); so \(\Vert\mathcal A^j\Vert_\infty=\Vert\mathcal A^j\mathbf1\Vert_\infty\le C\kappa'^{\,j}\) with \(\kappa'<1\) (a positive operator).
Uniqueness follows, and \(y^{\ast}=L\vert_{\Gamma^{\mathrm{out}}}\) by Proposition 1. \(\square\)

**In words.** Every light path crosses the cell boundaries at a definite list of points, so it is cut once into pieces that each live in one cell.
Adding up all pieces of one cell gives the cell's response (what leaves for what enters) and its source (what its own emitters send out).
Putting the pieces back together at the shared faces is the identity on the light there, so the full light field on the faces is the solution of one linear equation, and it equals the original series term by term, regrouped.
Nothing is approximated; the approximations start only when the fields are represented by finitely many numbers (section 6).

**What is assumed.** Passive, non-negative materials and a convergent Neumann series (A1, A2); finitely many planar faces, conforming overlaps, owned surfaces (A3, A4); boundaries and grazing of measure zero (A5); continuous fields (no bin or finite resolution).
**There is no approximation in Proposition 1 or Theorem 3.**
The old page's precondition (a position bin must be a connected piece on one side of a solid body, old 2.1) is a condition on the representation (section 6), not on this identity.

## 4. What is intrinsic, what is configuration; THE CONTRACT

**(DEP)** \(M_c\) is determined by the cell's contents (its surfaces \(\Sigma_c\) and their materials \(B\)) and its boundary \(\Gamma_c\) with its frame.
It contains no lamp, no neighbour, and not the place where the cell stands.
Material change touches only \(B\); shape change touches \(S_z,S_x,E_z,E_x\); \(s_c\) is linear in the cell's own emission \(L_e\vert_{\Sigma_c}\).
The configuration is carried by \(H\) (which faces meet and with what overlap, i.e. the placement of the cells) and by the **empty-space cell**, which has no surface: \(M_0=E_x^{(0)}\) (free passage between the faces that bound it, a function of its neighbours' boundaries) and \(s_0=0\) apart from emitters.
Emitters enter only through \(s\).

**(EQV) rigid motion.** For a rigid motion \(\Theta\) and \((\Theta^{\sharp}u)(q',\omega')=u(\Theta^{-1}q',\Theta^{-1}\omega')\): if cell \(c'\) is the image of \(c\) with the same materials, then \(M_{c'}\Theta^{\sharp}=\Theta^{\sharp}M_c\), and \(s_{c'}=\Theta^{\sharp}s_c\) when the emission moves with it.
The table moves with the object (old 2.12.1).
The resampling matrix \(Q\) of a rotated face is the representation artefact \(Q=P_h'\Theta^{\sharp}P_h\) of bins that stay fixed.
Two rigid copies of one cell share one \(M_c\) (instance sharing).

**(SCOPE) bounded specialization.** Replace the realisation of one \(M_c\) by another that satisfies the contract: (CELL), Theorem 3 and the form of the global equation are unchanged; only the term \(M_c\) in \(M\) changes.
The optical effect is global: \(y^{\ast}=(I-MH)^{-1}s\) depends on every \(M_c\), and the change is bounded by the perturbation estimate of (HYB) in section 7.
A change of boundary, contact or visibility changes \(H\) and the neighbours' faces, and invokes the corresponding update.
No statement about cost, error or memory follows from the contract.

**THE CONTRACT.** A cell may realise \(M_c,s_c\) in any way (matrix, lines, analytic, tabulated, learned) provided:
- **(C1) linearity in light**: \(y_c=M_cx_c+s_c\) with \(M_c\) linear and \(s_c\) independent of \(x_c\).
  Consequence: \(y^{\ast}=\sum_\ell(I-\mathcal A)^{-1}s_\ell\) over lamps \(\ell\); a lamp scaled by \(\lambda\) scales its share by \(\lambda\) (old 2.12).
- **(C2) non-negativity**: \(M_cx\ge0\) for \(x\ge0\), and \(s_c\ge0\).
  Consequence: comparison (\(x\le x'\Rightarrow M_cx\le M_cx'\)); (SER) is a sum of non-negative terms.
- **(C3) passivity**: \(\int M_cx\,d\nu\le\int x\,d\nu\) for \(x\ge0\), i.e. \(M_c^{\ast}\mathbf1\le\mathbf1\); and \(\int s_c\,d\nu\le\) the power emitted by the cell's emitters.
- **(C4) explicit sources**: all emission of the cell, and only that, is in \(s_c\); \(M_c\) never creates light.

(C1), (C2) follow from (RESP), (SRC): non-negative blocks, convergent series.
**Proof of (C3) [exact].** The pullbacks preserve \(\nu\) along lines, so in adjoint form (the old column sums \(\sum_d\tau_{ds}=1\)):
**(F1)** \(S_z^{\ast}\mathbf1+E_z^{\ast}\mathbf1=\mathbf1\) and \(S_x^{\ast}\mathbf1+E_x^{\ast}\mathbf1=\mathbf1\); **(F2)** \(B^{\ast}\mathbf1\le\mathbf1\) (A1).
Let \(u:=(I-S_z^{\ast}B^{\ast})^{-1}E_z^{\ast}\mathbf1\) and \(\varpi:=\mathbf1-B^{\ast}u\).
By (F1), \(u=\mathbf1-S_z^{\ast}\varpi\); then \(\varpi=(\mathbf1-B^{\ast}\mathbf1)+B^{\ast}S_z^{\ast}\varpi\), so \(\varpi=(I-B^{\ast}S_z^{\ast})^{-1}(\mathbf1-B^{\ast}\mathbf1)\ge0\) by (F2).
Since \((E_z(I-K_c)^{-1}BS_x)^{\ast}=S_x^{\ast}B^{\ast}(I-S_z^{\ast}B^{\ast})^{-1}E_z^{\ast}\):

**(PASS)** \[ M_c^{\ast}\mathbf1=E_x^{\ast}\mathbf1+S_x^{\ast}B^{\ast}u=\mathbf1-S_x^{\ast}\varpi\le\mathbf1,\qquad\int s_c\,d\nu=\langle u,L_e\rangle_\nu\le\langle\mathbf1,L_e\rangle_\nu \]

\(S_x^{\ast}\varpi\) is the flux absorbed in \(c\) per unit entering flux. \(\square\)
Hence \(\Vert M_c\Vert_{L^1(\nu)}\le1\), and since \(H\) is a \(\nu\)-isometry, \(\Vert\mathcal A\Vert_{L^1(\nu)}\le1\); strict contraction needs losses (A2).

**One operator, two forms.**
A cell is ONE operator.
Its kernel \(k_c(r'\leftarrow r)\) is a non-negative measure on pairs of boundary rays, with atoms for free passage and for mirror and glass branches, and \((M_cx)(r')=\int k_c(r',r)\,x(r)\,d\nu(r)\) by (RESP) [exact].
Under (A1), with basic radiance \(L/n^2\) inside dielectrics, the path weight is symmetric under reversal, \(k_c(r',r)=k_c(\bar r,\bar r')\) with \(\bar r\) the reversed ray [exact]; a backward query from the camera and a forward query from a lamp are one query.
- The **ray form** evaluates \(k_c\) ray by ray: given a ray it returns the finitely many weighted rays of its sharp branches, or one sampled continuation with weight \(f_{\mathrm r}\cos\theta_l/p\) at a smoothing event. **It is what a cell must provide.**
- The **field form** is the bin average of the operator,

**(FIELD)** \[ F_c:=P_hM_cP_h \]

on the face bins. Integrating the ray form gives \(F_c\); the ray form cannot be recovered from \(F_c\), because the structure inside a bin is gone [exact: operators that differ only inside bins have one \(F_c\)]. The field form is a **cache** of the ray form, computable from it and never the reverse.

A cell that is only a table is a full member: the table defines an operator whose kernel is constant on its bins, and its ray form is row sampling (an entering ray picks the exit entry from its row, then a point and a direction uniformly inside it). [definition; run, 6.3 and 7]

**What a cell answers (the contract's second part).** All queries take rays on the cell's boundary (an interior origin where marked); weights are radiance throughput; \(h\) is an opaque integer valid until the next global step.
- `trace(r)` (interior origin allowed, for a camera inside): follows \(r\) along sharp branches only, finitely many (a deterministic list, or one branch sampled with weight branch/probability), and returns an exit ray with its weight, or an emission \(t\,L_e\), or a **handle** \(h\) at a smoothing event, or nothing.
- On a handle: `sample(h)` gives one continuation drawn from the smoothing event's lobe, weight \(f_{\mathrm r}\cos\theta_l/p\); `connect(h,q)`, for an external point \(q\) (an emitter sample), gives the weight \(f_{\mathrm r}\cos\theta_p/|p-q|^2\) times the visibility and transmittance inside \(c\) and the ray toward \(q\); `read(h)` gives the radiance the event sends back along the ray, carried by smoothed light, from the cell's field in-light and its internal state ((READ) restricted to the smoothed in-light).
- `transmit(r)`: the straight branch only, with its transmittance (shadow rays).
- An emitting cell gives emitter samples (the old Q4): sample points with a density, emission toward a direction, occlusion inside the cell.
- Optional: the field form on the face bins, applied by the solve, for light that has been smoothed at least once, through the cell's full \(M_c\); with `deposit(r,t)`, which puts into the source the out-light of never-smoothed light that reaches its first smoothing event inside \(c\).
- The sample point of an emitter may enter a cell for next-event estimation; this is something a kind of cell may offer, and a cell without it is still admissible (decided).

The global algorithm knows the cell boundaries, the adjacency, the camera and which cells emit. It carries rays with their weight and mark, solves the field on the bins and asks cells. It makes no intersection test with a cell's content and reads no point, normal or material from it. **[checked: every primitive test and material read calls a guard; a run counts the accesses made outside the owning cell's code; 0 in every run of the contract study, and in the renderer's global stages (from their declarations and sources) on a scene of 458,835 triangles, where the picture with every cell traced equals the existing path tracer's with the same random numbers to a relative L1 of 1.06e-5; two kinds of cell there (a diffuse mesh, an emitting rectangle).]**
A cell that answers these within (C1)-(C4) is admissible.
The old queries (Q1) apply, (Q2) surface radiance, (Q3) ray response, (Q4) emitters become: the field form (apply), `read`, `trace` and `sample`, and the emitter samples.
## 5. The read-out

A camera ray \(r\) is traced from the camera.
Free flight between cells is (HAND) with weight 1; the first event of \(r\) is the first **owned** surface point \(p_r\), in a cell \(c_r\), unless an emitter stops the ray first.
For a point \(p\) with owner \(c\) the leaving radiance toward \(v\) is, by (MAT-c) and (RESP):

**(READ)** \[ L(p,v)=L_e(p,v)+\int f_{\mathrm r}(p;l,v)\Bigl[\underbrace{(S_zz_c^{\ast})(p,l)}_{\text{own surfaces}}+\underbrace{(S_xx_c^{\ast})(p,l)}_{\text{interface field}}\Bigr]\cos\theta_l\,dl,\quad x^{\ast}=Hy^{\ast},\ z_c^{\ast}=(I-K_c)^{-1}(L_e+BS_xx_c^{\ast}) \]

A pixel therefore needs only \(x_c^{\ast}\) of the cells it sees and the cell's own answer: the camera ray follows sharp branches (`trace`) to a handle, and `read` returns \(L(p,v)\) restricted to the smoothed in-light, with the next-event estimate of class 1 added; the global algorithm never sees \(p\).
For sharp chains (mirror, glass) the camera ray carries a weight \(t_\beta\) and ends at the first smoothing vertex \(y_\beta\) of branch \(\beta\):

**(CAM)** \[ L_{\mathrm{pix},j}=\int\psi_j(r)\sum_{\beta}t_\beta(r)\,L\bigl(y_\beta(r),v_\beta(r)\bigr)\,dr \]

with \(L\) from (READ); a chain that ends on an emitter contributes \(t_\beta L_e\).
Old 2.11.1 writes \(L_{\mathrm{pix}}=\sum_\beta t_\beta L(y_\beta)\).
Split the arrival \(a=a^{\mathrm{dir}}+a^{\mathrm{ind}}\), where \(a^{\mathrm{dir}}\) is carried by paths whose only smoothing vertex is \(p\) (class \(\Lambda_1\) of 6.4) and \(E_{\mathrm{dir}}=\int a^{\mathrm{dir}}\cos\theta_l\,dl\).
For a diffuse patch \(Ba=(\rho/\pi)\int a\cos\theta_l\,dl\), so \(L(p)=\tfrac{\rho_p}{\pi}(E_{\mathrm{dir}}+E_{\mathrm{ind}})\) (old 2.11) with **(EIND)** \(E_{\mathrm{ind}}(p)=\int a^{\mathrm{ind}}(p,l)\cos\theta_l\,dl\), \(a^{\mathrm{ind}}=(S_zz^{\ast}+S_xx^{\ast})-a^{\mathrm{dir}}\).
The four read-outs of the old page (gather, read faces, read at line start, surface-hung \(E=W(S-S_{\mathrm{dir}})+D_{\mathrm{land}}\)) are four quadratures of the same functional (EIND):
- gather evaluates \(z^{\ast}\) at the first hits of sampled rays;
- read faces evaluates \(x^{\ast}\) where those rays leave the cell (the \(S_x\) branch);
- line start uses the stored empty-cell pairs \(G\);
- surface-hung precomputes the weights \(W\), so that \(E\) is one sparse product.
They differ only in representation and cost.

## 6. Finite representation

**6.1 Bins.**
The old page represents a field by its bin averages (BIN): positions on face \(f\) cut into \(P_f\) bins, directions into \(D=64\) bins of equal solid angle (concentric equal-area map, old 2.2), and the patch fields \(a,z\) per (patch, side, direction bin).
**(GAL)** The old scheme is exactly the Galerkin projection of the extended system.
Let \(w=(z,a,y,x)\) and
**(EXT-SYS)** \[ w=\mathcal Qw+\tilde b,\quad\mathcal Q:\ a\leftarrow S_zz+S_xx,\ \ z\leftarrow Ba,\ \ y\leftarrow E_zz+E_xx,\ \ x\leftarrow Hy,\quad\tilde b=(L_e,0,0,0) \]

and \(\mathcal Q_h=P_h\mathcal QP_h\).
Its blocks are the \(\tau\)-tables (below), the bin-integrated \(B\) and the overlap \(H\); eliminating \(a,y\) gives exactly the old \(v'=Tv+b\), \(T=\begin{bmatrix}BS_z&BS_x\\HE_zBS_z&H(E_zBS_x+E_x)\end{bmatrix}\), \(b=[e;HE_ze]\), \(v^{\ast}=\sum_mT^mb\) (old 2.9).
The fixed point obeys \(y=E_zz+E_xx\) and \(x=Hy\), hence (CELL).

**6.2 Matrix form (geometry transport times material scattering).**
With \(\Psi\) the \(\nu\)-preserving map from a leaving ray to the ray of its first event:

**(TAU)** \[ \tau_{ds}=\frac{\nu\{r\in s:\ \Psi(r)\in d\}}{\nu(s)},\qquad\sum_d\tau_{ds}=1 \]

In the old page the same number is \(\tau_{ds}=n_{ds}/n_s\), counted by lines of spacing \(\delta\) (old 2.4): a quadrature of (TAU).
\(\tau\) is the transition probability of a ray leaving \(s\); the field form is \(D_\nu^{-1}\tau D_\nu\).
The four tables \(S_z,S_x,E_z,E_x\) are blocks of \(\tau\).
The **matrix form** of a cell is

**(MATFORM)** \[ M_c^{h}=E_x^h+E_z^h\,(I-B^hS_z^h)^{-1}B^hS_x^h,\qquad B^h=\mathrm{diag}(\mu)\,B^{\mathrm{rad}}\mathrm{diag}(\mu)^{-1},\ B^{\mathrm{rad}}_{k'k}=\tfrac1{\Omega_{k'}}\!\int_{\Omega_{k'}}\!\int_{\Omega_k}f_{\mathrm r}\cos\theta_l\,dl\,dv \]

Geometry is only in \(S,E\); material only in \(B\); the lamp is not in the table.
Diffuse: \(B_{\mathrm{diff}}=\tfrac\rho\pi\mu\mathbf1^{\top}\), rank 1.
Mirror: \(B_{\mathrm{mir}}=\rho\,[k'=\bar k]\), \(\bar k=63-k\), a permutation.
A matrix cannot represent a response finer than a bin (a mirror image, refraction, a lobe narrower than a direction bin); that is a limit of accuracy, not of rank, and that light stays with rays. Where the grid can represent the response, rank decides the cost (old 2.5.9): a rank-\(r\) block costs \(2rD\) multiply-adds against \(D^2\) dense, so it pays for \(r<D/2\), and a block of high rank is applied dense and is still a matrix.

**6.3 Weighted-ray (line) form.**
A cell whose response is a finite set of weighted branches per ray (mirror, glass interface, free passage) acts pointwise:

**(LINE)** \[ (M_c^{\mathrm{ray}}x)(r')=\sum_{\beta}t_\beta(r')\,x(\rho_\beta(r')),\qquad t_\beta\ge0 \]

\(\rho_\beta(r')\) is the in-ray reached by tracing \(r'\) back along branch \(\beta\) (reflection \(d_r\), refraction \(d_t\), Fresnel splits \(t_r=\rho Ft\), \(t_t=\rho(1-F)t\), old 2.6).
It keeps individual positions and directions; no bin is involved.

**One operator, two forms (restated).**
The line form is the operator itself evaluated pointwise (the ray form of section 4 for sharp branches); the matrix form is its bin aggregation.
**(REL)** The blocks of \(M^h_c\) are \(P_h\)-averages of the pullbacks (TAU); the products in (MATFORM) carry the inner projections of (GAL) and, in a cell with internal patches, the projection onto its patches, so \(M_c^h\) differs from \(F_c=P_hM_cP_h\) by those.
\(P_hM_c^{\mathrm{ray}}P_h\) is the matrix of the same cell, e.g. \(B_{\mathrm{mir}}=P_hB_{\mathrm{mirror}}P_h\).
For a fixed \(x\), \(P_hM_c^{\mathrm{ray}}P_hx\to M_c^{\mathrm{ray}}x\) as the bins refine, in \(L^p\), \(p<\infty\).
**[checked, the difference between today's patch table and the bin average of the cell's own ray form]** Each cell alone in a 0.5 m cell, \(P=16\), \(D=64\), light entering from the top face: the energies out / in agree to 0.1 % (open box 0.8330 / 0.8335, glass sphere 1.0000 / 1.0001, mirror 0.9828 / 0.9826); the part of the exit that touched nothing agrees to 0.9, 0.9 and 0.8 % with 64 times the lines; the part that touched the content keeps a floor that more lines do not remove, 2.8 % (open box), 69.5 % (glass sphere), 5.4 % (mirror), per out-position, at 1x, 8x and 64x lines (box 5.3, 2.8, 2.8 %; glass 68.5, 69.7, 69.5 %; mirror 8.7, 5.8, 5.4 %).
The contract document quotes the table as about 3 % off for a diffuse box, 5 to 17 % for a mirror and about 70 % for a glass sphere under top light, at any line density.
A cell may use either form, or both for different parts; the global composition (CELL) is the same.

**6.4 Smooth and sharp events, the mark, the cut by the first smoothing event.**
A scattering vertex is **sharp** if its response at the chosen resolution is a finite set of branches (a mirror, a smooth dielectric, unscattered passage through a medium, free passage; or a lobe narrower than a direction bin, \(\Omega_{1/2}(\alpha)<2\pi/D\), old 2.5.4 and 2.5.9), and **smoothing** otherwise (a diffuse or rough surface, scattering in a medium).
The label belongs to a BSDF component, so one material may be split (a clear-coat delta plus a diffuse base); each cell chooses its own classification; (CELL) does not depend on it.
Light becomes smooth after a smoothing vertex and never becomes sharp again (old 2.1.1).
Let \(\varsigma(\bar x)\) be the number of smoothing vertices; \(\Lambda_0,\Lambda_1,\Lambda_2,\Lambda_{\ge3}\) are the pixel contributions of the paths with \(\varsigma=0,1,2,\ge3\).

**The mark.** A ray carries a weight and a **mark** \((\varsigma,\sigma)\): the number of smoothing events so far, and of sharp events since the last smoothing event.
An emission met by a ray is counted if and only if \(\varsigma=0\) or \(\sigma\ge1\) (the classical rule for specular paths: an emitter reached by a smoothing vertex through only free passage was already counted by the next-event estimate).
The hand-over is the identity on rays: a crossing continues the ray with weight and mark unchanged.
Split the kernel of each cell by the number \(j\) of smoothing events inside a piece of path: \(k_c=k_c^{S}+\sum_{j\ge1}k_c^{(j)}\) and \(s_c=s_c^{S}+\sum_{j\ge1}s_c^{(j)}\); write \(M^{R}=\sum_{j\ge1}M^{(j)}\), \(s^{R}=\sum_{j\ge1}s^{(j)}\), so \(M=M^{S}+M^{R}\), \(s=s^{S}+s^{R}\).

**Proposition 5 (the cut by the first smoothing event) [exact].** Under (A1)-(A5):
(a) The system

**(CARRY)** \[ y^{0}=M^{S}Hy^{0}+s^{S},\qquad u=MHu+M^{R}Hy^{0}+s^{R} \]

has a unique solution, \(y^{0}+u=y^{\ast}\), the solution of (CELL). \(y^{0}\) is the light of the paths with no smoothing vertex (\(\varsigma=0\)), \(u\) that of the paths with at least one; each path lies in exactly one class. The coupling is lower triangular: sharp light feeds the field through the source \(M^{R}Hy^{0}\) and never the other way.
(b) A path with \(\varsigma\ge1\) is cut at its first and its last smoothing vertex into the **lamp end** \(\bar x_L=(x_0,\dots,x_{i_1})\) (the sharp chain from the emitter to the first smoothing vertex), the **middle** \(\bar x_M=(x_{i_1},\dots,x_{i_\varsigma})\) (smooth transport between smoothing vertices, through sharp vertices if any, by (CELL)) and the **camera end** \(\bar x_C=(x_{i_\varsigma},\dots,x_m,\text{camera})\) (the sharp chain to the camera). The map \(\bar x\mapsto(\bar x_L,\bar x_M,\bar x_C)\) is a bijection onto the triples that share their end vertices, and the weight of \(\bar x\) is the product of the three weights (**(FACT)**). A path with \(\varsigma=0\) is a camera end alone.
(c) **The mark belongs to the light, not to the cell.** Under the rule "a piece of path goes to the field if it met a smoothing event inside this cell", light is lost or counted twice (below).

*Proof.* (a) Adding the two equations gives \(y^{0}+u=MH(y^{0}+u)+s\), that is (CELL); its solution is unique (Theorem 3a), so \(y^{0}+u=y^{\ast}\).
Existence: \(0\le M^{S}\le M\) entrywise, so the Neumann series of \(M^{S}H\) is dominated by that of \(MH\) and converges; \((I-MH)u=M^{R}Hy^{0}+s^{R}\) is solvable and \(u=y^{\ast}-y^{0}\) solves it, since \((I-MH)(y^{\ast}-y^{0})=s-y^{0}+MHy^{0}=s^{R}+M^{R}Hy^{0}\).
Meaning: give each smoothing event the weight \(\lambda\), \(M(\lambda)=M^{S}+\sum_{j\ge1}\lambda^{j}M^{(j)}\), \(s(\lambda)\) likewise. For \(0\le\lambda\le1\) the operator is dominated by \(M\), so \(y(\lambda)=(I-M(\lambda)H)^{-1}s(\lambda)\) converges, and the regrouping of Theorem 3(b) holds term by term: the coefficient of \(\lambda^{k}\) in \(y(\lambda)\) is the light of the paths with exactly \(k\) smoothing vertices (each path has one count, so one class). Then \(y(0)=y^{0}\) is class 0, and \(u=y(1)-y(0)\) is the sum of the classes \(\ge1\).
(b) The smoothing vertices of a path are determined by the path, so the cut points are unique; each vertex factor and each \(G\) of (PATH) belongs to exactly one segment, and the BSDF factor of the first smoothing vertex goes to the lamp end if \(\varsigma\ge2\) (as in \(e=Ba^{\mathrm{dir}}\)) and to the camera end if \(\varsigma=1\). Hence completeness (every path has a cut) and no double counting (one cut).
(c) Let each cell's field carry only \(M_c^{R}\) (**rule A**). The field then obeys \(v=M^{R}H(y^{0}+v)+s^{R}\), whose Neumann series keeps only the words of \(\sum_k(MH)^k\) with no factor \(M^{S}\) after the first smoothing event; every path whose piece between two consecutive smoothing events crosses a piece with no smoothing event is lost. **Empty space is a sharp cell** (its operator is free passage, \(M^{S}\)), so almost all of the classes \(\ge2\) are lost. Let instead each field carry the full \(M_c\) and let the read at a sharp cell also follow the ray through it (**rule B**): the term \(M^{S}Hu\) is carried by the field and by the ray, and counted twice. If one event is sharp in the ray form and smoothing in the field form (**rule C**), the sharp light through it is carried twice. In a traced renderer the same mistake is a mark that restarts at every boundary: every next-event estimate whose shadow ray crosses a boundary is counted twice. \(\square\)

**Checked [exact linear algebra; the traced renderer].**
- A chain of 10 cells (lamp, empty, diffuse, empty, half mirror, glass, box with internal bounces, empty, diffuse, empty) with 8 states a face and direction, each quantity resolved by class with a generating function (numpy, under 1 s): the two-carrier split agrees with the exact pixel in all 12 printed digits, and \(\max|y^{0}+u-y|=3.3\times10^{-16}\) over all interface states; \(y^{0}\) is class 0 and \(u\) exactly the classes \(\ge1\). **Rule A:** classes 0 and 1 exact, class 2 is 0.026 against 0.162, the total \(-27.9\) %. **Rule B:** \(+64.5\) %. **Rule C** (the glass labelled differently in the two forms): \(+71.3\) %.
- In the traced renderer on the toy room (1,024 samples a pixel): a mark reset at every boundary raises the picture by \(+57.53\pm0.66\) %; the prediction, the next-event contributions of the correct run whose connection crossed a boundary, is \(+57.19\) %; the excess by class is \(+0.01\), \(+22.3\), \(+13.2\) and \(+22.1\) % of the picture for classes 0, 1, 2, \(\ge3\) (every class except 0, as derived). Without the chain through sharp branches after a smoothing event (a caustic has then no owner) the picture falls by \(-4.02\pm0.47\) %; the prediction, the reference's tally of emitter hits through sharp vertices after a smoothing event, is \(-3.56\) % (that tally is heavy-tailed; class 0, which this break does not touch, differs by 0.58 % between the two runs, the size of the noise). Outside accesses: 0 in all three runs.

**Every class needs an evaluator [exact for exact weights].** Class 0: camera chains that end on an emitter (rays). Class 1: the first smoothing event reading sharp in-light: next-event estimation for straight segments plus a chain through sharp branches for the rest (caustics), or a deposit from the lamp end. Classes \(\ge2\): the field.

The ownership rule, in the old page's terms:

**(ACCT)** \[ L_{\mathrm{pix}}=\underbrace{\Lambda_0}_{\text{camera end}}+\underbrace{\Lambda_1}_{\text{lamp end}\times\text{camera end}:\ \frac\rho\pi E_{\mathrm{dir}}}+\underbrace{\Lambda_2}_{D_{\mathrm{land}}\ \text{or}\ W S_{\mathrm{dir}}}+\underbrace{\Lambda_{\ge3}}_{\text{middle: }W(S-S_{\mathrm{dir}})} \]

**A class is evaluated by exactly one carrier.**
The camera end evaluates the direct light of every pixel exactly (\(\Lambda_1\)), so the middle's read-out never reads direct light again.
\(\Lambda_2\) (paths whose light was smoothed once before the pixel's vertex) is read either from the solved state (the binned first bounce \(S_{\mathrm{dir}}=v_1=b\)) or exactly at the landing points (\(D_{\mathrm{land}}\)); when the exact value is used the binned one is subtracted, \(E=W(S-S_{\mathrm{dir}})+D_{\mathrm{land}}\), so the middle carries \(\varsigma\ge3\), with \(S-S_{\mathrm{dir}}=\sum_{m\ge1}T^mb\).
Sharp to smooth is one-way; a camera-end chain ends at the first smoothing vertex it meets, so no path is cut twice.

**Status of the accounting.**
- **Proved [exact]:** Proposition 5, for exact weights and continuous fields.
- **Checked [checked]:** the exact linear-algebra chain (3e-16); the toy room's traced mode, where every class has an evaluator and agrees with the reference's (7); the field mode (7), where classes 0 and 1 are unchanged and classes \(\ge2\) carry a smooth bias at bin scale.
- **Still open:** that the numerical evaluators of the four classes sum to the image without a gap in general (old 3.6.1 and 3.10.1 measure the shares; 3.10.2 gives the owner per pixel and finds 9 to 51 % of pixels open in scenes with glass or mirrors; 3.6.8 records that smooth light passing through a mirror or glass had no owner). The chain after a smoothing event gives the caustic an owner in the toy room (the break above), and was not checked on the scenes where the old page found classes without an owner (a caustic spot seen through a mirror or glass, rough reflection, the sky as a lamp). A lobe narrower than a bin and wider than a ray (mid roughness, about 0.05 to 0.2) has either a field with an O(1) representation error or a sampled branch with high variance: a gap of the representation, not of the contract.

## 7. PATH TRACING AS A SPECIALIZATION  [derivation; checked in the research program on a toy room, and in the renderer for diffuse cells]

Status (2026-11-30). The derivation below was checked in the cell-contract study of the research program (Python, a toy room, below); it is also checked in the renderer (CUDA and OptiX, float32) on the dining scene (458,835 triangles, 1920 x 1080, open on three sides) and its variant, for the two kinds of cell the renderer has (a diffuse mesh and an emitting rectangle): with every cell traced the picture equals the existing path tracer's with the same random numbers to a relative L1 of 1.06e-5, and one rule for the camera's paths gives all-traced, mixed and field pictures. It was **not** checked for mirror, glass, glossy, formula or medium cells in the renderer, in an equal-quality comparison against path tracing redone for those pipelines, or for a traced cell with no stored operator inside the solve (not built).
Setting: (A1), (A2); the pixel value is \(L_{\mathrm{pix}}=\langle\psi,L\rangle\) (PIX).
Realise every cell by **one random sample of its adjoint**.
For an out-ray \(r'\) of \(c\), trace back along \(-\omega\) inside \(c\).
- If the first event is the entering boundary, return the in-ray with weight 1 (branch \(E_x\)).
- If it is a surface point \(p\), add the emission \(L_e(p,\omega)\) to the score; then, with survival probability \(\alpha\) (otherwise stop), sample \(l\sim p(\cdot\mid p,\omega)\) on \(H_p\) and continue from the ray \((p,l)\) with weight \(f_{\mathrm r}\cos\theta_l/(p(l)\,\alpha)\).
  Inside the cell this continues as a bounce (a term of \((I-K_c)^{-1}\)); through the boundary it returns the in-ray (branch \(S_x\)).

**(C-STOCH)** There are random \((R,t,t_s)\) with \(t,t_s\ge0\) such that for every bounded \(x\) and every out-ray \(r'\): \(\ \mathbb E[t\,x(R)]=(M_cx)(r')\) and \(\mathbb E[t_s]=s_c(r')\).

*Derivation.*
The walk reaches \(n\) surface points \(p_1,\dots,p_n\) of \(c\): the first, \(p_1\), from the out-ray (\(E_z\)); \(n-1\) hits inside (\(S_z\)); \(n\) samplings of \(l\) (\(B\)); a last ray through the boundary (\(S_x\)).
Its expected weighted score on \(x\) is \(\mathbb E[t_nx(R)]=E_zK_c^{n-1}BS_xx\), because the density \(p\) and the survival probability \(\alpha\) cancel: \(\mathbb E_{l,\text{coin}}[g(l)\,f_{\mathrm r}\cos\theta_l/(p\,\alpha)\cdot\mathbf 1_{\text{alive}}]=\int g\,f_{\mathrm r}\cos\theta_l\,dl\).
This needs **(A6) support:** \(p(l)>0\) wherever \(f_{\mathrm r}\cos\theta_l\,g>0\), and \(\alpha>0\) wherever the continuation can contribute.
Adding the branch \(E_x\) (\(n=0\)) and summing the non-negative terms over \(n\) gives \(M_cx\); the emission scores \(t_nL_e(p_n,\cdot)\) summed over \(n\) give \(s_c\). \(\square\)

**The hand-over is the continuation of the same ray.**
In (HAND) the in-ray of \(c\) and the out-ray of \(c'\) are the same ray, with no change of weight, direction or probability: a ray that crosses a boundary only continues.

**The solve is the walk.**
Given the ray at a boundary, each piece uses fresh randomness; so the sequence of pieces is a Markov chain on interface rays, and by (C-STOCH) the expected kernels of the pieces compose: \(\mathbb E[\text{one walk}]=\sum_{j\ge0}(\mathcal A^js)(r')\).
\((I-\mathcal A)^{-1}\) is sampled **term by term**: the \(j\)-th hand-over is the \(j\)-th crossing, the \(n\)-th bounce the \(n\)-th scattering; this is the estimator of Theorem 3.

**The source is next-event estimation.**
The emission scores at the vertices can be replaced by one sampled emitter point \(q'\sim p_A\) with connection weight \(f_{\mathrm r}\,G\,L_e/p_A\) and a shadow ray traced through the cells (a chain of \(E_x\)-pieces of weight 1).
Combined with the bounce sampling by a balance or power heuristic whose weights sum to one, the expectation is unchanged (Veach; not rederived here).

**Read-out as camera ray.**
Sample a camera ray \(r_0\sim p_{\mathrm{cam}}\); then
**(PTEST)** \[ \hat L=\sum_{k\ge1}t_k\,L_e(x_k,v_k),\quad x_1=\mathrm{hit}(r_0),\ v_1=-\omega_{r_0},\ t_1=\frac{\psi(r_0)}{p_{\mathrm{cam}}(r_0)},\quad t_{k+1}=t_k\frac{f_{\mathrm r}(x_k;l_k,v_k)\cos\theta_{l_k}}{p(l_k)\,\alpha_k},\ x_{k+1}=\mathrm{hit}(x_k,l_k),\ v_{k+1}=-l_k \]

with \(l_k\sim p(\cdot\mid x_k,v_k)\) and a coin of probability \(\alpha_k\) before each continuation (stop on failure or when \(\mathrm{hit}=\infty\)).

**Proposition 4 [derivation].** Under (A1), (A2), (A6): \(\mathbb E[\hat L]=L_{\mathrm{pix}}\).
*Proof.* \(\mathbb E[t_kL_e(x_k,v_k)\mathbf 1_{\text{alive}}]=\int\psi(r_0)\bigl[\prod_{i=1}^{k-1}\int f_{\mathrm r}\cos\theta\,dl_i\bigr]L_e\,dr_0=\langle\psi,K^{k-1}L_e\rangle\), each \(p\) and \(\alpha\) cancelling by (A6).
All terms are \(\ge0\), so sum and expectation commute, and \(\sum_{k\ge1}\langle\psi,K^{k-1}L_e\rangle=L_{\mathrm{pix}}\) by (PIX-NS). \(\square\)
This is the standard path-tracing estimator.
**The cell boundaries have dropped out:** (PTEST) never refers to \(\Gamma\), and in the cell form each crossing multiplies the throughput by 1.
BOLT with every cell realised by (C-STOCH) is therefore path tracing.
(The agreement of the old page's baseline path tracer with an independent renderer, old 4.1.3, checks the baseline, not this derivation.)

**The estimator with cells that answer rays.**
Replace every field form by `sample(h)` and let every cell answer by `trace`, `sample`, `connect` and `transmit` (section 4).
The estimator is then path tracing with next-event estimation at smoothing vertices (`connect` to an emitter sample, the shadow ray through the cells as a chain of weight-one pieces), sampling or splitting at sharp vertices, the classical rule that an emission is counted iff \(\varsigma=0\) or \(\sigma\ge1\) (6.4), and boundaries that multiply the weight by 1; \(\mathbb E[\text{class-}k\text{ score}]=\Lambda_k\) term by term [derivation]. The combination of next-event estimation and bounce sampling is Veach's (not rederived here).

**Checked [checked].** The toy room of the research program (1.5 x 1.0 x 1.5 m, 3 x 2 x 3 cells of 0.5 m, 32 x 24 pixels; a triangle-mesh open box, a two-sided mirror, a glass sphere, a height-field water basin with no triangles, a fog cell holding a cube, the camera inside a fog cell, an area lamp). The reference is a global path tracer of the study (one primitive list, next-event estimation, the classical specular rule, per-class tallies; against an independent path tracer on the room without water and fog: \(+0.09\pm0.31\) %; with against without next-event estimation, six independent pairs at 4,096 / 8,192 samples a pixel: \(+0.08\pm0.12\) %).
- Traced against the reference, total \(+0.14\pm0.16\) % (pooled 6,144 samples a pixel against 22,528; three runs of 2,048 samples \(-0.21\pm0.27\), \(+0.35\pm0.27\), \(+0.04\pm0.27\) %), per class \(+0.27\pm0.38\), \(+0.02\pm0.16\), \(-0.21\pm0.15\), \(+0.25\pm0.14\) % (classes 0, 1, 2, \(\ge3\)). The errors are those of the picture total from the per-pixel errors of the channel sums; six more reference runs against the first spread by 0.23 % in the total and 0.64 % in class 0, as expected from those errors (0.24 % and 0.59 %), and K4's three runs spread by 0.53 % in class 3 against about 0.21 % expected. One pixel (looking through the fog-and-cube cell at the floor) at \(3\times10^5\) samples: classes 1, 2, 3 are 0.3221, 0.1718, 0.2443 against the reference's 0.3227, 0.1722, 0.2432.
- **With matched random numbers** (every random number keyed by what it decides: the path, the smoothing events so far, the sharp events since the last one, the purpose, the fog cell of a flight; Russian roulette off, paths cut after 24 smoothing events) the traced estimator is the reference estimator path by path: relative differences \(0\) (class 0), \(-1.7\times10^{-5}\pm1.4\times10^{-5}\), \(-1.0\times10^{-5}\pm2.8\times10^{-5}\), \(-1.4\times10^{-5}\pm1.3\times10^{-5}\) (classes 1, 2, \(\ge3\)), total \(-0.8\times10^{-5}\pm1.0\times10^{-5}\); the largest over four path sets of 16 samples a pixel is \(8.8\times10^{-5}\); in two of the four sets every pixel agrees to \(3\times10^{-7}\), in the other two a few paths part at a grazing hit or a boundary snap (largest single-pixel difference 13 % of a class's mean pixel). The resolution reached is about \(3\times10^{-5}\) of a class; the class offsets of the unmatched runs (up to 0.27 %) were noise.
- Content accesses from outside cell code: 0 in every run.
- The same estimator written with the cell form of the Markov step (K1: a walk in each cell, BSDF sampling only, no next-event estimation across cells) is also unbiased (\(+0.28\pm0.40\) %) and noisier for a small lamp (L1 noise 7.8 % against 2.8 % at equal samples).

**General form (hybrid).**
Let \(\mathcal C_s\) be any subset of cells whose \(M_c,s_c\) are replaced by stored \(M^h_c,s^h_c\); the others are realised by (C-STOCH).
A stored cell is entered by the walk as a Markov step: sample an input entry from the row of \(M_c^h\) (non-negative; \(\tau\) read as a transition probability) and multiply the throughput by the row sum, which is \(\le1\) by (A1).
By the Markov argument, **(HYB)** \(\mathbb E[\hat L]=\mathcal R\bigl(\sum_j\tilde{\mathcal A}^j\tilde s\bigr)\), with \(\mathcal R\) the read-out functional of (READ), \(\tilde M_c=M^h_c\), \(\tilde s_c=s_c^h\) on \(\mathcal C_s\), and \(\tilde M_c=M_c\), \(\tilde s_c=s_c\) elsewhere.
If \(\Vert(I-\mathcal A)^{-1}\Vert\le C_\Gamma\) and \(C_\Gamma\Vert(\tilde M-M)H\Vert<1\):

\[ \Vert\tilde y-y^{\ast}\Vert\le\frac{C_\Gamma\bigl(\Vert(\tilde M-M)Hy^{\ast}\Vert+\Vert\tilde s-s\Vert\bigr)}{1-C_\Gamma\Vert(\tilde M-M)H\Vert} \]

So the estimator is **unbiased up to the representation error of the stored operators**, and exactly unbiased when \(\mathcal C_s=\emptyset\) or the stored operators are exact (for example free passage and sharp branches).

**Checked [checked, hybrid].** Cells that are only a table, entered by row sampling, against the reference on the toy room: the pixels the camera does not look through a stored cell with agree to within \(\pm0.3\) % at the levels (P, D) = (4, 16), (16, 64), (64, 256) (\(-0.18\), \(+0.06\), \(+0.02\) %; \(-0.52\) % at (256, 1024), where the spread of these comparisons is about \(\pm0.3\) %); the pixels looking through them have the stored cell's bin blur, +7.07, +3.07, +0.36, -0.51 % for four stored cells beside the camera (389 pixels), shrinking as the bins refine. The stored table sampled with 64 samples a row at (16, 64) gives +4.38 % on those pixels against +3.07 % for the exact projection: the difference is the table's own sampling error. Outside accesses: 0.

**The field mode, end to end [checked].** Every cell's field form is the bin average of its own ray form: in each in-entry, one ray in each sub-cell of an \(l_p^2\) (position) by \(l_d^2\) (direction) lattice, jittered inside the sub-cell, \(\nu\)-uniform, pushed through the cell's own `trace` and `sample` until it leaves; \(F^{0}\) holds the exits that met no smoothing event inside the cell, \(F^{1}\) the rest; 393,216 rays a cell at every level (1,024, 64 and 4 an entry at 4 x 16, 16 x 64, 64 x 256); the generator is seeded by the cell's key alone, so a cell's form is a function of its own content and hashes bit-identical when rebuilt. The source is \(2^{21}\) lamp-end particles traced by `trace` to their first handle, whose cell's `deposit` walks the smoothed continuation to its exit (binned as \(b_1\), one smoothing event, and \(b_2\), more). The solve is \(u_1=F^0Hu_1+b_1\), \(u_2=FHu_2+F^1Hu_1+b_2\) (Jacobi to \(10^{-12}\), 12-15 and 101-102 iterations). Classes 0 and 1 are rays, class 1 with the first handle's next-event estimate plus the chain; classes \(\ge2\) by `read(h)`. The picture against the pooled reference (22,528 samples a pixel; both renders pooled, 8,192):

| level (P x D) | class 0 | class 1 | class 2 | class \(\ge3\) | total | bias of classes \(\ge2\), rms (2-se bound) | correlation length | position bin |
|---|---|---|---|---|---|---|---|---|
| 4 x 16 | +0.60 +- 0.20 % | -0.10 +- 0.08 % | -0.51 +- 0.07 % | -1.29 +- 0.05 % | -0.16 +- 0.08 % | 0.57 % (0.67 %) | 3.1 px | 3.2 px |
| 16 x 64 | same | same | +0.05 +- 0.07 % | -1.18 +- 0.05 % | -0.06 +- 0.08 % | 0.30 % (0.45 %) | 2.7 px | 1.6 px |
| 64 x 256 | same | same | -0.41 +- 0.07 % | -1.35 +- 0.05 % | -0.16 +- 0.08 % | 0.45 % (0.57 %) | 1.2 px | 0.8 px |

The bias is in per cent of the mean pixel; the position bin is in pixels at the median first-hit depth (1.13 m). Classes 0 and 1 are the same paths at every level (the reads draw no random numbers). The noise of one 4,096-sample render is 1.0-1.4 % of the mean pixel for classes \(\ge2\) and 4.2-4.4 % for the picture. The traced control has no bias part.
- The error of classes \(\ge2\) is a smooth bias at bin scale, not noise (autocorrelation 1/e at 3.1, 2.7 and 1.2 px).
- The class \(\ge3\) deficit of about 1.3 % at every level is a leak through the gap behind a wall: the walls stand 1 mm inside the room's outer cell faces, a field spread uniformly over a bin also puts light into that gap, and from there it leaves the room (0.24 % of the field's flux through the outer faces in one pass, the same at 4 x 16 and 16 x 64). It does not shrink as the bins refine: the share of edge bins (\(2/n\)) times the gap's share of an edge bin (\(1\,\mathrm{mm}/(h/n)\)) is \(2\,\mathrm{mm}/h\), independent of \(n\) [derivation]. With the walls 1 micrometre inside, class \(\ge3\) is \(+0.07\pm0.08\), \(+0.14\pm0.08\), \(-0.07\pm0.08\) %, class 2 is \(+0.10\), \(+0.69\), \(+0.44\) % (each \(\pm0.11\)), the total \(-0.21\), \(-0.11\), \(-0.19\) % (\(\pm0.15\)). This is the field-representation term \(P_hw^{\ast}-w^{\ast}\) of (ERR) for content closer to a cell face than one bin; it converges only when a bin boundary lies on the content.
- Class 2 is off by +0.1 to +0.7 % after the leak, not monotone over the three levels; the differences between levels are matched (same paths), so real differences of \(u_1\) (light smoothed once is bright and concentrated, and a read weights it with a kernel that is not constant inside a bin); not explained.
- The field's own Monte Carlo parts (rms in % of the mean pixel; deposit \(2^{21}\) particles / build's walks): 4 x 16: 0.04 % (2.4 px) / 0.08 % (1.9 px); 16 x 64: 0.08 % (0.9 px) / 0.22 % (0.9 px); 64 x 256: 0.22 % (0.7 px) / 0.77 % (0.7 px). At 64 x 256, four rays an entry and 1.2 particles an entry make the field's own noise larger than its bias: a consistent build at fine bins needs rays in proportion to the entries.

**One cell traced, the others field [checked, derivation].** T = the fog cell holding the grey cube, at the middle of the picture. A traced cell answers its own handles by `sample`; paths continue into the field cells and are read there.
- The other 17 cells' field forms, built again in the mixed set-up, hash bit-identical to the all-field build; T has no field form; the source \(b\) is bit-identical; the solution differs from the all-field one by \(1.8\times10^{-15}\) (relative, max over entries), the order of summation.
- With matched random numbers, classes 0 and 1 differ by exactly 0; the classes \(\ge2\) sums of paths whose first smoothing event lies in any other cell change by at most \(2.7\times10^{-15}\) relative; those whose first event lies in T change by 0.56 %; 538 of 768 pixels are unchanged to \(10^{-14}\).
- What a traced cell still owes the field around it: (1) `deposit`, its share of the source, the never-smoothed light first smoothed inside it, binned at its own exit; (2) its exit field from its in-field, \(P_hM_T(Hu)\), at every solve iteration, computed by pushing the in-field through its own walk with no stored form (equal to the stored product to \(1.8\times10^{-15}\), at 116 pushes = \(4.6\times10^{7}\) walks against \(3.9\times10^{5}\) once); (3) nothing for the reads of other cells, which read their own in-field, holding T's exit light. It no longer needs `read`.
- **Light leaving a traced cell re-enters the field at ITS exit.** The mark travels with the light, so T's smoothed exit light has \(\varsigma\ge1\) and is part of \(u\) on every boundary it crosses from T's exit on. Deferring the deposit to the next smoothing event elsewhere is exact only if every consumer carries that light as rays, which would make the field around T traced too. Checked: under the deferral \(u_N+r=u\) holds to \(7\times10^{-13}\) (nothing created or lost), but the field misses \(r=18.0\) % of the smoothed boundary flux (9.7 % on T's own exits) and the picture loses 5.6 % (15.3 % of the classes \(\ge2\)).
- The picture changes little: against the reference, the all-field run (c) is \(-0.16\pm0.14\) % in total, T traced (a, 8,192 samples a pixel) \(-0.37\pm0.14\) %, all traced (b) \(+0.14\pm0.16\) % (classes 2 and \(\ge3\): (c) \(-0.51\), \(-1.29\); (a) \(-0.42\), \(-1.23\); (b) \(-0.21\), \(+0.25\) %). The matched difference (a) - (c) at 2,048 samples is \(+0.11\) % in class \(\ge3\) (toward the reference) and \(-0.12\) % in class 2 (away), \(+0.01\) % of the picture. The reason is structural: T's handles carry 10.6 % of the classes \(\ge2\) light, and a path continued from T by `sample` still reads the field at the next field cell it reaches, so switching T removes only the error of reading the field at T's own handles; the field's deficit stays in every read made elsewhere. To bring a picture to (b) the cells must be switched where the field's error enters, here every cell whose faces lie behind a wall.

**Counts of one frame from scratch [checked; counts only, never run time].** Units: brute-force ray-primitive tests (a cell tests its own content; the reference tests the whole scene), solve multiply-adds (iterations x nnz x 3 channels), field look-ups.
- The consistent build is the same at every level: 393,216 walks a cell, \(7.08\times10^{6}\) walks, \(1.28\times10^{7}\) segments and \(4.93\times10^{7}\) tests in all 18 cells; about 8 times the line tests of today's patch table; it has no representation floor of its own (the patch table's is 3 to 70 %), and its Monte Carlo noise grows as the rays an entry fall (0.08, 0.22, 0.77 % of the mean pixel). The deposit is \(2^{21}\) particles, \(1.02\times10^{7}\) segments, \(3.85\times10^{7}\) tests.
- Entries (18 cells), nnz, solve (14 + 101 iterations; 12 + 101 at 64 x 256): 6,912, \(4.3\times10^{5}\), \(1.5\times10^{8}\) multiply-adds at 4 x 16; 110,592, \(3.8\times10^{6}\), \(1.3\times10^{9}\) at 16 x 64; 1,769,472, \(6.5\times10^{6}\), \(2.2\times10^{9}\) at 64 x 256; values in memory \(1.3\times10^{6}\), \(1.2\times10^{7}\), \(3.0\times10^{7}\).
- A path: field mode 33.6 tests, 6.8 segments, 0.97 reads, 4.9 `trace`, 1.6 `sample`, 1.6 `connect`, 3.9 hand-overs, 2.0 shadow hand-overs; K4 traced 75.6 tests (6.9 hand-overs and 7.1 shadow hand-overs); the reference 328 (brute force against all 30 primitives). Per-pixel noise at 1 sample, relative to the mean pixel: 276 % (field), 288 % (traced), 289 % (reference); class 0, which the three share, dominates it.
- A pixel read in the field mode: \(n_x\) hand-overs (2.8 cells crossed per camera ray, measured), plus one cell's own intersection cost, plus one `read` row of 238 face entries (139 hold 90 % of the weight, 202 hold 99 %) plus one next-event estimate: about 270 operations, against about \(4.4\times10^{3}\) for a 256-line gather through a global structure (model: \(c_x(T)=2\log_2T+4\)).
- Equal error (rms over pixels relative to the mean pixel; the field mode's bias is that of classes \(\ge2\)); field mode at 16 x 64 (bias 0.30 %) | K4 traced | reference: 4 %: \(4.8\times10^{3}\) samples, \(2.1\times10^{8}\) tests + \(1.3\times10^{9}\) multiply-adds + \(3.6\times10^{6}\) reads | \(5.2\times10^{3}\), \(3.0\times10^{8}\) tests | \(1.3\times10^{9}\) tests; 2 %: \(2.0\times10^{4}\), \(5.9\times10^{8}\) tests + \(1.3\times10^{9}\) + \(1.5\times10^{7}\) reads | \(1.2\times10^{9}\) | \(5.3\times10^{9}\); 1 %: \(8.4\times10^{4}\), \(2.3\times10^{9}\) tests + \(1.3\times10^{9}\) + \(6.2\times10^{7}\) reads | \(4.8\times10^{9}\) | \(2.1\times10^{10}\); 0.5 %: \(4.8\times10^{5}\), \(1.3\times10^{10}\) tests + \(1.3\times10^{9}\) + \(3.6\times10^{8}\) reads | \(1.9\times10^{10}\) | \(8.4\times10^{10}\). At 4 x 16 (bias 0.57 %) 0.5 % is below the floor; at 64 x 256 (bias 0.45 %) it needs \(1.6\times10^{6}\) samples. The field mode's gain over K4 traced is the shorter path, about 2.2 times in tests, eaten at large errors by its fixed cost (the solve's multiply-adds at fine levels) and at small ones by its bias floor; the factor of about 4 against the reference comes from the cells' local tests, not from the field.

## 8. NUMERICAL CONSISTENCY  [argument, not a proof]

**8.1 Setting.**
Work in \(L^1(\nu)\) (flux).
By (C3), \(\Vert\mathcal Q\Vert_{1\to1}\le1\); (A2) gives a contraction after finitely many steps; \(P_h\) has norm 1 and \(P_h\to I\) strongly.
With \(\mathcal Q\) of (EXT-SYS) (or \(\mathcal A\) for an interface-only scheme), \(w^{\ast}=(I-\mathcal Q)^{-1}\tilde b\), and the discrete problem is

**(DISC)** \[ (I-\mathcal Q_h)w_h=P_h\tilde b,\qquad\mathcal Q_h=P_h\mathcal QP_h \]

For a response \(R=M_c\) in the interface-only case, \(R_h=P_hRP_h\).
If the bins of the two sides of a face do not align, \(P_h\) on the two sides are different projections and \(\mathcal Q_h=P_{\mathrm{out}}\mathcal QP_{\mathrm{in}}\); the argument is unchanged.

**8.2 The four error classes.**
Let \(\hat w\) be what a renderer returns.
By telescoping,

**(ERR)** \[ \hat w-w^{\ast}=\underbrace{(\hat w-\hat w_n)}_{\text{stochastic}}+\underbrace{(\hat w_n-\hat w_q)}_{\text{solver}}+\underbrace{(\hat w_q-w_h)}_{\text{quadrature}}+\underbrace{(w_h-P_hw^{\ast})}_{\text{representation of the operator}}+\underbrace{(P_hw^{\ast}-w^{\ast})}_{\text{representation of the field}} \]

Definitions: \(w^{\ast}\) the exact solution; \(w_h\) the solution of (DISC) with exact bin integrals;
\(\hat w_q\): the exact solution of the same system with the *quadrature* blocks (lines of spacing \(\delta\), \(4\times4\times256\) empty-cell lines, 256 lamp points, \(K=256\) read directions), computed deterministically.
\(\hat w_n\): its iteration truncated after \(n\) rounds. \(\hat w\): the realisation with the random parts (particles, shifted strata) sampled.
- **Representation** (field and operator): a bias set by the bin size; the two terms are \((I-P_h)\) acting on the field and on the operator (the latter is the right side of (GALID)).
- **Quadrature**: a bias from the finite lines, rays and samples that build \(\mathcal Q_h\) and the read-out; zero in the limit of dense lines for pieces with null boundary (Riemann sums of indicator functions).
- **Solver**: the truncation \(\Vert\mathcal Q_q^n\Vert\) of the iteration (\(\mathcal Q_q\): the quadrature operator), controlled by the stop rule (estimate \(h_nr_n/(1-r_n)\), tested every second round because \(T\) has an eigenvalue pair of opposite signs, old 2.9).
- **Stochastic**: zero-mean variance of the sampled parts (particles, random shifts, and the whole error of a path tracer), \(O(1/N)\).
Implementation faults are not in this list.

**8.3 The projection argument.**
*Identity [exact]:* \(w^{\ast}=\mathcal Qw^{\ast}+\tilde b\) gives \(P_hw^{\ast}-\mathcal Q_hP_hw^{\ast}=P_h\tilde b+P_h\mathcal Q(I-P_h)w^{\ast}\) (use \(P_hP_h=P_h\)); subtracting (DISC):

**(GALID)** \[ w_h-P_hw^{\ast}=-(I-\mathcal Q_h)^{-1}P_h\mathcal Q(I-P_h)w^{\ast},\qquad\Vert w_h-P_hw^{\ast}\Vert_{1}\le C_h\,\Vert\mathcal Q(I-P_h)w^{\ast}\Vert_{1} \]

*Claim [argument]:* \(w_h-P_hw^{\ast}\to0\) in \(L^1(\nu)\) when the bins are refined, hence \(w_h\to w^{\ast}\), under **(A7) stability**: \(C_h:=\Vert(I-\mathcal Q_h)^{-1}\Vert_{1\to1}\le C<\infty\) uniformly in \(h\).
The right side tends to zero because \(\mathcal Q\) is a fixed bounded operator and \((I-P_h)w^{\ast}\to0\) strongly.
Notes.
- (i) \(\mathcal Q\) is **not compact** (it contains free passage, a relabelling), so the collectively compact theory (Anselone) does not apply. The argument uses only consistency **at the one solution** \(w^{\ast}\), not norm convergence \(\mathcal Q_h\to\mathcal Q\), which is false.
- (ii) (A7) is a statement of the type of (A2) for the discrete operator. \(\mathcal Q_h\) is non-negative and flux-sub-stochastic (columns of \(\tau\) sum to 1; the columns of \(B^h\) sum to \(\rho\le1\)). A uniform bound follows if the loss per \(n_1\) discrete steps is bounded below uniformly in \(h\), which holds when the number of discrete free-passage steps between scatterings is bounded uniformly in \(h\). The old page measures \(\lambda_1(T)=0.757\) to \(0.794\) at one resolution only (old 2.9); that is **not** a proof of (A7).
- (iii) **Discontinuities.** Visibility makes \(w^{\ast}\) discontinuous along edges (shadow edges, silhouettes). Then \((I-P_h)w^{\ast}\to0\) holds in \(L^1\) and \(L^2\) (for \(w^{\ast}\) of bounded variation the rate is \(O(h)\) in \(L^1\): expected, not shown here), **not in \(L^\infty\)**: at a jump of size \(O(1)\) on a strip of width \(O(h)\) there is no uniform pointwise bound. Bounded read-out functionals (pixel-footprint averages, bounded \(W\)) converge anyway, as integrals against bounded weights.
- (iv) The solver class obeys \(\Vert\hat w_n-\hat w_q\Vert\le\Vert\mathcal Q_q^n\Vert\,\Vert\hat w_q\Vert\); if \(\Vert\mathcal Q_q^2\Vert\le r^2<1\) the tail after \(n\) rounds is bounded by a multiple of \(h_nr/(1-r)\). The old stop rule is a heuristic of that kind, not a theorem.

**8.4 Assumptions summary.**
(A1)-(A5); the flux norm \(L^1(\nu)\); \(P_h\) piecewise-constant averages on conforming bin families; (A7); quadrature that is a Riemann sum on pieces with null boundary; independent unbiased random parts.
Convergence is claimed in an integral norm for \(L_{\mathrm{pix}}\), not uniformly.
**Not claimed:** a rate, a uniform bound, joint refinement of bins, lines and patches (no experiment does this), any bound on the worst-case cost.

**8.5 Measured refinements the old page has (sections only; numbers stay in their sections).**
- *Field and operator representation:* 2.5.9 (material matrix against roughness for \(D=64,256,1024\)); 3.2.2 (tables carried to convergence, middle against read-out); 3.2.3 (gather directions \(64/256/1024\)); 3.11.6 and 3.11.7 (how surfaces and faces hold smooth light: error against unknowns and coefficients); 3.7.2 (rough reflection: error against rays); 4.1.6 (the representation floor of BOLT, which more samples do not remove).
- *Quadrature:* 3.11.8 (error against line density); 3.2.6 (area sampling at the camera end); 3.6.3 (error against particle count).
- *Solver and contraction:* 2.9 and 4.1.8 (rounds, \(\lambda_1\), two-level solve); 3.1.1 (per-bounce loss; rounds follow \(1/(1-\rho)\)).
- *Energy:* 3.1.1, 3.6.6.
- *Stochastic:* 3.6.3, 3.2.6; the baseline path tracer's own noise, 4.1.3 (a baseline check only).
- *Path ownership:* 3.6.1, 3.10.1, 3.10.2.

**Field mode, three bin levels (cell-contract study, 6.4 and 7):** the field representation and the build's quadrature were refined at a fixed ray budget (393,216 rays a cell): the bias of classes \(\ge2\) is 0.57, 0.30 and 0.45 % of the mean pixel at 4 x 16, 16 x 64 and 64 x 256, and the build's own noise grows as the rays an entry fall (0.08, 0.22, 0.77 %). Content closer to a cell face than one bin gives a representation error of the field that does not fall with refinement (the leak of 7); it falls only when a bin boundary lies on the content.

**Open:** a joint refinement of the whole frame toward the path tracer's limit, with rays in proportion to the entries; separation of discretisation, variance and solver error on one frame; a check that BOLT with all cells sampled equals a path tracer **in the renderer and on a scene of an artist's triangles** (done on a toy room of the research program, and in the renderer for diffuse cells on the dining scene, section 7); a test of (A7); the remedies of the leak (a cell declares which part of each face its interior reaches, or bin boundaries are placed on the content), untried; mid roughness; a noisy field form inside the iterative solve.

## 9. TWO CARRIERS IN GENERAL, THE ONE ERROR OF THE FIELD, THE READ BY CARRIERS  [exact where marked]

Section 6.4 cuts the light by its first smoothing event. That cut is one case of a statement that needs no kind of event at all.

**9.1 Any split a cell gives is exact [exact].**
The light on the faces is carried in two forms, lines \(u_R\) and the field \(u_F\).
Each cell gives two splits of its own operator into non-negative parts, one for light that arrives as lines and one for light that arrives as field:

**(SPLIT)** \[ M_c=R_c^{1}+F_c^{1}\ \ (\text{lines in}),\qquad M_c=R_c^{2}+F_c^{2}\ \ (\text{field in}),\qquad R_c^{i},F_c^{i}\ge0,\qquad s_c=s_{R,c}+s_{F,c},\ \ s_{R,c},s_{F,c}\ge0 \]

\(R\) is what leaves the cell as lines, \(F\) what leaves it as field. The system is

**(TWO)** \[ u_R=R^{1}Hu_R+R^{2}Hu_F+s_R,\qquad u_F=F^{1}Hu_R+F^{2}Hu_F+s_F \]

*Claim.* Under (A1)-(A5), (TWO) has a unique non-negative solution and \(u_R+u_F=y^{\ast}\), the solution of (CELL), whatever the splits.
*Proof.* Adding the two equations gives \(u_R+u_F=MH(u_R+u_F)+s\), that is (CELL), whose solution is unique (Theorem 3a).
Existence: iterate (TWO) from zero; every term is non-negative and the sum of the two components of the \(n\)-th term is \((MH)^{n}s\), so each component is dominated by the convergent series of (CELL). \(\square\)

Eliminating the lines:

**(ELIM)** \[ u_F=\mathcal A_Fu_F+b,\qquad \mathcal A_F=\bigl[F^{2}+F^{1}H(I-R^{1}H)^{-1}R^{2}\bigr]H,\qquad b=s_F+F^{1}H(I-R^{1}H)^{-1}s_R \]

\((I-R^{1}H)^{-1}\) is light that stays a line through any number of cells; \(F^{1}\) is where a cell writes it into the field; \(R^{2}\) is field light that a cell sends on as lines.
(CARRY) is the case \(R^{2}=0\), \(R^{1}=M^{S}\), \(F^{1}=M^{R}\), \(F^{2}=M\). All parts \(F\): the field alone. All parts \(R\): section 7.
*The split of a density by its width.* Any non-negative split is exact; which split is GOOD is decided by scale. A part of the response with a density, at one event, spreads its mass over a solid angle \(\Omega\) of the leaving directions (the reciprocal of the mean of its density over the draws that the density itself distributes, which is the integral of the density's square: the law's own, no length and no parameter). The field holds the light of an element as one number a direction square of projected measure \(\pi/K^{2}\): a quadrature of the arriving light by squares represents the integrand only where the integrand is at least about a square wide. The comparison is of PROJECTED measures: \(\Omega\,\bar c\) against \(\pi/K^{2}\), \(\bar c\) the density-weighted mean cosine of the lobe's directions with the side's normal (a square away from the normal covers more solid angle than its projected measure). So the part with \(\Omega\,\bar c\ge\pi/K^{2}\) is \(F\): its error is the representation's, second order when the squares are read through the tent between their centres (linear in direction), and the same weights transposed are where the light that arrives is written. The part with \(\Omega\,\bar c<\pi/K^{2}\) is \(R\): a quadrature of the response by squares would read the square's mean (the lobe's image lost, a jump where the direction crosses a border), so its regular lattice of the law's own numbers goes on as lines, each carrying its share of the lobe's mass, and meets the sources as lines do (a source held by regular points is itself a quadrature, valid only where the lobe is wider than the points' angular spacing). The two parts are the two blocks of ONE response, \(R+F=M\): their sum is the law, and the energy is the same.
**The framework holds no event and no kind of event.** A split is a cell's answer: to a line, lines with weights and a row of weights on the field; to the field, a block that stays field and a part that leaves as lines. It is a property of the cell's content and of its own bins, not of its neighbours and not of the lamp; the framework asks only that the parts are non-negative and sum to the operator.
The split at an exit holds for a private unknown's exit as for a line's: the light that a cell's private unknown holds leaves it through the out-entries as the field (a share `1 - r_o` of the column of its table) and as the light itself (the share `r_o`, lines from the true points and directions of the leaving light, carried through the cells until a cell's answer writes them in a row); the two shares sum to the whole exit, so any `r_o` in [0, 1] is exact.

**9.2 Discretised, the field has one error [exact].**
The field holds one value an entry (\(P_h\)); lines are not discretised. The discrete problem is \(u_h=P_h\mathcal A_Fu_h+P_hb\). Subtracting \(P_hu_F^{\ast}=P_h\mathcal A_FP_hu_F^{\ast}+P_h\mathcal A_F(I-P_h)u_F^{\ast}+P_hb\):

**(ONE)** \[ u_h-P_hu_F^{\ast}=-(I-P_h\mathcal A_F)^{-1}\,P_h\mathcal A_F\,(I-P_h)\,u_F^{\ast} \]

With \(k\) the kernel of \(\bigl[F^{2}+F^{1}H(I-R^{1}H)^{-1}R^{2}\bigr]\), the driving term at an out-ray \(r'\) is

**(COV)** \[ \bigl(\mathcal A_F(I-P_h)u_F^{\ast}\bigr)(r')=\sum_{E}\int_{E}\bigl(k(r'\leftarrow r)-\bar k_E(r')\bigr)\bigl(u_F^{\ast}(r)-\bar u_E\bigr)\,d\nu(r) \]

the covariance, INSIDE each entry \(E\), of the field-carried light with the response of the cell that receives it (bars: means over \(E\)). This is (GALID) for (TWO); its class is the representation of 8.2.
- It is the only error of the solve beside the quadrature, the solver and the stochastic classes.
- It is zero when, in every entry, the field-carried light or the receiving response is uniform: uniform is SUFFICIENT, not necessary. The exact condition is that the component of the light the projection drops lies in the null space of the target's response (the target sees nothing of what the entry's mean hides). Two non-uniform quantities can be orthogonal: four sub-cells of equal measure, light \((2,2,0,0)\), response \((1,0,1,0)\): the covariance is \(\tfrac14\sum_s u_sk_s-\bar u\bar k=\tfrac12-1\cdot\tfrac12=0\), and several targets can be orthogonal at once (another target takes the complement). So (COV) stands, and its zero is this condition, not uniformity.
- At fixed bins it lessens only when a cell gives more of its light to lines (its own splits), or when a bin rule makes the light or the response uniform inside an entry. No rule of the framework removes it. Its size may be estimated (the difference of neighbouring entries is its first order) and reported.

*The first-moment form.* Expand only the LIGHT in an element \(E\): \(u(r)=u_E+g_E\cdot(r-r_E)\) inside \(E\), with \(r_E\) the mean place of the lines the element sends (the measure's first moment about it vanishes). The response \(k_t\) of a target \(t\) is assumed nothing: it may vary on the element's own scale, which is where a corner, an edge or a contact puts it. Then \(\int_E(k_t-\bar k_t)(u-\bar u)\,d\nu=M_{tE}\cdot g_E\) with the response's first moment in the element \(M_{tE}=\int_Ek_t(r)\,(r-r_E)\,d\nu\), a vector with one component for each axis of \(E\) (two of position, and two of direction for an entry). The driving term is \(c_t=\sum_E M_{tE}\cdot g_E\) and the solve's own equation \(e=Te-c\) gives the fixed point \(u_h^{(2)}=u_h+(I-T)^{-1}c\): where the light is regular enough in the element (the slope \(g_E\) is accurate to the order claimed, the second differences of the light are bounded in it, and the iteration \(e=Te-c\) is stable) the error is then the second difference of the light and the first moment's own remainder, second order in the element, and the first-order bias at corners and contacts that comes from the RESPONSE varying on the element's scale is removed. This is NOT promised at an edge where two surfaces meet: there the light is not a linear function of the place. For two infinite diffuse walls at a right angle, uniform along the edge, the light near the edge has the local mode \(x^{\alpha}\) in the distance \(x\) from it, with \(\alpha\) the root of \(\sqrt{\rho_1\rho_2}\,C(\alpha)=1\), \(C(\alpha)=B(1+\tfrac\alpha2,\tfrac{1-\alpha}2)/4\) (\(\alpha\approx0.673\) for \(\rho_1=\rho_2=0.7\)): a power that depends on the albedos and is not an integer, so a linear expansion leaves a bias of order \(h^{\alpha}\) in the first elements, and the second order of the correction is not claimed there. Since \(\int_E(r-r_E)\,d\nu=0\), the moments of all the targets of \(E\), the sink included, add to zero: the correction moves light between targets and makes none. Where the light jumps inside \(E\) (a shadow's edge across a piece) no slope exists: the jump is the lines' work, and the MONOTONE limiter cuts it: the slope is scaled (one scale for the three channels) by the largest factor in \([0,1]\) for which the linear light over \(E\) stays within the range of the values of \(E\) and of the neighbours the slope is taken from (a linear field is not limited, a plateau beside a jump has slope 0, and where the values are non-negative the light stays non-negative).

**9.3 The read by carriers [exact].**
The pixel is \(\langle\psi,y^{\ast}\rangle\) with \(y^{\ast}=u_R+u_F\). The read may expand \(y\) by ANY non-negative split \(M=R+F\) of each cell (it need not be the solve's, because it is \(y\) that is expanded):

**(READ2)** \[ y=s+RHy+FHu_F+FHu_R \]

- \(s\): the source the line sees. \(RHy\): the cell turns the camera's line into lines; the same question goes to the next cell.
- \(FHu_F\): the line ends on a row of weights and reads the FIELD-carried arrival: a look-up, weights times the solution.
- The sources' emission term: the solved field holds ALL the light (the sources' first flight too), so an event whose arrival is read from the field takes nothing else; an event the weight is pushed through (9.3.1) takes the emission term itself, in the line form: a regular source's visibility map, or a connection from the event's side. These are quadratures of one integral.
Every arrival is in exactly one term, so there is no gap and no double count. This replaces the classes by the number of smoothing events of (ACCT).
The look-up errs by (COV) with the row's weights in the place of \(k\): the covariance, inside each entry, of the reader's weights with the light. Reading through a reconstruction, a convex combination of the values of neighbouring entries of one part (non-negative weights that sum to one, in position and in direction), keeps a constant a constant and never reads above the largest value; it changes the representation term of the read only.

**9.3.1 The read as a functional of the light, and its expansion [exact; the count of the expansion is a knob].**
The picture is a linear functional of the light: \(I_p=\langle W_p,L\rangle\), \(W_p\) the pixel's beam (the weight of its lines). With \(L=L_e+TL\) the transport \(T\) may be moved to the weight's side (\(T^{\ast}\) its adjoint):

**(PUSH)** \[ I_p=\sum_{j<k}\langle (T^{\ast})^{j}W_p,\;L_e\rangle+\langle (T^{\ast})^{k}W_p,\;L\rangle . \]

The count \(k\) is the read's EXPANSION COUNT, a knob. For the exact expansion, or a quadrature of each event that itself converges, \(k\to\infty\) is path tracing. With a FIXED lattice of directions the limit is the fixed point of the DISCRETISED operator: with \(T_q\) the operator of that quadrature, \(\delta_q=b_q+T_qL-L\) its defect on the true light and \(U\) the terminal value, \(L_k-L=T_q^{k}(U-L)+\sum_{j<k}T_q^{j}\delta_q\); the first term vanishes where \(T_q\) contracts, the second does not (its limit is \((I-T_q)^{-1}\delta_q\)): a small bright spot that always falls between the nodes is not recovered however large \(k\) is (and \(T\) here is the operator with the chain of sharp events eliminated, not the per-event one, since the count does not count them); \(k=0\) pairs the pixel's point weight with the discrete solution (the raster alone: it shows the shapes of the bins and the patches); for \(k\ge1\) the pixel's weight has gone through \(k\) INTEGRATING events before any solved value is read. An event that only turns a line (a mirror's or glass's branch, a narrow lobe's line) does not count: the line goes on until an integrating event. The discrete solution is paired ONLY with a weight pushed at least once, AT THE PIXEL's OWN POINT (never first projected on a patch): the solve's out side is a projection (\(\Pi\)), and a weight that has not been integrated would meet the projection's error where it is largest (the covariance of 9.2 inside an element).
In the framework's words: the camera is a lighting cell whose bins are pixels and the picture is its in-light; the read is the neighbouring cell's block "field in, rays out" evaluated at the camera's own point, \(I=Ms+MAEu\), against the solve's \(\Pi AEu\) (the same \(A\), the out side not projected). Narrow light (a lamp's pencils) is paired with the pushed weight by the lamp end's maps at the camera's point, and by the landed light the solve holds, everywhere, under an integral.
The quality knobs are five: the bins; the SPACE line counts (what the operators and the solve draw); the solve's iterations; the expansion count \(k\); the PIXEL line counts. A set of regular lines along ONE direction is a raster, never followed one by one: the first push is where lines are first needed, and it is taken by a fixed lattice of directions, the same nodes for every pixel, so that all the lines of one node are parallel and one raster of the scene along that direction holds the end points of the lines of every pixel. At a point \(x\) of an integrating event of cell \(c\):

**(GATHER)** \[ \int_{S^2} f_c(x;\omega)\cos\theta\,B(x+t\omega,\omega)\,d\omega\;\approx\;\sum_{d} w_c(x,d)\,B(y_d,d),\qquad w_c(x,d)=m_c\,\frac{\rho_c(x,d)\,\Delta\Omega_d}{\sum_{d'}\rho_c(x,d')\,\Delta\Omega_{d'}} \]

with \(\rho_c(x,d)\) the density of the cell's field-law line toward \(d\) (the cell's own answer), \(m_c\) the mass of that line (the weight it carries, summed over its directions), \(\Delta\Omega_d\) the exact solid angle of the node, \(y_d\) the first surface fragment beyond \(x\) along \(d\), and \(B(y,d)\) the solved light that leaves \(y\) toward \(-d\) (the read's own answer at an event: the cell's row on the solution, the landed light, the emission). The weights are normalised so that the lattice's sum is the line's mass exactly: the lattice is a quadrature whose sum is made exact. The expansion count is a number of passes over the fragments: \(B_1\) is the answer on the solution, \(B_{k+1}(y)=\text{emission}+\text{landed}+\sum_d w_c(y,d)\,B_k(y_d)\); never a tree of lines.

**9.4 What the error is predicted to be [argument; the identity is exact].**
An artifact of a picture is a term of 8.2 seen; each term has a predicted size, and a picture is right when its difference from the reference lies inside the sum of them.

*The fixed bias and its order.* The error of a picture is a FIXED bias (the field's: what one value an element cannot hold) plus the RANDOM deviation of whatever is drawn; so it is a range: a centre and a width, by pixel.
By (ONE) the field's error obeys the solve's own equation with the driving term (COV): for a target \(t\) and a source element \(E\), \(\int_E(k_t-\bar k_{tE})(u-\bar u_E)\,d\nu\). Its ORDER in the element's size \(h\) follows from how the two factors vary inside \(E\): the light varies by \(O(h)\) where it is smooth; the response \(k_t\) varies by \(O(h)\) where the target is far against \(h\), and by \(O(1)\) where the target is as near as \(h\) itself (the two sides of a corner, a contact, the edge of a part). So the term is SECOND order in the interior and FIRST order along corners, contacts and edges; where the light itself jumps inside an element (a shadow's edge) it is first order too. A read of one value an element errs by \((I-P)u\) at the pixel's point: first order; through a continuous reconstruction, second order inside a part and first order at the part's edge unless the reconstruction is continued linearly there.
No expansion of the response gives the centre (the response is not smooth on the element's scale exactly where the term is largest; a form that integrates by parts as if it were is wrong there). Two forms hold. (i) The first-moment form of 9.2: expand the light alone, \(u=\bar u_E+g_E\cdot(x-\bar x_E)\), and the term is \(M_{tE}\cdot g_E\) with \(M_{tE}=\int_E k_t(x)(x-\bar x_E)\,d\nu\), the response's first moment in the element, made by the same lines as the table; added to the solve it removes the first-order term where the light is regular enough (9.2: not at an edge where two surfaces meet), it does not predict it. (ii) Refinement, for a picture as it is:

**(RICH)** \[ \text{bias}_j(h)\;\approx\;f_p\,\bigl(I_j(h)-I_j(h/2)\bigr),\qquad f_p=\frac{1}{1-2^{-p}}\quad(f_1=2,\; f_2=4/3) \]

with \(I_j(h)\) the pixel at elements of size \(h\) and \(p\) the order at that pixel; where the order is not known the centre lies between the two.
The width. Whatever is keyed (a drawn line, a chain's sample, a lattice's keyed shift) gives each pixel a deviation of mean zero between runs; its standard deviation is estimated from \(R\) runs of different keys. A lattice with a FIXED shift gives a fixed deviation that no run sees: it belongs to the centre. The reference has its own.
The test. For pixel \(j\), with \(m_j\) the mean of the \(R\) runs, \(v_j\) their sample variance, \(r_j\) the reference and \(\sigma_{r,j}\) its standard error:

**(Z)** \[ z_j=\frac{m_j-r_j-\text{bias}_j}{\sqrt{v_j/R+\sigma_{r,j}^{2}}} \]

(with the variance of the refinement's own runs added when the centre is (RICH)). If the prediction holds, \(z\) over the pixels follows Student's distribution of the runs' degrees of freedom: the shares inside one, two and three are held against that distribution's, not against a fixed percentage.

*Versions of one form, and what is judged.* A valid form has many numerical versions; they converge to the same thing, at different orders and with errors of different SHAPE. A version that holds a continuous quantity as one value an element (order one) puts a jump of size \(h\vert\nabla q\vert\) on every element's boundary: the picture shows the discretisation itself (steps, squares, outlines). A version that holds it continuously and linearly inside an element (order two) leaves a smooth deviation. So the version is chosen by its order and the shape of its error, and the two requirements (to look right at a low cost; to converge faster than a method whose error falls as the cost to the power \(-1/2\)) are one. The condition is smoothness inside the element: a true discontinuity is never interpolated across; its place is given by lines (a raster where they are regular), and what is interpolated is the quantity on each side, or the edge's position itself. Example, the penumbra of a source held as \(K\) pencils (directions of a sky, points of an emitter), \(E(x)=\sum_k w_kL_kv_k(x)\): with \(v_k\in\{0,1\}\) it is \(K\) steps (order one in the node's size); a node of angular extent \(\Delta_k\) moves its shadow's edge on the receiver by \(d_b\,\delta\) for a turn \(\delta\) (\(d_b\) from the blocker to the point), so the visible share of the node is

**(PEN)** \[ v_k(x)=\operatorname{clamp}\Bigl(\tfrac12+\frac{s_k(x)}{d_b\,\Delta_k},\,0,\,1\Bigr) \]

with \(s_k\) the signed distance from \(x\) to pencil \(k\)'s shadow edge across it (for points of spacing \(a\) on an emitter the ramp's width is \(a\,(d_x-d_b)/d_b\)): each hard edge becomes the ramp of that node's own penumbra, the ramps of neighbouring nodes join, the sum is continuous and of order two for one straight edge inside the ramp. A picture's error is read in this order: structure that is not in the scene and moves with the discretisation, and light whose amount is plainly wrong: none allowed; a plausible shape that is inexact: listed; high-frequency deviation: last.

*How the terms change.*
- **Bins.** In an entry of size \(h\) where light and response are both smooth, each varies by \(O(h)\), so the entry's covariance is \(O(h^{2})\) of its flux and the field's term falls as \(h^{2}\): four times smaller at half the size. Where a jump of the light and a jump of the response lie in the SAME entries (a shadow's edge along the silhouette of what receives it), those entries hold \(O(1)\cdot O(1)\) and are a share \(O(h)\) of the face: first order, two times smaller at half the size. Where only one of the two jumps, the term stays second order. The same holds in direction with the size of a square. The read's own term follows the same rule with the row's weights in the place of the response.
- **Lines that are drawn** (a stochastic part: a source's lines, a chain's samples): the standard error, falling as \(N^{-1/2}\); it has no outline of a bin.
- **Regular lines of a table** (the quadrature): each value is the measure of a set counted by a lattice; its error is bounded by the lattice's cells that the set's boundary crosses, falls as the lines grow and has no sign in the mean of many values; no rate is claimed beyond the bound.
- **A kind's inner projection** ((REL)): the same covariance on the kind's own patches; it follows the rule of the bins with the patch's size.
What is OUTSIDE the sum of these predictions, or does not change with the bins and the lines as above, is a fault of the code.

**9.5 A medium in the mathematical form [exact for a homogeneous medium; the tables are a quadrature].**
A region may be filled by a homogeneous medium: extinction \(\sigma_t\), albedo \(\varpi\) (a colour each), phase function \(p\). Nothing new is needed: the medium is content whose events lie ALONG a line instead of at a point of a surface, and (EXT-SYS), (TAU), (SPLIT) hold with the volume's elements beside the patches.

*States.* The region's own lattice cuts the medium into boxes \(b\). A box has arriving and leaving states like a patch side. Its state measure is the measure of collisions in it, \(\nu(b)=4\pi\,\sigma_t\,\vert b\vert\), \(\vert b\vert\) the volume of the box's FREE SPACE (the lattice cell less the opaque matter of the content: light travels and collides nowhere else), the boxes together covering the medium's free space (one number where the phase function is isotropic: the scattered light leaves uniform over the sphere, as a Lambert side leaves uniform over the hemisphere; direction squares over the sphere otherwise).

*The geometry's tables, by the same lines.* A line of weight \(w\) (one of the regular lines of the whole cell by which the tables of (TAU) are made) that travels in the medium from path length \(0\) collides in \([t,t+dt]\) with the measure \(w\,\sigma_te^{-\sigma_tt}dt\) and passes a length \(L\) uncollided with \(w\,e^{-\sigma_tL}\). So, for a line that crosses box \(b\) over \([t_1,t_2]\) and box \(b'\) over \([t_3,t_4]\), \(t_2\le t_3\), and meets a surface or a face at \(t_e\):

**(VOL)** \[ G[b,\text{start}]=w\,(e^{-\sigma_tt_1}-e^{-\sigma_tt_2}),\qquad G[b',b]=w\,(e^{\sigma_tt_2}-e^{\sigma_tt_1})(e^{-\sigma_tt_3}-e^{-\sigma_tt_4}),\qquad G[\text{end},b]=w\,e^{-\sigma_tt_e}(e^{\sigma_tt_2}-e^{\sigma_tt_1}) \]

and \(G[\text{end},\text{start}]=w\,e^{-\sigma_tt_e}\); a box with itself likewise (the flights that start and collide in the same box). Each is the measure of the flights between two states along that line, in closed form; each is symmetric in its two ends (the reversed line gives the same number), so every segment is counted for both ends as for surfaces, the columns sum to one exactly (\(1-e^{-\sigma_tL}\) collided plus \(e^{-\sigma_tL}\) passed), and the tables are reciprocal in the quadrature's own measure. A closed solid displaces the medium: inside it the region's medium does not exist (a gap there is a flight with no attenuation and no collision, the boxes' volumes leave it out, the collisions' source lives only in the medium's own intervals; the solid's own medium, if it has one, is the law's); a thin sheet changes nothing, a reflection keeps the medium and only a transmission through the surface changes it. Surfaces inside the medium are patches as before; a gap between two crossings is weighted by its own \(e^{-\sigma_t\cdot}\).

*The response.* A collision scatters the share \(\varpi\) with the phase function and absorbs the rest. The phase function has a density and no branch: the box's matrix is \(B=\varpi\,p\) averaged over its states (isotropic: rank one, one unknown a box). The medium's branch is the PASSAGE: light that crosses uncollided, with the weight \(e^{-\sigma_tL}\).

*The splits (9.1).* For light that arrives as field, everything is the tables above (F² = M: the passage included, as a block from in-entries to out-entries). For a LINE that carries light: its uncollided part goes on as a line with the weight \(e^{-\sigma_tL}\) (R¹); its collided part is written in the field at once, as a row on the leaving states of the boxes it crosses, the weight \(\varpi\,(e^{-\sigma_tt_1}-e^{-\sigma_tt_2})\) on box \(b\) (F¹): the expectation of the collision, with no draw and no walk.

*The read (9.3).* A line that carries radiance through the medium: its passage goes on as a line with the weight \(e^{-\sigma_tL}\); its row holds, for every box it crosses, the weight \((e^{-\sigma_tt_1}-e^{-\sigma_tt_2})\,\varpi\,p\) toward the line, on the box's arriving states (the field-carried arrival by look-up, through a convex combination over neighbouring boxes; the line-carried arrival in the line form, at regular points of the crossing). At \(k\ge1\) the weight is pushed through the collision: a collision is an integrating event over the whole sphere with the phase function as its kernel, the boxes are the nodes of a gather made once at each box's centre (for an isotropic phase function one value a box, the mean incident radiance), and the box's arrival in the row is that stored gather, not the solution's value.

*Second order.* The first moment of a box's collisions along a line (formulation 9.2) is made by the same lines: for a segment from a surface to the box (or from the box to a surface) the mean place of the collision is exact for the density \(\sigma_t e^{-\sigma_t s}\), \(s\) the depth from the surface, \(\bar s=(s_1e^{-\sigma_ts_1}-s_2e^{-\sigma_ts_2}+(e^{-\sigma_ts_1}-e^{-\sigma_ts_2})/\sigma_t)/(e^{-\sigma_ts_1}-e^{-\sigma_ts_2})\); between two boxes of one line the middles of the chords are taken. The moments are centred over all the lines of the box's state, so the correction only moves light.

*Light that leaves a state as lines (field in, rays out).* The light a private state holds (a patch side's leaving light, a box's scattered light) leaves the cell as field and as rays at once: the state's own lines are a regular lattice of places over its support and directions by its law (a Lambert side cosine-weighted over the hemisphere, a side of squares its own square, a box the sphere or its square), of the measure the tables of the state were made with, each of weight 1/n over n lines, so that the weights add to what one unit of the state sends out: arriving states, out-entries and sink together (the column sums to one). What such a line meets inside the cell is the tables' share; what leaves through a face is the ray form of the state's exit.

*Error.* The medium adds no class: the boxes' size is an inner projection ((REL): light and response taken as their means inside a box), which follows the rule of the bins of 9.4; the lines are the tables' quadrature.
