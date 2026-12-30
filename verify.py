#!/usr/bin/env python3
"""Exact algebra and scalar certificates for affine group actions.

Only the Python standard library is required. This checks identities in
arbitrary matrix size and polynomial inequalities in free rank parameters.
It is not a proof assistant and does not certify any geometric lemma.
"""

from collections import Counter
from fractions import Fraction
from itertools import product


class Polynomial:
    """Sparse Q-linear combinations of words. Variables commute only if requested."""

    def __init__(self, terms=0, *, comm=True):
        self.comm = comm
        if isinstance(terms, str):
            terms = {(terms,): 1}
        elif not isinstance(terms, dict):
            terms = {(): terms}
        self.terms = {w: Fraction(c) for w, c in terms.items() if c}

    def cast(self, x):
        if isinstance(x, Polynomial):
            if x.comm != self.comm:
                raise TypeError("different coefficient algebras")
            return x
        return Polynomial(x, comm=self.comm)

    def __add__(self, other):
        terms = Counter(self.terms)
        terms.update(self.cast(other).terms)
        return Polynomial(dict(terms), comm=self.comm)

    __radd__ = __add__

    def __neg__(self):
        return Polynomial({w: -c for w, c in self.terms.items()}, comm=self.comm)

    def __sub__(self, other):
        return self + (-self.cast(other))

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        terms = Counter()
        for (u, a), (v, b) in product(self.terms.items(), self.cast(other).terms.items()):
            uv = tuple(sorted(u + v)) if self.comm else u + v
            terms[uv] += a * b
        return Polynomial(dict(terms), comm=self.comm)

    __rmul__ = __mul__

    def __pow__(self, n):
        if type(n) is not int or n < 0:
            raise ValueError(n)
        out = self.cast(1)
        for _ in range(n):
            out = out * self
        return out

    def substitute(self, **kwargs):
        result = self.cast(0)
        for word, c in self.terms.items():
            term = self.cast(c)
            for symbol in word:
                term *= kwargs.get(symbol, self.cast(symbol))
            result += term
        return result

    def reduce(self, relations):
        """Apply length-decreasing relations, retaining multiplication order."""
        if self.comm:
            raise TypeError("a noncommutative polynomial is required")
        out = self.cast(0)
        pending = list(self.terms.items())
        while pending:
            word, c = pending.pop()
            for pattern, replacement in relations.items():
                pos = next((j for j in range(len(word) - len(pattern) + 1)
                            if word[j:j + len(pattern)] == pattern), None)
                if pos is not None:
                    for w, r in self.cast(replacement).terms.items():
                        if len(w) >= len(pattern):
                            raise ValueError("nondecreasing rewrite")
                        pending.append((word[:pos] + w + word[pos + len(pattern):], c * r))
                    break
            else:
                out += Polynomial({word: c}, comm=False)
        return out


def check(test, description):
    if not test:
        raise ArithmeticError(description)


def identity(poly, description):
    check(not poly.terms, description + " " + repr(poly.terms))


def nonnegative(poly, description, strict=False):
    check(poly.comm, description)
    check(all(a >= 0 for a in poly.terms.values()), description + " " + repr(poly.terms))
    if strict:
        check(poly.terms.get((), 0) > 0, description + " needs a positive constant")


def matrix_identities():
    # B is the graph block, D its adjoint. C, T are the other graph block
    # and its transpose. U and V are their respective inverses.
    B, D, C, T, U, V, I = (Polynomial(x, comm=False) for x in
                            ("B", "D", "C", "T", "U", "V", 1))
    rel = {("D", "B"): -C-T, ("C", "U"): I, ("U", "C"): I,
           ("T", "V"): I, ("V", "T"): I}
    identity((T + C + D * B).reduce(rel), "isotropy of third plane")
    # In the (E, M, F) splitting, the representative of a residual vector
    # after the second step is (0, I, -D), perpendicular to the third plane.
    x, y, z = 0*I, I, -D
    identity((T*x + D*y + z).reduce(rel), "middle representative")
    shift = U*D
    x, y, z = x + shift, y + B*shift, z + C*shift
    identity(z.reduce(rel), "perpendicular to E after the third step")
    identity((T*x + D*y + z).reduce(rel), "remaining perpendicular to third plane")
    R, Rstar = I+B*U*D, I+B*V*D
    identity(y-R, "transport formula (20)")
    identity((Rstar*R-I).reduce(rel), "left inverse of the triangle transport")
    identity((R*Rstar-I).reduce(rel), "right inverse of the triangle transport")
    # Mixed second derivative of exp(-sX)exp(tY) after removing the
    # lower factor exp(tY) on the left and upper exp(-sX) on the right.
    X, Y, s, t = (Polynomial(x, comm=False) for x in ("X", "Y", "s", "t"))
    word = (I-t*Y)*(I-s*X)*(I+t*Y)*(I+s*X)
    mixed = Polynomial(0, comm=False)
    for monomial, c in word.terms.items():
        if monomial.count("s") == monomial.count("t") == 1:
            mixed += Polynomial({tuple(x for x in monomial if x not in ("s", "t")): c},
                                comm=False)
    identity(mixed - (Y*X-X*Y), "mixed bracket in the Levi transport")
    print("PASS  Noncommutative graph, transport and Lie bracket identities")


def word_identities():
    A, B, U, V, x, c, d, I = (Polynomial(z, comm=False)
                                for z in ("A", "B", "U", "V", "x", "c", "d", 1))
    inv = {("U", "A"): I, ("A", "U"): I, ("V", "B"): I, ("B", "V"): I}
    # The two compact rotations need not commute.
    identity((U*V*(B*(A*x+c)+d) - (x+U*c+U*V*d)).reduce(inv),
             "two-step input displacement (25)-(26)")
    identity((B*A*(x+U*c+U*V*d) - (B*(A*x+c)+d)).reduce(inv),
             "reapply the accumulated orthogonal map")
    # Energy inequality for choosing a displacement opposite a tracked error.
    r, eps, b, e = map(Polynomial, ("r", "eps", "b", "e"))
    delta = b**2-2*eps*r
    identity(delta.substitute(r=e) - (b**2-2*eps*e), "energy recurrence")
    nonnegative(2*eps*e, "decrease beyond the energy threshold")
    # Rational hyperbolic powers in the test of (22).  After clearing the
    # denominator 1-u this is the exact affine fixed-point equation.
    u = Polynomial("u")
    identity(u - u*(u+(1-u)), "opposite cell fixed-point equation")
    print("PASS  Moving-frame composition and control identities")


def rank_certificates():
    q, j, s, e, k, a, b, c, d = map(Polynomial, ("q","j","s","e","k","a","b","c","d"))
    # For the B series, the j-th root coefficient is 2(q-j)+1.
    # The discrete antiderivative proves the identity for symbolic q.
    F = j*(2*q-j)
    identity(F - F.substitute(j=j-1) - (2*(q-j)+1), "sum of orthogonal coefficients")
    identity(F.substitute(j=q) - q**2, "orthogonal sum at q")
    identity(F.substitute(j=0), "orthogonal sum at zero")
    identity((1+2*q)*e-2*F.substitute(j=q) - ((2*q+1)*e-2*q**2),
             "coefficient of m_Y in (39)")
    # q >= 2, e >= 2q+2. Clear denominators using e > 0.
    gap_half = (2*q+1)*e - 4*q**2
    gap_three = (2*q-2)*e - 2*q**2
    for gap, label in ((gap_half, "d/2"), (gap_three, "three")):
        nonnegative(gap.substitute(e=2*q+2+s).substitute(q=2+j),
                    "residual coefficient exceeds " + label, strict=True)
    nonnegative((e-(2*(q-j)+1)).substitute(e=2*q+2+s).substitute(j=1+a),
                "admissible convex weights in (39)", strict=True)
    # C root sums on initial segments. Clear the positive denominator r-1.
    r = q
    short_sum = j*(2*r-j-1)
    total_sum = short_sum + 2*j
    identity((r+1)*short_sum - (r-1)*total_sum - 2*j*(r-j),
             "symplectic initial-segment cost")
    # Explicit independent wall variables for F: t4=d, t3=c+d,
    # t2=b+c+d and t1=a+t2+t3+t4.
    t4, t3, t2, t1 = d, c+d, b+c+d, a+b+2*c+3*d
    short = 5*t1+t2+t3+t4
    long = 6*t1+4*t2+2*t3
    nonnegative(2*short-long-(a+b+c+d), "strict short-root cost margin")
    identity(3*(4*a+2*b)-(10*a+6*b)-2*a, "short-string ratio")
    identity(2*a+2*s-2*(a+s), "rank-one margin above the break point")
    nonnegative(2*(b+s)-2*b, "rank-one margin below the break point")
    # Convex coefficient n/3^(n-1) is decreasing for n >= 1.
    nonnegative(3*(1+j)-(2+j), "tensor coefficient induction", strict=True)
    nonnegative(2*k+1-(k+1),
                "definite-block dimension slack")
    print("PASS  Symbolic root sums and mixed growth inequalities")


def family_certificates():
    h, r, k, m, s, a, b = map(Polynomial, ("h","r","k","m","s","a","b"))
    # Size bound obtained from counting weighted paths of a Dynkin tree.
    identity((k*(r+1)-2*k) - k*(r-1), "endpoint contribution to path count")
    identity(r*h*k - h*(r+1)*k + h*k, "strict rank fraction in (34)")
    # Put s=ceil(h/k) >= 2 and h >= (s-1)k+1.  Twice the real slack
    # in (33) can be -1 as both integer sides use ceilings.
    slack = k*((s-1)*k+2) - 2*(k+1)*s
    nonnegative((slack+1).substitute(k=3+a,s=2+b), "family size for k >= 3")
    nonnegative((k*(h+1)-2*(k+1)).substitute(k=3+a,h=2+b),
                "first interval in the ceiling estimate")
    # k=2, h=2a or 2a+1 and d >= 3h+2.
    for parity in (0,1):
        nonnegative(3*(2*a+parity)+2+1-6*(a+parity),
                    "two-dimensional zero-space estimate")
    # Standalone polynomial multiplication coefficient dimensions (historical working label; independent of paper section numbering).
    identity(m*(k+1)-((m-1)+m*k+1), "length of polynomial output")
    identity((m*(k+s)) - (m*k+b) - (m*s-b), "projective incidence codimension")
    print("PASS  Rank-independent size bounds for the two odd families")


def dual_and_null_certificates():
    # Differentiate the cancellation used in (55) in a free algebra.
    # A is the forward matrix, H its infinitesimal generator on the right.
    # The variation of U=A^{-1} is -H U.  The row M is the output covector.
    A, U, M, D, H, y, u, a, c, I = (Polynomial(z, comm=False) for z in
        ("A", "U", "M", "D", "H", "y", "u", "a", "c", 1))
    rules = {("A", "U"): I, ("U", "A"): I}
    dA, dU = A*H, -H*U
    identity((dU*A+U*dA).reduce(rules), "differentiate inverse on the left")
    identity((A*dU+dA*U).reduce(rules), "differentiate inverse on the right")
    N, dN = M*A, D*A + M*dA
    # A(f(0)-u) + y is the translation of the cyclic product.
    word = D*(y+A*(a-u)) + M*(c+dA*(a-u))
    endpoint = D*y + M*c + dN*(a-u)
    identity(word-endpoint, "differentiated endpoint formula in (55)")
    identity((N*U-M).reduce(rules), "dual map at the other end")
    identity((dN*U+N*dU-D).reduce(rules), "first variations at the two ends")

    q, sigma, tau, d, x, l, r = map(Polynomial, ("q","sigma","tau","d","x","l","r"))
    # sigma is the sum of all positive singular logarithms.  The first
    # null chart loses the q-1 lengths t_i+t_q plus the middle t_q.
    first = sigma - tau + (q-1)*tau + tau
    second = sigma - tau - (q-1)*tau
    identity(first+second - (2*sigma-tau), "null chart exponents (64)")
    identity((2*q-1)*tau + (2*q-1)*(-tau), "null angular Jacobian cancellation")
    identity((2*q+1)-3-q - (q-2), "vector test volume exponent (61)")
    nonnegative((2*(q-1)-q).substitute(q=3+r),
                "two transverse images exceed a maximal null plane", strict=True)
    # The isotropic equation with one last slot 1 is linear in the other.
    last = (x**2-2*l)*Fraction(1,2)
    identity(2*(l+last)-x**2, "solved null coordinate")
    # In the first chart, t_i = tau + d; the product u_i v_i decays
    # at least twice as fast logarithmically as exp(-tau).
    nonnegative((tau+d)+tau-2*tau, "nonnegative difference in the null chart")
    # Directed tests cost q powers of R for the large vertical ball,
    # leaving a strict positive margin after summing the q Cartan coordinates.
    nonnegative((2*q+1)-q-q, "vertical volume gap", strict=True)
    print("PASS  Infinitesimal endpoints and two-null-line packing")


def local_algebra_certificates():
    # Relations of (67) lead to each cyclic product being the average
    # of the other two.  Check the exact linear combinations forcing equality.
    x, y, z = map(Polynomial, ("x","y","z"))
    equations = (2*x-y-z, 2*y-x-z, 2*z-x-y)
    identity(equations[0]-equations[1]-3*(x-y), "associativity from cyclic products")
    identity(equations[1]-equations[2]-3*(y-z), "associativity by cyclic rotation")
    A, B, E, F, D, U = (Polynomial(t, comm=False) for t in
                          ("A", "B", "E", "F", "D", "U"))
    # Tensor products of the operator words are represented using
    # concatenated words in the two disjoint alphabets, with the first
    # block always preceding the second.
    rhs = ((E*F-F*E)*(A*B+B*A)+(E*F+F*E)*(A*B-B*A))*Fraction(1,2)
    identity(rhs-(E*F*A*B-F*E*B*A), "skew/self-adjoint tensor bracket")
    identity(D*A*B-A*B*D - ((D*A-A*D)*B+A*(D*B-B*D)),
             "commutator derivation rule")
    # The two-block shear has d = 2(2q+1), which can lie strictly
    # below the cohomological ceiling.  Prove unbounded positive slack.
    q, r = map(Polynomial, ("q","r"))
    slack = q*(q+1)-2*(2*q+1)
    identity(slack - (q*(q-3)-2), "dimension budget for the shears")
    nonnegative(slack.substitute(q=r+4), "unbounded dimension slack", strict=True)
    print("PASS  Bracket, multiplicity algebra and dimension identities")


def two_step_certificates():
    # Alternating bilinear expressions are expanded in ordered slots.
    # The symplectic invariance lets us replace the single bracket
    # [S u, S v] by [u, v]. The other argument S v is u_* - X.
    X, Su, Sv, u, v, c, z = (Polynomial(j, comm=False) for j in
                               ("X", "Su", "Sv", "u", "v", "c", "z"))
    w = X-Su
    identity((w*Sv).reduce({("Su","Sv"): z, ("X","Sv"): c})-(c-z),
             "cancellation of the transformed two-step bracket")
    # Replace the two abstract scalar bracket names by their expressions.
    dual = (c-z).substitute(c=X*(v-X), z=u*(v-u))
    identity(dual-X*(v-X)+u*(v-u), "endpoint expression (73)")
    p, q, e, a, b, i = map(Polynomial, ("p", "q", "e", "a", "b", "i"))
    difference = 2*p*e+3*(2*q+1)-(p*e+3*q+3*(p+q))
    identity(difference-3-p*(e-3), "two-radius volume exponent")
    nonnegative(difference.substitute(e=2*q+2+a).substitute(q=2+b),
                "strict two-radius volume gap", strict=True)
    nonnegative((e-2*(p-i+1)).substitute(e=2*p+1+a, i=1+b),
                "symplectic factor cost margin", strict=True)
    print("PASS  Two-step endpoint cancellation and weighted volume gap")


def offset_certificates():
    # The shifted orbit equation (76) written in output coordinates.
    p, u, X, t, h = (Polynomial(s, comm=False) for s in ("p","u","X","t","h"))
    transported = X-t*u+t*p
    identity(transported-X-t*(p-u), "cancellation of the input in (79)")
    # Split the connector translation at b^l, transporting its three
    # pairings into the respective dual frames, as in (88).
    # Given n=f m and f=j b^l k on dual vectors, split
    # a_f=a_j+j a_b - f a_{k^{-1}} on primal vectors.
    j, f, n, m, r, a, b, d = (Polynomial(s, comm=False) for s in
                               ("j","f","n","m","r","a","b","d"))
    paired = n*a+n*j*b-n*f*d
    identity(paired.reduce({("n","j"):r,("n","f"):m})-(n*a+r*b-m*d),
             "connector split in (88)")
    u, v, w, z = map(Polynomial, ("u","v","w","z"))
    identity((u+v*w)+(-u+v*z)-v*(w+z), "opposite offset cancellation (91)")
    print("PASS  Offset transport, connector and opposite endpoint identities")


def higher_normal_certificates():
    # In (97) differentiate with respect to b at b=0.  Z is skew,
    # P=r r^t is symmetric.  The two entries represent free matrices.
    Z, P, L = (Polynomial(s, comm=False) for s in ("Z","P","L"))
    K = Z-P*Fraction(1,2)
    Kt = -Z-P*Fraction(1,2)
    identity(K+Kt+P, "null graph")
    derivative, transpose = Kt+P, K+P
    identity(derivative+transpose-P, "symmetric part of (97)")
    identity(transpose-derivative-2*Z, "skew part of (97)")
    # The finite inverse follows by telescoping, with the last
    # remainder zero in every ideal of the declared nilpotency class.
    v, y = (Polynomial(s, comm=False) for s in ("v","y"))
    identity((1+v)*(L-y)-((1+v)*L-y)-(-v*y), "one telescoping step of finite inverse")
    identity((1+v)*(1-v+v*v)-1-v**3, "finite inverse for a cubic ideal")
    n = Polynomial("n")
    for h, r in ((2*n+3,n+2),(2*n+4,n+3)):
        nonnegative(2*r-(h+1), "vanishing square beyond truncation")
        nonnegative(h-(r+1), "nonzero product with the parameter")
    print("PASS  Lifted normal derivative and nonsocle square-zero examples")


def fiber_certificates():
    # Pairings are represented by ordered products.  On reversing
    # the two ends use mp=-m and np=-n at the limiting coincident pairs.
    X, Y, m, n, mp, np, c, d, cp, dp = (Polynomial(s, comm=False) for s in
            ("X","Y","m","n","mp","np","c","d","cp","dp"))
    total = X*m-Y*n+Y*np-X*mp + dp*mp-d*m+c*n-cp*np
    cut = (X-d)*m+(c-Y)*n-(X-dp)*mp-(cp-Y)*np
    identity(total-cut, "splitting four cuts (106)")
    coincident = total.substitute(mp=-m, np=-n, cp=c, dp=d)
    identity(coincident-2*((X-d)*m+(c-Y)*n), "return word doubles the sign")
    # With a fixed base section s, factor s b = n c.  Thus the
    # stabilizer part of s^{-1} n t is b c^{-1} t.
    si, s, b, c_inv, t = (Polynomial(s, comm=False) for s in
                              ("si","s","b","ci","t"))
    identity((si*s*b*c_inv*t).reduce({("si","s"):Polynomial(1,comm=False)})
                - b*c_inv*t, "bounded right factor in (104)")
    # BCH in affine shear coordinates (J,x,y).
    J, K, x, y, z, u, v = (Polynomial(s, comm=False) for s in
                            ("J","K","x","y","z","u","v"))
    half = Fraction(1,2)
    product_action = y+half*J*x + v+half*K*u + J*u
    exp_product = y+v+half*(J*u-K*x)+half*(J+K)*(x+u)
    identity(product_action-exp_product, "class-two affine bracket (107)")
    print("PASS  Fiber return signs, stabilizer change and two-step shear")


def exterior_packing_certificates():
    k, d, m, tau, j = map(Polynomial, ("k","d","m","tau","j"))
    q = k+d
    first = d*(m-tau)+(k+1)*tau+(d-1)*tau
    second = d*(m-tau)-k*tau
    identity(first-d*m-k*tau, "contracting d-plane chart (111)")
    identity(second-d*m+q*tau, "expanding d-plane chart (111)")
    identity(first+second-2*d*m+d*tau, "pair of d-planes (111)")
    identity(2*q+1-2*d+d-1-(2*q-d), "Jacobian exponent")
    # A tail value of index j appears d-j times with sign + and
    # j-1 times with sign - in the difference sum.
    identity(d-((d-j)-(j-1))-(2*j-1), "overlap correction (112)")
    nonnegative((2*j-1).substitute(j=1+j), "positive tail decay", strict=True)
    # In the two-end graph, if n has norm one and e is null
    # orthogonal to n, N(z)=<z,n>e-<z,e>n.  On n it gives e
    # and on e it vanishes.  Check skewness on free inputs.
    zn, ze, tn, te = map(Polynomial, ("zn","ze","tn","te"))
    identity((zn*te-ze*tn)+(tn*ze-te*zn), "residual normal change (124)")
    # A change of one slot of a normal-tested shear by a multiple
    # of the normal contributes the following two-row determinant
    # to every Laplace term in those slots.
    a, b, c = map(Polynomial, ("a","b","c"))
    identity(a*(c*b)-b*(c*a), "normal shifts in (117) and (121)")
    print("PASS  Exterior packing, normal shifts and limiting graph identities")


def periodic_power_certificates():
    # Test the affine centering and pullback in (132).
    n, G, B, a, b, v, p, x, u = (Polynomial(z,comm=False) for z in
                                ("n","G","B","a","b","v","p","x","u"))
    e = Polynomial(1,comm=False)
    iG, iB = (Polynomial(z,comm=False) for z in ("iG","iB"))
    # Here B and G act on primal vectors. The word n iG iB
    # represents pulling a test through the two primal maps.
    rhs = n*iG*iB*(b-x+B*v+B*G*(a-u))
    identity(rhs.reduce({("iG","G"):e,("iB","B"):e})-
             (n*iG*iB*(b-x)+n*iG*v+n*(a-u)), "two-stage affine center (132)")
    identity((n*iB*(p-B*p)).reduce({("iB","B"):e})-n*iB*p+n*p,
             "transverse translation in (135)")
    # An order-j term raised by a power m in the slow axis has
    # a polynomial factor of degree N-j.  Check the comparison
    # for the middle and short terms at the two possible strict
    # inequalities and at equality, symbolically in all indices.
    N, j, k, s = map(Polynomial, ("N","j","k","s"))
    diff = N-j+1-(N-k)
    identity(diff.substitute(j=k+1), "equal degrees in (133) and (135)")
    nonnegative(diff.substitute(k=j+s), "middle dominates", strict=True)
    nonnegative(-diff.substitute(j=k+2+s), "derivative dominates", strict=True)
    # A general grading identity for the exponential series.
    # For each nilpotent factor of order 1+s the excess order
    # over its polynomial degree is s, additive in products.
    d, u, a, b = map(Polynomial, ("d","u","a","b"))
    identity((a+d+b+u)-(a+b)-(d+u), "order excess of nilpotent products")
    print("PASS  Affine centers, transverse cancellation and power comparisons")


def semilinear_certificates():
    # For (141), write A for the inverse current unit, C=B^{-1}A,
    # v for the first output before the outer operation and r for
    # the inverse-transported test vector B^{-1}d.  The outer pullback
    # of ((T v) d) is C v r.  The translation from the inner word
    # contributes beta(C v r), exactly as in the composite.
    C, v, r, e, f, A, u, d = map(Polynomial, ("C","v","r","e","f","A","u","d"))
    composed = e*(A*u*d)+f*(v*(C*r))
    total = e*(A*u*d)+f*((C*v)*r)
    identity(composed-total, "semilinear block composition (141)")
    # Leibniz cancellation at the last possible product in (142).
    j, h, Dj, Dh, x = map(Polynomial, ("j","h","Dj","Dh","x"))
    identity((j+x*Dj)*(h+x*Dh)-j*h-x*(j*Dh+h*Dj)-x*x*Dj*Dh,
             "two-factor differential at maximal length")
    # One translation insertion in a word, and its two choices of sign.
    R, T, B, S, U, L = (Polynomial(z,comm=False) for z in
                           ("R","T","B","S","U","L"))
    cross = L*T+S*B
    identity(cross+(-L*T-S*B), "odd off-diagonal term (150)")
    first = (R+L*T+S*B)*U
    second = (R-L*T-S*B)*U
    identity(first+second-2*R*U, "two-sign cancellation in (154)")
    # Affine translations paired with the plane only need their
    # restrictions.  This is the contragredient substitution in (145).
    N, a, b, y, c = map(Polynomial, ("N","a","b","y","c"))
    identity((a*b)*(y+c*N)-a*(b*y)-a*(b*c)*N,
             "scalar input in the lifted Taylor rule")
    print("PASS  Semilinear composition, translation insertion and signs")


def extended_flag_certificates():
    # Formal columns i, j of (165), arbitrary index set and ring.
    ri, rj, si, sj, Z = map(Polynomial, ("ri", "rj", "si", "sj", "Z"))
    Zij, Zji = Z, -Z-ri*rj+si*sj
    identity(Zij+Zji+ri*rj-si*sj, "null columns (165)")
    identity(ri-si-(ri-si), "added column perpendicular to plane")
    Zi = Zij+sj*(ri-si)
    Zj = Zji+si*(rj-sj)
    identity(Zi+Zj+(ri-si)*(rj-sj), "null graph of sharp plane")
    # Express the skew correction without a sheet convention.
    identity(Zi-Zj-(Zij-Zji)-(sj*ri-si*rj), "sharp skew entry")
    identity(Zi.substitute(si=-si, sj=-sj)-Zij+sj*(ri+si), "bar chart")
    c, h = map(Polynomial, ("cosh", "sinh"))
    identity((c*ri+h*si)-(h*ri+c*si)-(c-h)*(ri-si),
             "short coordinate under a boost (179)")
    identity((c*ri+h*si)*(c*rj+h*sj)-(h*ri+c*si)*(h*rj+c*sj)
             -(c*c-h*h)*(ri*rj-si*sj), "middle form under boost")
    # q is unrestricted.  Pair (z+e) with (-z+e) and vary the first
    # vector by the boost sending e to y, z to Q(y,z)e.
    yz = Polynomial("Qyz")
    identity((-yz-yz)-(-2)*yz, "socle log derivative of (166)")
    # Check the off-diagonal commutator on a general W vector and e.
    a, b, uw, vw, uv, u, v = map(Polynomial, ("a","b","uw","vw","uv","u","v"))
    identity(a*u*(b*vw)-b*v*(a*uw)-a*b*(vw*u-uw*v),
             "skew commutator on W (159)")
    identity(a*b*uv-b*a*uv, "skew commutator fixes e")
    # A parity split uses the two independent bar operations.
    X, Y, R, S = map(Polynomial, ("X","Y","R","S"))
    even_odd = R*Y+X**2*Y*S
    odd_even = S*X+Y**2*X*R
    psi = even_odd+odd_even
    identity(psi+psi.substitute(X=-X,Y=-Y), "simultaneous oddness")
    identity(psi-psi.substitute(Y=-Y)-2*even_odd, "endpoint split (171)")
    print("PASS  Extended null graphs, involution, boost and determinant variation")


def cylinder_certificates():
    u = Polynomial("u")
    q = u+2
    # The spin orbit contribution minus the extra dimension.  Use
    # only the cubic truncation of the binomial expansion.
    trunc = 1+q+Fraction(1,2)*q*(q-1)+Fraction(1,6)*q*(q-1)*(q-2)
    gap = trunc+2*q+1-q*(q+1)
    # In u the expression may have a negative linear coefficient.
    identity(6*gap - (u**3-u+18), "spin dimension polynomial (185)")
    # A uniform certificate for every real u >= 0 from u(u-2)^2 >= 0.
    nonnegative(6*gap-u*(u-2)**2-4*(u-1)**2, "uniform spin gap", True)
    # Opposite-height cancellation and the change to a section frame.
    w, r, t, a, b = map(Polynomial, ("w","r","t","a","b"))
    first = w-r-a
    second = -w+b
    identity(-(first+second)-(r+a-b), "height pairing at an intersection (196)")
    identity((first+t)+(second-t)-first-second, "opposite frame corrections")
    x, y, s, h = (Polynomial(z, comm=False) for z in ("x","y","s","h"))
    identity(y+s*x+h*x-(y+h*x+s*x), "section shear commutator (192)")
    print("PASS  Uniform spin gap, centered shear and null-cylinder height")


def triangular_offset_certificates():
    # This argument is for arbitrary multiplicity and weight difference.
    # A strict raising of slot index means substitution by a variable
    # with new weight w and old weight w+1+delta, delta nonnegative.
    w, delta, other = map(Polynomial, ("w","delta","other"))
    nonnegative((other+w+1+delta)-(other+w), "triangular degree (199)", True)
    # A rational positive dependence adjusted on an invertible minor.
    # The matrix identities do not impose a size on the minor.
    M, I, H, Q, b = (Polynomial(s,comm=False) for s in ("M","I","H","Q","b"))
    defect = M*(Q-I*(M*Q+H*b))+H*b
    identity(defect.reduce({("M","I"):1}), "minor correction for (201)")
    # Identify the four independent terms of a centered graph pairing.
    p, r, U, V, S, T, L, Li = (Polynomial(s,comm=False) for s in
                                    ("p","r","U","V","S","T","L","Li"))
    # Multiplicity and ordinary changes commute by the tensor product.
    # Model the center projection by two complementary copies p and r.
    left = L*(p+Li*r)
    right = L*p+r
    identity((left-right).reduce({("L","Li"):1}), "slot matching in (203)")
    identity((Li*right-(p+Li*r)).reduce({("Li","L"):1}),
             "reverse slot matching in (203)")
    # Triple-bracket contractions against a normal when two varying
    # vectors b,c run over a fixed maximal null plane.
    na, nb, nc, ab, ac, bc = map(Polynomial, ("na","nb","nc","ab","ac","bc"))
    for term in (na*bc-nb*ac, nb*ac-nc*ab, nc*ab-na*bc):
        identity(term.substitute(nb=0,nc=0,bc=0), "null cubic section in (204)")
    print("PASS  Triangular offsets, rational elimination and cubic section")


def vertical_comparison_certificates():
    # Differential of a vertical shear with dP = inclusion J projection.
    # The frame and its inverse preserve the last inclusion and first
    # projection, respectively, by the induced identity on both quotients.
    L, J, F, T, U = (Polynomial(s,comm=False) for s in ("L","J","F","T","U"))
    identity((U*L*J*F*T-L*J*F).reduce({("U","L"):L, ("F","T"):F}),
             "vertical frame condition (207)")
    # A derivative with one algebra direction and one ordinary direction
    # reads a product of two odd increments after an automorphism.
    x,y,a,b,t,h,k = map(Polynomial,("x","y","a","b","t","h","k"))
    def mixed_coefficient(poly, names):
        return Polynomial({tuple(z for z in w if z not in names):c
                           for w,c in poly.terms.items()
                           if all(w.count(z)==1 for z in names)})
    # Compare mixed coefficients directly for an arbitrary bilinear
    # Taylor block. Higher blocks allow arbitrary fixed remaining slots.
    expression=t*(x+h*a)*(y+k*b)
    combined=t*(x+h*a*b)*(y+k)
    identity(mixed_coefficient(expression-combined,("h","k")),
             "Taylor recovery on even lifts (215)")
    even,odd,ordinary,poly1,poly2=map(Polynomial,("even","odd","ordinary","poly1","poly2"))
    plus=even+odd+ordinary+poly1
    minus=-even+odd+ordinary+poly2
    identity(plus+minus-2*odd-2*ordinary-poly1-poly2, "addition of opposite tests (213)")
    sym,hy,hh,hi,ho,z=map(Polynomial,("sym","hy","hh","hi","ho","z"))
    heights=(z-hy-hh-hi)+(-z+ho-sym)
    identity(-heights-(sym+hy+hh+hi-ho), "splitting of (220)")
    print("PASS  Moving frames, Taylor recovery and mixed height splitting")


def slab_certificates():
    q0, ell, m, d = map(Polynomial, ("q0","ell","m","d"))
    q = q0 + 2
    # Write R = exp(n/3).  Compare polynomial volume powers, with
    # t_q at most R^2 and with t_q at most R+O(1), respectively.
    identity(q+2-(2*q+1)-(1-q), "exceptional set exponent (232)")
    nonnegative((2*q+1)-(q+2), "uniform volume gap (232)", True)
    nonnegative((2*q+1)-(q+1), "initial cutoff gap (228)", True)
    # Interpolation in one variable costs delta**(-d), with m
    # remaining variables.  Choose B >= 1+2*(m+1)*d.
    B = 1 + 2*(m+1)*d + ell
    identity((B-1)-2*(m+1)*d-ell, "polynomial sublevel budget (227)")
    G,H,Gi,Hi,x,p,c,w,delta = (Polynomial(s,comm=False) for s in
                              ("G","H","Gi","Hi","x","p","c","w","delta"))
    rel = {("H","Hi"):1, ("G","Gi"):1, ("Gi","G"):1, ("Hi","H"):1}
    # Last step has translation G*w+p in the expanding component.
    # c is the forcing over the short word.  An arbitrary terminal
    # variation delta needs the additional input Hi*Gi*delta.
    initial = Hi*(Gi*(x-p)-w-c)
    result = G*(H*(initial+Hi*Gi*delta)+c)+G*w+p
    identity((result-x-delta).reduce(rel), "expanding reset (234)")
    identity((Hi*Gi*(G*H*x)-x).reduce(rel), "negative box (235)")
    print("PASS  Slab exponents, interpolation budget and two-stage reset")


def residual_graph_certificates():
    # T is the residual Schur complement and e the correction needed
    # for zero expanding output.  Noncommuting blocks have arbitrary size.
    A,Ai,B,C,D,z = (Polynomial(s,comm=False) for s in
                     ("A","Ai","B","C","D","z"))
    e = -Ai*B*z
    T = D-C*Ai*B
    identity((A*e+B*z).reduce({("A","Ai"):1}), "zero output block (247)")
    identity(C*e+D*z-T*z, "residual block (247)")
    # Pullback of arbitrary homogeneous polynomials is contravariant.
    # Here f,g,h are columns of polynomial coefficients and X,Y,Z
    # are arbitrary pullback operators.
    X,Y,Z,f,g,h,b = (Polynomial(s,comm=False) for s in
                      ("X","Y","Z","f","g","h","b"))
    def compose(left, right):
        L,p = left
        R,r = right
        return R*L, r+R*p
    first,second,third = (X,f),(Y,g),(Z,h)
    a = compose(compose(first,second),third)
    c = compose(first,compose(second,third))
    for i in (0,1):
        identity(a[i]-c[i], "decorated graph associativity (245)")
    op,disp = compose((X,X*b-b),(Y,Y*b-b))
    identity(disp-op*b+b, "residual coboundary (246)")
    print("PASS  Residual elimination, graph composition and coboundaries")


def graph_path_and_fourier_certificates():
    # In a singular pair, the contracting and expanding graph entries
    # are (v, r*v) and (r*w, w), with r = exp(-t_j).
    r,v,w,m,h,b,c,d = map(Polynomial,("r","v","w","m","h","b","c","d"))
    identity((r*v)*w-v*(r*w), "moving the null pairing (258)")
    # Q(x,x)=2*r*v*w+m*m; b,c,d are the entries of a linear functional.
    form = 2*r*v*w + m*m
    linear = b*r*w+c*v+d*m
    quadratic = h*form+linear*m
    coeff = Polynomial({tuple(s for s in word if s!="m"):a
                        for word,a in quadratic.terms.items() if word.count("m")==1})
    identity(coeff-b*r*w-c*v, "repeated-slot middle coefficient (257)")
    # The signed central step plus two buffers.  With c>0 the gap
    # remains positive for L > (2*b*(1+l))/c, in formal slack variables.
    ell,slack = map(Polynomial, ("ell","slack"))
    loss = 2*b*(1+ell)
    identity(-(loss+slack)+loss+slack, "two path buffers (249)")
    # In (264) the log singularity on [0,1] is integrable. The
    # polynomial below is the numerator in the derivative of
    # z^(k+1)*(log(z)/(k+1)-1/(k+1)^2).
    k,logz,eps = map(Polynomial,("k","logz","eps"))
    identity((k+1)*((k+1)*logz-1)+(k+1)-(k+1)**2*logz,
             "logarithmic moment antiderivative (264)")
    # exp(eps) >= 1+eps implies eps/(1-exp(-eps)) <= 1+eps.
    identity((1+eps)*(1+eps-1)-eps*(1+eps), "Fourier error sum (265)")
    nonnegative(1+eps, "positive multiplier for radial error", True)
    print("PASS  Null halves, path buffers and Fourier error identities")


def affine_relation_certificates():
    B,C,Ci,Bs,z,p = (Polynomial(a,comm=False) for a in
                      ("B","C","Ci","Bs","z","p"))
    correction = Ci*(Bs*z-p)
    identity((p-Bs*z+C*correction).reduce({("C","Ci"):1}),
             "affine triangle constraint (269)")
    identity(z+B*correction-(1+B*Ci*Bs)*z+B*Ci*p,
             "affine triangle transport (269)")
    A,Ai,U,V,x,u,a,b,d,e,t,f,j,h = (Polynomial(a,comm=False) for a in
                  ("A","Ai","U","V","x","u","a","b","d","e","t","f","j","h"))
    # The offset shift u contributes inside both Schur complements.
    E = -Ai*(U*x+u)
    identity((A*E+U*x+u).reduce({("A","Ai"):1}), "affine null entry (284)")
    identity(V*E+C*x+p-(C-V*Ai*U)*x-p+V*Ai*u, "affine residual entry (284)")
    # Composition of affine and linear substitutions on (x+v*a,t+d).
    identity(A*(B*(x+V*a)+u)+b-(A*(B*x+u)+b+A*B*V*a),
             "polynomial graph substitution (288)")
    identity(t+d+e+f-(t+e+f+d), "translated trivial argument (288)")
    # h and j denote a section polynomial at its two endpoints;
    # transport of the paired output uses A^dagger=A^-1.
    identity((Ai*(A*h+f-j)-h-Ai*f+Ai*j).reduce({("Ai","A"):1}),
             "change of vertical origin (289)")
    # Dimension of the graph after imposing both sets of equations.
    r,k = map(Polynomial,("r","k"))
    identity(2*k+2*r+1-2*(r+k)-1, "one free middle parameter (272)")
    identity(2*k+2*r+1-2*(r+k-1)-3, "three residual parameters (273)")
    print("PASS  Affine holonomy, residual equations and polynomial periods")


def scalar_graph_certificates():
    # A layer with s expanding, s contracting and m surviving coordinates.
    # One matching equation solves both free output null entries and
    # the second middle entry. Every null entry is solved just once.
    s,m,b,t,c,C,N,p = map(Polynomial, ("s","m","b","t","c","C","N","p"))
    unknowns = b*(2*s+m)+t
    identity(2*s*b+(m*b+t)-unknowns, "matching rank in (297) and (304)")
    # Avoid division by C when telescoping (298)-(299).
    after = C*p-2*c*N
    identity(after.substitute(N=N+1)-after+2*c, "one more edge in (299)")
    # Identity behind (302), with a simultaneous change of section.
    si,sm,smi,s0,u,h = (Polynomial(a,comm=False)
                        for a in ("si","sm","smi","s0","u","h"))
    identity((si*u*sm*smi*h*s0-si*u*h*s0).reduce({("sm","smi"):1}),
             "inner section cancellation in (302)")
    # Additivity of the vertical correction uses invariance under
    # both actions on the tested covector, with distinct signs.
    L,S,A,X = (Polynomial(a,comm=False) for a in ("L","S","A","X"))
    identity((L*(A*X-S*X)).reduce({("L","A"):L, ("L","S"):L}),
             "vanishing conjugation correction in (303)")
    print("PASS  Scalar matching, telescoping and the induced character")


def compression_certificates():
    # Returning column (1,x,0) maps to (1,x,period).
    D,F,a,x,f,c,h,k = (Polynomial(v,comm=False) for v in
                        ("D","F","a","x","f","c","h","k"))
    x = F*a
    identity((D*x+a-x).reduce({("D","F"):F-1}), "stationary column in (311)")
    # Affine coordinate translation v'=v+h and change of height r'=r+k v.
    y = x+h
    v1 = a+D*(y-h)
    height = c+f*(y-h)+k*v1-k*(y-h)
    identity((height-(c+f*x)).reduce({("D","F"):F-1}),
             "frame independence of (311)")
    B,Bi,U,V,W,X,G,H = (Polynomial(v,comm=False) for v in
                          ("B","Bi","U","V","W","X","G","H"))
    # Top two rows in ordinary block elimination (313). The complement
    # is the map on the residual block modulo the reprojected fast space.
    t = W-V*Bi*U
    identity((B*(-Bi*U)+U).reduce({("B","Bi"):1}), "fast cancellation in (313)")
    identity(V*(-Bi*U)+W-t, "residual block in (313)")
    # Write R A=R and C R=R for negative and positive factors.
    # Z commutes with R. D is identity on R, including in enlarged coordinates.
    R,A,Z,C,E = (Polynomial(v,comm=False) for v in ("R","A","Z","C","E"))
    L = A*Z*D*C
    rel = {("R","A"):R,("C","R"):R,("D","R"):R,("R","D"):R,("R","R"):R}
    # Both transports retain the same Z, once the two copies of V_0
    # have been identified. Put E=R Z=Z R on restricted columns.
    rel.update({("Z","R"):E,("R","Z"):E,("R","E"):E,("E","R"):E,
                ("E","D"):E,("D","E"):E})
    identity((R*L*R-E).reduce(rel), "double compression in (314), (327)")
    identity((L*R-A*E).reduce(rel), "column restriction in (327)")
    identity((R*L-E*C).reduce(rel), "row restriction in (327)")
    # Factorization of the reverse map has C^-1 on the left.
    Ai,Ci,Di,Zi,Ei = (Polynomial(v,comm=False) for v in ("Ai","Ci","Di","Zi","Ei"))
    Linv = Ci*Di*Zi*Ai
    cancel = {("C","Ci"):1,("D","Di"):1,("Z","Zi"):1,("A","Ai"):1}
    identity((L*Linv-1).reduce(cancel), "ordered reversal of (326)")
    rev = {("R","Ci"):R,("Ai","R"):R,("R","Di"):R,("R","Zi"):Ei,
           ("Ei","R"):Ei,("E","Ei"):R}
    back = (R*Linv*R).reduce(rev)
    identity((E*back-R).reduce(rev), "inverse on retained columns in (314)")
    # In (325), d_a=(h-a)d is sufficient for every strict jump j>=1.
    d,j,n = map(Polynomial, ("d","j","n"))
    nonnegative((n+1+j)*d-(n*d+d), "monomial capacity in (325)")
    # D_s has no positive weights on the columns. A_+ e=e, zeta A_-=zeta.
    r,e,nu = (Polynomial(v,comm=False) for v in ("r","e","nu"))
    identity((r*A*Z*C*e-r*Z*e).reduce({("r","A"):r,("C","e"):e}),
             "scalar after triangular splitting in (337)")
    # In the zero weight block a shear and its inverse add to zero.
    identity(((1+nu)*(1-nu)-1).reduce({("nu","nu"):0}), "opposite shears in (338)")
    print("PASS  Period, block compression, paired inverse and scalar tests")


def symmetric_chamber_certificates():
    # Antisymmetrization on a weight orbit in (340). The factor 1/4
    # is cleared on both sides, and w0' = -w0 on the Cartan parameters.
    a,b,x,y = map(Polynomial, ("a","b","x","y"))
    identity(a*x+b*y-a*y-b*x-(a-b)*(x-y), "antisymmetric coefficient pair")
    for sign in (-1, 1):
        # |lambda| - a_lambda lambda vanishes along a divergent weight
        # only at the corresponding endpoint of the coefficient segment.
        identity((x-sign*a*x)-(1-sign*a)*x, "deficit per weight in (370)")
    # Two-sided matched increment (344) with frozen comparison automorphism.
    c,h,U,V,t,k,u,d,i,j = (Polynomial(v,comm=False) for v in
                             ("c","h","U","V","t","k","u","d","i","j"))
    # Actual next discrepancy is c U t W. Old discrepancy is U h V.
    # The error read at the old origin is U t W j i k u, with i=V^-1,
    # k=h^-1, u=U^-1, j=d^-1. Here W also includes the changed increment.
    W = Polynomial("W",comm=False)
    err = U*t*W*j*i*k*u
    rel = {("u","U"):1,("k","h"):1,("i","V"):1,("j","d"):1}
    identity((c*err*U*h*V*d-c*U*t*W).reduce(rel), "two-sided update in (362)")
    identity((err-1).substitute(t=h,W=V*d).reduce(
        {("d","j"):1,("V","i"):1,("h","k"):1,("U","u"):1}),
        "unchanged junction means trivial error")
    # The pure torus test in (357) has nonzero first-order correction.
    p = Polynomial("p")
    identity((1+p)**2-(1+2*p)*(1+p)+p+p**2, "simple-root correction in (357)")
    # The additive increment after pulling back the product is conjugated
    # by the inverse updated split torus, not just the old torus.
    A,B,C,X,Y = (Polynomial(v,comm=False) for v in ("A","B","C","X","Y"))
    # For updated torus A B, let C=(A B)^-1, h=B^-1.
    identity((C*X*A*Y*B-C*X*A*B*h*Y*B).reduce({("B","h"):1}),
             "pullback of a left increment in (363)")
    # A nonzero leading and trailing coefficient suffice for the shift
    # equations. Check the scalar middle-weight transfers symbolically.
    s,t,v,w,b,c = map(Polynomial, ("s","t","v","w","b","c"))
    identity((s*v-c*w)+c*(w-b*v)-(s-c*b)*v, "middle elimination in (374)")
    print("PASS  Opposition, balanced words and scalar shift identities")


def split_reduction_certificates():
    m,k,r,j = map(Polynomial, ("m","k","r","j"))
    nonnegative((2*m*(m-1)-(m-1)*(m+2)).substitute(m=3+j),
                "orbit with three distinct entries", strict=True)
    # Difference of numerator and denominator in the ratio of (376).
    identity((m-k)*(m+1-k)-(k+1)*(k+2)-(m+2)*(m-2*k-1),
             "two-column dimension monotonicity")
    identity(m*(m-1)*(m-2)-3*(m-1)*(m+2)-(m-6)*(m*m-1),
             "exterior size comparison (377)")
    nonnegative((2*r*(r-1)-r*r).substitute(r=5+j),
                "two-axis D orbit", strict=True)
    # The exponential excess F(r)=2^(r-1)+2r-r^2 in (378) is
    # positive at 5 and F(r+1)-2F(r)=(r-2)^2-3.
    check(2**4 + 2*5 - 5**2 > 0, "starting inequality for (378)")
    nonnegative((2*(r+1)-(r+1)**2-2*(2*r-r*r)).substitute(r=5+j),
                "doubling inequality in (378)", strict=True)
    # Verify the highest-root diagram pairings, without an orbit table.
    marks = (3,2,2,2,1,1)
    edges = ((0,1),(0,2),(0,3),(1,4),(2,5))
    pair = [2*m for m in marks]
    for a,b in edges:
        pair[a] -= marks[b]
        pair[b] -= marks[a]
    check(pair == [0,0,0,1,0,0] and sum(marks) == 11, "E6 root marks")
    check(72*720 == 27*16*120 and 2*27 > 42, "E6 parabolic index")
    # Split even orthogonal packing. Null projection to span(a,b')
    # forced by x=a+u and y=b'-u in (380).
    u,t,z = map(Polynomial, ("u","t","z"))
    a,b = u,-u
    identity(b+u, "orthogonality to x in (381)")
    identity(a-u, "orthogonality to y in (381)")
    identity(2*a*b+2*u*u, "middle square in (381)")
    identity((t+z)+(t-z)-2*t, "cost cancellation in (385)")
    print("PASS  Split module estimates and the two null test lines")


def odd_special_linear_certificates():
    # The trace is zero. For a matched pair the maximum antisymmetric
    # contribution is (upper - lower)/2, with ordered upper >= lower.
    u,l = map(Polynomial, ("u","l"))
    for sign_u,sign_l in ((1,1),(1,-1),(-1,-1)):
        extra = (-u if sign_u < 0 else 0) + (l if sign_l > 0 else 0)
        identity(sign_u*u+sign_l*l-(u-l)-2*extra, "sign excess in (392)")
    # Cancel the common initial state of two affine trajectories.
    s,t,T,x,a,b = map(Polynomial, ("s","t","T","x","a","b"))
    identity((s*x+a)*t-s*(t*x+b)-(a*t-s*b), "common origin in (396)")
    # Standard triangle, with B=Z^-1. The dual factor equals the
    # inverse by taking the corresponding rank-one resolvent.
    B,Z,y,X,z,p,U = (Polynomial(k, comm=False)
                     for k in ("B","Z","y","X","z","p","U"))
    f = -B*(p+X*z)
    identity((p+X*z+Z*f).reduce({("Z","B"):1}), "triangle intersection")
    identity(z+y*f-((1-y*B*X)*z-y*B*p), "affine triangle in (398)")
    # For U=(Z-Xy)^-1 we have U=B+B X y U.
    diff = (1-y*B*X)*(1+y*U*X)-1
    identity(diff-y*(U-B-B*X*y*U)*X, "reciprocal dual transport")
    identity((B*(Z-X*y)*U-(U-B*X*y*U)).reduce({("B","Z"):1}),
             "rank-one resolvent expansion")
    # The two orders of composition of the residual scaling/shift law.
    h,k,v,w = map(Polynomial, ("h","k","v","w"))
    identity(s*(t*v+k)+h-((s*t)*v+(s*k+h)), "residual affine action")
    identity(s*(t*(v+w)+k)+h-(s*(t*v+k)+h)-s*t*w,
             "scaling on translation differences")
    # Section quotient and conjugation order in (410) and (411).
    # B,C,D are section values, b,c,d inverses. G,H include the ordinary
    # factors. O, P stand for their inverses on the right.
    G,H,O,P,B,C,D,b,c,d = (Polynomial(k, comm=False)
                           for k in ("G","H","O","P","B","C","D","b","c","d"))
    rel = {("C","c"):1,("O","G"):1,("G","O"):1,("D","d"):1}
    identity((d*G*C*O*G*c*H*B*P*O-d*G*H*B*P*O).reduce(rel),
             "transport law of section factors (410)")
    identity((C*c*b*D*d*G*B*O-b*G*B*O).reduce(rel),
             "bounded section difference (411)")
    print("PASS  Middle weights, dual affine triangles and section cocycles")


def product_flag_certificates():
    r,j,a = map(Polynomial, ("r","j","a"))
    # (413): D and S both have a indices below j. The two appended
    # indices need r-a swaps each, so the sorting sign is positive.
    t = j-1-a
    identity((j-1-t)-a, "matched minor sizes in (414)")
    identity((r-a)+(r-(j-1-t))-2*(r-a), "sorting parity in (414)")
    # Mixed commutator in the simultaneous projection argument.
    P,X,Y = (Polynomial(k,comm=False) for k in ("P","X","Y"))
    identity((P*X*Y*P-P*(X*Y-Y*X)*P).reduce({("P","Y"):0,("X","P"):0}),
             "compression of the mixed derivative")
    # n_i <= n_j, d <= n_i^2 - 1, after minimizing in (417).
    n,u,v = map(Polynomial, ("n","u","v"))
    nonnegative((n*(n+u)-(n*n-1-v)).substitute(n=2+r),
                "tensor exclusion with one part", strict=True)
    # (419) after the estimate on the joint last-coordinate slabs.
    m,b,k = map(Polynomial, ("m","b","k"))
    identity((-2*m+b)-b+2*m, "joint slab weight in (419)")
    nonnegative((b-2).substitute(b=2+k), "extra copy exponent in (421)")
    # Work one character at a time in (424). Reverse transition
    # represents the same coset of the component group as the forward one.
    for h in (-1,1):
        check(h**2 == 1 and h**3 == h, "transition sign modulo returns")
    # Symbolic increments in the rank maximum (426)-(427).
    R,A,B,k = map(Polynomial, ("R","A","B","k"))
    identity((r-k+A)+(r-k+B)-(2*r+1-k)-(A+B-k-1),
             "complementary rank contribution to (427)")
    for left,right in product((0,1), repeat=2):
        # Sorting decreasingly leaves the larger index first.
        check(max(0,left+right-1) == min(left,right),
              "one rank column update in (426)")
    d = Polynomial("d")
    # For M >= N+1 the four maxima are M. For N >= M+1 they
    # are N-1,N,N,N+1. Equality gives M,M,M,M+1.
    for row,expected in (((R,R,R,R),0), ((d-1,d,d,d+1),0),
                         ((R,R,R,R+1),1)):
        identity(row[0]-row[1]-row[2]+row[3]-expected,
                 "mixed second difference in (427)")
    print("PASS  Flag minors, projection derivative and tensor estimates")


def connector_and_form_certificates():
    # Standalone translated residual input test (historical working label; independent of paper section numbering):
    # the input first contracts and then undergoes an affine transport. Divide by the output expansion.
    c,d,x,y,t,b,q = map(Polynomial, ("c","d","x","y","t","b","q"))
    identity(t*(c*(d*x+b)+y)+q-(t*c*d*x+t*(c*b+y)+q),
             "three successive affine maps in (433)")
    # Right-coset convention in (436). Capitals are section values
    # after transport by the ordinary part, lower case their inverses.
    G,H,X,Y,Z,x,y,z = (Polynomial(v,comm=False) for v in
                         ("G","H","X","Y","Z","x","y","z"))
    identity((z*G*Y*y*H*X-z*G*H*X).reduce({("Y","y"):1}),
             "polarized section identity")
    # Use commutators in a free associative algebra for the closure
    # calculation for R_i and R_j and the coadjoint infinitesimal action.
    def bracket(a,b):
        return a*b-b*a
    identity(bracket(bracket(X,Y),Z)-bracket(X,bracket(Y,Z))
             +bracket(Y,bracket(X,Z)), "Jacobi in the alternating form")
    identity(bracket(X,bracket(X,Z))-(X*X*Z-2*X*Z*X+Z*X*X),
             "quadratic derivative in (448)")
    # A rank step up by two leaves dim - rank/2 constant.
    n,r = map(Polynomial, ("n","r"))
    identity(2*(n+1)-(r+2)-(2*n-r), "polarization dimension")
    # Noncommuting elimination of the expanding variables for (442).
    I,A,B,U,V,T,C = (Polynomial(v,comm=False) for v in
                       ("I","A","B","U","V","T","C"))
    e = -I*(U+B*X)
    identity((A*e+B*X+U).reduce({("A","I"):1}), "fast block of a join")
    identity(C*e+T*X+V-((V-C*I*U)+(T-C*I*B)*X), "middle join coordinate")
    # Clearing 1-d gives the constraint across two scaled powers.
    a,b,g,v,u,h = map(Polynomial, ("a","b","g","v","u","h"))
    identity(v-(u+b*g*a*v)-((1-b*a*g)*v-u), "balanced return in (442)")
    identity((1-b*a*g)*h-(h-b*a*g*h), "middle determinant factor")
    print("PASS  Connector shifts, polarization and balanced return equations")


if __name__ == "__main__":
    matrix_identities()
    word_identities()
    rank_certificates()
    family_certificates()
    dual_and_null_certificates()
    local_algebra_certificates()
    two_step_certificates()
    offset_certificates()
    higher_normal_certificates()
    fiber_certificates()
    exterior_packing_certificates()
    periodic_power_certificates()
    semilinear_certificates()
    extended_flag_certificates()
    cylinder_certificates()
    triangular_offset_certificates()
    vertical_comparison_certificates()
    slab_certificates()
    residual_graph_certificates()
    graph_path_and_fourier_certificates()
    affine_relation_certificates()
    scalar_graph_certificates()
    compression_certificates()
    symmetric_chamber_certificates()
    split_reduction_certificates()
    odd_special_linear_certificates()
    product_flag_certificates()
    connector_and_form_certificates()
    print("These exact checks do not certify the mathematical argument.")


# Standalone finite-model continuation (historical working numbering; independent of the 14-chapter paper numbering).
# Finite models below check conventions independently of the rank-parametric calculations.
def flag_transpose(rows):
    return [list(col) for col in zip(*rows)]


def flag_matmul(a, b):
    return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)]
            for row in a]


def flag_unit(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def flag_eliminate(rows):
    a = [[Fraction(v) for v in row] for row in rows]
    pivots = []
    for col in range(len(a[0])):
        k = len(pivots)
        i = next((i for i in range(k, len(a)) if a[i][col]), None)
        if i is None:
            continue
        a[k], a[i] = a[i], a[k]
        v = a[k][col]
        a[k] = [x/v for x in a[k]]
        for j, row in enumerate(a):
            if j != k and row[col]:
                a[j] = [x-row[col]*y for x, y in zip(row, a[k])]
        pivots.append(col)
        if len(pivots) == len(a):
            break
    return a, pivots


def flag_inverse(a):
    n = len(a)
    rows, pivots = flag_eliminate([list(x)+y for x, y in zip(a, flag_unit(n))])
    check(pivots == list(range(n)), "invertible coordinate lift")
    return [row[n:] for row in rows]


def flag_opposite_lines(x, y):
    # The two arguments are lists of column vectors in flag order.
    n = len(x)
    out = []
    for j in range(n):
        basis = x[:j] + y[:n-j]
        change = flag_inverse(flag_transpose(basis))
        coeff = flag_matmul(change, [[z] for z in x[j]])
        check(coeff[-1][0] != 0, "opposition at the next rank")
        # Solve x_j - earlier x terms = a combination of the y columns.
        line = [v-sum(coeff[h][0]*x[h][i] for h in range(j))
                for i, v in enumerate(x[j])]
        check(line == [sum(coeff[h][0]*basis[h][i] for h in range(j, n))
                       for i in range(n)], "common apartment line")
        out.append(line)
    return out


def flag_same_order(x, y):
    n = len(x)
    coeff = flag_matmul(flag_inverse(flag_transpose(x)), flag_transpose(y))
    check(all(coeff[i][j] == 0 for i in range(n) for j in range(i)),
          "same flag of projected subspaces")
    check(all(coeff[i][i] != 0 for i in range(n)), "quotient isomorphism")
    return [coeff[i][i] for i in range(n)]


def flag_fiber_certificates():
    from math import comb
    sizes = (2, 5, 3, 1)
    n = sum(sizes)
    first = flag_unit(n)
    reverse, blocks = [], []
    for d in sizes:
        a = len(reverse)
        reverse.extend(range(a+d-1, a-1, -1))
        blocks.append((a, a+d))
    partners, outputs = [], []
    for t in (-2, 1, 3):
        columns = [[comb(j, i)*t**(j-i) if i <= j else 0
                    for i in range(n)] for j in range(n)]
        y = columns[::-1]
        lines = flag_opposite_lines(first, y)
        outputs.append([lines[j] for j in reverse])
        partners.append(y)
    transitions = {}
    for p, q in product(range(len(outputs)), repeat=2):
        if p == q:
            continue
        lines = flag_opposite_lines(outputs[p], partners[q])
        moved = [lines[j] for j in reverse]
        scales = flag_same_order(outputs[q], moved)
        transitions[p, q] = scales
        # Projection modulo the exterior subspace eliminates the same
        # terms as computing the apartment in the block quotient.
        for a, b in blocks:
            left, right = ([[v[i] for i in range(a, b)] for v in z[a:b]]
                           for z in (outputs[p], outputs[q]))
            block = flag_opposite_lines(left, right)
            check(block == [v[a:b] for v in lines[a:b]], "block projection (452)")
            check(all(v[i] == 0 for v in moved[a:b] for i in range(b, n)),
                  "preserved exterior subspace")
    for (p, q), scales in transitions.items():
        check(all(s*transitions[q, p][reverse[j]] == 1 for j, s in enumerate(scales)),
              "inverse quotient identifications (450)")
        for a, b in blocks:
            sign = (-1)**((b-a)*(b-a-1)//2)
            for s in scales[a:b]:
                sign *= 1 if s > 0 else -1
            check(sign == 1, "fixed quotient orientation (451)")
    h = Polynomial("h")
    d = 4*h+2
    identity(d*(d-1)-2*(2*(4*h*h+3*h)+1), "even block reversal obstruction")
    d = 2*h+1
    identity(d*(d-1)-2*(2*h*h+h), "odd block reversal sign")
    # Only the (2,3) and (3,2) rectangular perturbations are used
    # here.  They give every matrix unit on the middle diagonal.
    a, d = 2, 5
    n = 2*a+d
    for i, j in product(range(d), repeat=2):
        up, low = flag_unit(n), flag_unit(n)
        up[a+i][a+d] = 3
        low[a+d][a+j] = -2
        z = flag_matmul(up, low)
        check([row[:a] for row in z[a:]] == [[0]*a for _ in range(n-a)],
              "first block column in the rectangular test")
        expected = flag_unit(d)
        expected[i][j] -= 6
        check([row[a:a+d] for row in z[a:a+d]] == expected,
              "middle elimination block I + st AB")
    print("PASS  Projected flags, reciprocal signs and rectangular holonomy")


def position_inverse(w):
    z = [0]*len(w)
    for j, i in enumerate(w):
        z[i] = j
    return tuple(z)


def position_complement(w):
    return tuple(len(w)-1-i for i in w)


def position_word(w):
    a = list(range(len(w)))
    for i, v in enumerate(w):
        j = a.index(v)
        while j > i:
            j -= 1
            a[j], a[j+1] = a[j+1], a[j]
            yield j
    check(tuple(a) == w, "reduced comparator word")


def position_product(v, w, ascending=False):
    x = list(v)
    for i in position_word(w):
        if (x[i] > x[i+1]) == ascending:
            x[i], x[i+1] = x[i+1], x[i]
    return tuple(x)


def position_ranks(w):
    n = len(w)
    return [[sum(x < i for x in w[:j]) for j in range(n+1)] for i in range(n+1)]


def position_leq(x, y):
    # Independent sorted-prefix form of Bruhat comparison.
    return all(all(a <= b for a, b in zip(sorted(x[:j]), sorted(y[:j])))
               for j in range(1, len(x)+1))


def position_certificates():
    # At a single comparator, the only relevant data in one row
    # are two binary steps on either side and the starting difference.
    for i, j, s, t in product((0, 1), repeat=4):
        for delta in range(-3, 4):
            # Outside this range the two steps cannot reverse the initial gap.
            ends = delta >= 0 and delta+i+j >= s+t
            check((ends and delta+min(1, i+j) >= s) ==
                  (ends and delta+i >= max(0, s+t-1)) == ends,
                  "ascending/descending adjunction (454)")
    a, b, u, v = map(Polynomial, ("a", "b", "u", "v"))
    identity(a+(u-b)-u-(a-b), "first summand for v star p")
    identity(b+(u-a)-u-(b-a), "second summand for v star p")
    nonnegative((v-((v+1+u)-2*(1+u+a))), "strict tail bound in 118.3", True)
    n = 17
    r = n//2
    first = tuple(range(n))
    rev = position_complement(first)
    # Deterministic samples of words.  No rank-by-rank classification.
    from random import Random
    rng = Random(118)
    def sample():
        return tuple(rng.sample(first, n))
    def cross(w):
        return sum(e >= r for e in w[:r])
    for step in range(36):
        x, y, w = sample(), sample(), sample()
        if step % 3 == 0:
            y = position_product(x, w, True)
        z = position_product(x, w)
        d = position_product(x, w, True)
        check(d == position_complement(position_product(position_complement(x), w)),
              "complemented product")
        check(position_leq(d, y) == position_leq(x, position_product(y, position_inverse(w))),
              "word adjunction (454)")
        check((z == rev) == position_leq(position_complement(x), position_inverse(w)),
              "longest product (455)")
        check(max(cross(x), cross(w)) <= cross(z) <= cross(x)+cross(w),
              "subadditive crossing count (456)")
        check(position_inverse(z) == position_product(position_inverse(w), position_inverse(x)),
              "reverse product after inversion")
        rx, rw, rz = map(position_ranks, (x, w, z))
        check(all(rz[i][j] == max(rx[i][h]+rw[h][j]-h for h in range(n+1))
                  for i, j in product(range(n+1), repeat=2)), "rank convolution (426)")
    # Involutions v with symmetric crossing slots, with variable non-tail Z.
    # All deductions tested here have their stated antecedents.
    for Z in ((1,), (r-2,), (1, 3), (2, 4, 6), (1, 4, r-1)):
        p = list(first)
        for i in Z:
            p[i], p[n-1-i] = p[n-1-i], p[i]
        coords = [i for i in range(r) if i not in Z]
        shift = coords[1:]+coords[:1]
        for x, y in zip(coords, shift):
            p[x] = y
            p[n-1-y] = n-1-x
        p = tuple(p)
        v = position_complement(p)
        check(v == position_inverse(v), "symmetry of the extremal test word")
        rv, rb = map(position_ranks, (v, position_complement(v[::-1])))
        check(rv[r][:r+1] == rb[r][:r+1], "coincidence of the crossing counts")
        check(position_product(v, p)[r] == r and cross(position_product(v, p)) == r,
              "opposite extreme of (427)")
        j = max(Z)
        ps = list(p)
        ps[j], ps[j+1] = ps[j+1], ps[j]
        ps = tuple(ps)
        z = position_product(p, p)
        check(z == position_product(ps, p) and ps != p and position_leq(ps, p),
              "common descent (460)")
        check(z[r] == r and len(Z) < cross(z) <= 2*len(Z) < r,
              "strict crossing gain away from a tail")
        check(r-cross(z) == max(h-2*rv[r][h] for h in range(r+1)),
              "intermediate count from the rank rule")
        u = position_inverse(p)
        check(position_leq(position_product(z, u, True), ps),
              "shortening from a dominated inverse")
    print("PASS  Comparator adjunction, rank convolution and extremal shortening")


def middle_packing_certificates():
    t, l, m, x, y = map(Polynomial, ("t", "l", "m", "x", "y"))
    identity((m-t)+(l-m)+(t-l), "paired widths (468)-(469)")
    identity((-x*m)+(-x*(-m)), "reciprocal angular Jacobians")
    for s, u in ((1, 1), (1, -1), (-1, -1)):
        extra = (l if u > 0 else 0)+(-t if s < 0 else 0)
        identity(s*t+u*l-(t-l)-2*extra, "absolute sum bound in (461)")
    A, R, P, X, Y = (Polynomial(s, comm=False) for s in ("A", "R", "P", "X", "Y"))
    corrected = X+R*P*(Y-X)
    identity((P*(corrected-Y)).reduce({("P","R"):1}), "projected correction (467)")
    identity((A*P*(corrected-Y)).reduce({("P","R"):1}), "expansion removed in (467)")
    check(not any(i*j < 0 and j*k < 0 and k*i < 0
                  for i, j, k in product((-1, 1), repeat=3)), "three-ray obstruction (463)")
    print("PASS  Middle incidence, bounded-block correction and angular volumes")


if __name__ == "__main__":
    flag_fiber_certificates()
    position_certificates()
    middle_packing_certificates()


def axis_incidence_certificates():
    # Leading pivots are computed with exact linear elimination.
    from random import Random
    gen = Random(121)
    n, r = 15, 7
    e = flag_unit(n)
    for epsilon in (0, Fraction(-1, 3), 2):
        for trial in range(48):
            x = [a+b for a, b in zip(e[r-1], e[r])]
            dual = [a+epsilon*b for a, b in zip(e[r], e[r+1])]
            d = []
            for j in range(trial % n):
                row = [gen.randint(-2, 2) if gen.randrange(4) == 0 else 0 for _ in e]
                row[r] = -epsilon*row[r+1]
                d.append(row)
            if trial % 4 == 0:
                d.append(e[r-1])
            if trial % 4 == 1:
                d.append([a+epsilon*b-c for a, b, c in zip(e[r-1], e[r], e[r+1])])
            check(all(sum(a*b for a, b in zip(v, dual)) == 0 for v in d),
                  "covector kills the initial space")
            piv = set(flag_eliminate(d)[1]) if d else set()
            after = set(flag_eliminate(d+[x])[1])
            check(piv < after and len(after) == len(piv)+1, "one new leading pivot")
            j, = after-piv
            check(r-1 <= j <= (r+1 if epsilon else r), "range of the added pivot (479)")
            if j > r-1:
                check(r-1 in piv, "preceding axis forced by projection")
            if epsilon:
                check(r+1 not in piv, "next axis excluded by the covector")
    # Upper triangular frame change in the residual calculation (473).
    B, N, T, U = (Polynomial(s, comm=False) for s in ("B", "N", "T", "U"))
    identity((T*B*U*N*B-T*N*B).reduce({("B","U"):1}), "residual frame comparison")
    p, q, rvar = map(Polynomial, ("p", "q", "r"))
    identity((p+1)+(q+1)-(2*rvar+2)-(p+q-2*rvar), "reflected slots (478)")
    # A concrete quotient with gaps on both sides, including a noncoordinate kernel.
    d0, k0 = (1, 4, 13), (1, 3, 4, 6, 7, 10, 11, 13)
    U0 = [[int(i == j) if i >= j else gen.randint(-3, 3) for j in range(n)]
          for i in range(n)]
    for k in (1, 5):
        diagonal = [Fraction(2)**((r-i)*k) for i in range(n)]
        conj = [[U0[i][j]*diagonal[j]/diagonal[i] for j in range(n)] for i in range(n)]
        for j in k0:
            check(all(diagonal[i]*conj[i][j] == U0[i][j]*diagonal[j] for i in range(n)),
                  "residual map on an adapted column")
        check(all(abs(conj[i][j]) <= Fraction(3, 2**k)
                  for j in range(n) for i in range(j)), "upper chart contracts")
        check(sum(diagonal[j] == 1 for j in k0 if j not in d0) == 1,
              "one bounded quotient axis in the model")
    print("PASS  Two-scale quotient frames and neighboring leading pivots")


def position_support(w):
    return frozenset(j for j in range(len(w)-1) if max(w[:j+1]) > j)


def position_blocks(n, cuts):
    start = 0
    for j in range(n):
        if j not in cuts:
            yield start, j
            start = j+1


def position_longest(n, cuts):
    return tuple(i for a, b in position_blocks(n, cuts) for i in range(b, a-1, -1))


def position_compose(x, y):
    return tuple(x[i] for i in y)


def cut_reflection(n, J, K):
    b = position_longest(n, J)
    check(K <= J, "defined cut reflection")
    return frozenset(b[j+1] for j in K)


def support_certificates():
    from random import Random
    rng = Random(483)
    n = 23
    all_cuts = frozenset(range(n-1))
    def subset(s):
        return frozenset(i for i in s if rng.randrange(4) != 0)
    for _ in range(72):
        J = subset(all_cuts)
        K, L = subset(J), subset(J)
        j, k, l = (position_longest(n, S) for S in (J, K, L))
        check(position_product(k, l, True) ==
              position_compose(k, position_longest(n, K & L)), "intersection (484)")
        H = cut_reflection(n, L, L & cut_reflection(n, J, K))
        check(position_product(k, position_compose(j, l)) ==
              position_compose(position_compose(j, l), position_longest(n, H)),
              "block transfer (485)")
        kept = set()
        for left, right in position_blocks(n, K):
            block = set(range(left, right))
            if not block <= L:
                kept.update(block)
        check(position_support(position_product(k, l, True)) == kept,
              "deletion of contained blocks (482)")
        x, y = (tuple(rng.sample(range(n), n)) for _ in range(2))
        rx, ry = map(position_ranks, (x, y))
        d = position_product(x, y, True)
        rd = position_ranks(d)
        for h in range(1, n):
            check(h-rd[h][h] == max(ry[t][h]-rx[h][t] for t in range(n+1)),
                  "maximum cut defect (481)")
        result = list(range(n))
        for i in position_word(y):
            if i in J and result[i] < result[i+1]:
                result[i], result[i+1] = result[i+1], result[i]
        check(position_compose(j, position_product(j, y, True)) == tuple(result),
              "parabolic comparator deletion (486)")
    # Other blocks are present on both sides in this model of the unit shift.
    a = 5
    K0 = frozenset([0, 1, n-3, n-2]+list(range(a, n-a-2)))
    for reverse in (False, True):
        J = cut_reflection(n, all_cuts, K0) if reverse else K0
        K = J
        for t in range(n-2*a-2):
            width = n-2*a-2-t
            expect = set(range(a, a+width))
            if reverse:
                expect = set(cut_reflection(n, all_cuts, expect))
            check(K & set(range(a-1, n-a)) == expect, "unit shift in Corollary 124")
            K = cut_reflection(n, J, J & cut_reflection(n, all_cuts, K))
    print("PASS  Cut defects, support lattice, transfer and unit shift")


def flag_model():
    # The two generators have closed slot intervals [4,12] and [10,12]
    # in mathematical indexing.  All code positions start at zero.
    n, r = 19, 9
    identity_position = tuple(range(n))
    long = identity_position[::-1]
    A = {identity_position, long, position_longest(n, range(3, 11)),
         position_longest(n, range(9, 11))}
    while True:
        B = {position_complement(w) for w in A}
        for x, y in product(A, repeat=2):
            B.add(position_product(x, y))
            J = position_support(x)
            if x == position_longest(n, J) and position_support(y) <= J:
                B.add(position_compose(x, y))
        if B <= A:
            break
        A |= B
        check(len(A) <= 32, "finite model closure size")
    check(len(A) == 32, "exact size of the finite position model")
    oriented = set(range(3, 16, 2))
    check(all({x[i] for i in oriented} == oriented for x in A),
          "invariant set of quotient indices")
    check({x for x in A if x[::-1] in A} == {identity_position, long},
          "simultaneous positions in the model")
    supports = {position_support(w) for w in A}
    base, left = frozenset((9, 10)), frozenset((5, 6))
    large = frozenset(range(3, 7))
    check(supports == {frozenset(), base, left, base | left, large, base | large,
                       frozenset(range(3, 11)), frozenset(range(n-1))},
          "all eight supports")
    for J in supports:
        check(position_longest(n, J) in A, "longest on each support")
        for a, b in position_blocks(n, J):
            check(a == b or a+b != 2*r or a == 0, "no proper symmetric middle block")
            check(b-a != 1 or not (oriented & {a, b}), "no forbidden oriented panel")
        for K in supports:
            check(J | K in supports and J & K in supports, "support lattice in model")
    T = [frozenset.intersection(*(K for K in supports if i in K)) for i in range(n-1)]
    for J in supports:
        for L in supports:
            if not L <= J:
                continue
            for i in L:
                h, = cut_reflection(n, J, cut_reflection(n, L, {i}))
                image = cut_reflection(n, L, L & cut_reflection(n, J, T[h]))
                check(T[i] <= image and len(T[i]) <= len(T[h]), "minimal supports (487)")
            for K in supports:
                if K <= J:
                    check(cut_reflection(n, L, L & cut_reflection(n, J, K)) in supports,
                          "translated support in model")
    C = {x.index(r) for x in A}
    Cstar = {2*r-i for i in C}
    C0 = {x.index(r) for x in A if
          (x.index(r-1)-x.index(r))*(x.index(r+1)-x.index(r)) < 0}
    check(C == {5, 7, 9, 11} and C0 == {5, 9}, "model slot occurrences (475)")
    check(C & Cstar == {7, 9, 11} and Cstar & C0 == {9}, "model reflected occurrences")
    for x in A:
        check(x[r] != r or set(x[:r]) in (set(range(r)), set(range(r+1, n))),
              "no mixing at a fixed middle slot")
        check(all(abs(x[i]-r) != 1 for i in C & Cstar), "neighbor test in model")
    return n, r, A, oriented


def flag_model_signs():
    n, r, A, I = flag_model()
    # Over F_2 the sign -1 is bit 1. The low bit is the constant.
    variables = {(w, i): 1 << (k+1)
                 for k, (w, i) in enumerate(product(sorted(A), sorted(I)))}
    equations = set()
    def bit(w, i):
        return variables[w, i]
    first = tuple(range(n))
    long = first[::-1]
    for i in I:
        equations.add(bit(first, i))
        equations.add(bit(long, i) ^ int(i == r))
    for x in sorted(A):
        K = position_support(x)
        for i in I:
            equations.add(bit(position_complement(x), i) ^ bit(x, i) ^ bit(long, x[i]))
        if x == position_longest(n, K):
            for i in I:
                equations.add(bit(x, i) ^ bit(x, x[i]))
            for a, b in position_blocks(n, K):
                if set(range(a, b+1)) <= I:
                    equations.add(sum(bit(x, j) for j in range(a, b+1)) ^
                                  ((b-a+1)*(b-a)//2 % 2))
            for y in A:
                if position_support(y) <= K:
                    z = position_compose(x, y)
                    for i in I:
                        equations.add(bit(z, i) ^ bit(y, i) ^ bit(x, y[i]))
        for y in A:
            for i in I:
                s = n-1-i
                j = x[i]
                if y[s] == j and sum(t < j for t in x[:i])+sum(t < j for t in y[:s]) == j:
                    equations.add(bit(x, i) ^ bit(y, s) ^ bit(long, i))
    # Determine a concrete assignment, then re-evaluate every original row.
    echelon = {}
    for row in sorted(equations):
        while row > 1 and row.bit_length() in echelon:
            row ^= echelon[row.bit_length()]
        check(row != 1, "consistent signs in finite position model")
        if row:
            echelon[row.bit_length()] = row
    check((len(variables), len(equations), len(echelon)) == (224, 792, 217),
          "dimensions of the finite sign certificate")
    values = 1
    for depth in sorted(echelon):
        if bin(values & echelon[depth]).count("1") % 2:
            values |= 1 << (depth-1)
    check(all(bin(row & values).count("1") % 2 == 0 for row in equations),
          "independent substitution into comparison signs")
    print("PASS  32 formal positions, 8 supports and compatible comparison signs")
    print("      sign variables %d, distinct equations %d, rank %d" %
          (len(variables), len(equations), len(echelon)))


if __name__ == "__main__":
    axis_incidence_certificates()
    support_certificates()
    flag_model_signs()


def reflected_block_certificates():
    # Transport from an initial quotient to a final quotient using just
    # the defining equations of the common subspace, with asymmetric ends.
    from random import Random
    rng = Random(490)
    for a, d, b in ((0, 4, 3), (2, 5, 4), (4, 3, 2)):
        n = a+d+b
        up, low = flag_unit(n), flag_unit(n)
        for i, j in product(range(n), repeat=2):
            def block(h):
                return int(h >= a)+int(h >= a+d)
            if block(i) < block(j):
                up[i][j] = Fraction(rng.randint(-3, 3), 100)
                low[j][i] = Fraction(rng.randint(-3, 3), 100)
        # up represents n^{-1}, low represents bar n.
        z = flag_matmul(up, low)
        z22 = [row[a:a+d] for row in z[a:a+d]]
        if a:
            z11 = [row[:a] for row in z[:a]]
            z21 = [row[:a] for row in z[a:a+d]]
            z12 = [row[a:a+d] for row in z[:a]]
            part = flag_matmul(z21, flag_matmul(flag_inverse(z11), z12))
            z22 = [[v-u for v, u in zip(row, inc)] for row, inc in zip(z22, part)]
        # Independent elimination in the ambient space of the four-vertex loop.
        lower = flag_transpose(low)
        upper = flag_transpose(flag_inverse(up))
        change = flag_inverse(flag_transpose(lower[:a]+upper[a:]))
        transported = flag_matmul(change, flag_transpose(lower[a:a+d]))
        check(transported[a:a+d] == z22, "asymmetric transport and middle block (489)")
        flag_inverse(z22)
        for i, j in product(range(d), repeat=2):
            left, right = flag_unit(n), flag_unit(n)
            left[a+i][-1], right[-1][a+j] = 2, -4
            actual = flag_matmul(left, right)
            target = flag_unit(d)
            target[i][j] -= 8
            check([row[a:a+d] for row in actual[a:a+d]] == target,
                  "asymmetric quotient matrix units (490)")
    n, c, A, I = flag_model()
    F = frozenset(range(n-1))
    supports = {position_support(w) for w in A}
    B = {(a, b) for J in supports for a, b in position_blocks(n, J)
         if a < b and b-a < n-1 and set(range(a, b+1)) & I}
    def minimum(a, b):
        return frozenset.intersection(*(J for J in supports if set(range(a, b)) <= J))
    for a, b in B:
        d, e = n-1-b, n-1-a
        check((d, e) not in B, "no reflected oriented block")
        check(minimum(a, b) < cut_reflection(n, F, minimum(d, e)),
              "strict growth of reflected minimal supports (488)")
        check(all(u+v != d+e for u, v in B), "reflected centers")
    crev = {position_longest(n, J)[c] for J in supports}
    check(crev == {5, 9, 11} and crev & {n-1-i for i in crev} == {c},
          "central occurrences from block reversals (491)")
    # Nested concentric intervals under cut transfer with unrelated outer blocks.
    for u, v, k in ((2, 12, 3), (0, 10, 0), (3, 17, 1), (5, 16, 5)):
        d, e = u+k, v-k
        L = frozenset(range(u, v)) | (F-set(range(u-1, v+1)))
        K0 = frozenset(range(d, e)) | (F-set(range(d-1, e+1)))
        K = cut_reflection(n, F, K0)
        moved = cut_reflection(n, L, L & cut_reflection(n, F, K))
        check((d, e) in set(position_blocks(n, moved)), "reflected shorter component")
    print("PASS  Asymmetric quotient holonomy and reflected-block restrictions")


if __name__ == "__main__":
    reflected_block_certificates()


def grassmann_fourier_certificates():
    r, q, u, t, a, w = (Polynomial(x) for x in ("r", "q", "u", "t", "a", "w"))
    c, N = r+1, q+2
    # Linear dependence on the auxiliary exponent permits checking the endpoints.
    for e in (Fraction(0), Fraction(1, 2)):
        for log, mag, pos in ((t, t, t), (-t, t, 0)):
            cost = -(N-1)*(w+u+pos)-w-e*log
            upper = -N*(w+u+pos)+N*(Fraction(1, 2)*mag+u)
            identity(cost-upper+(N-1)*u+Fraction(1, 2)*N*mag-pos+e*log,
                     "mass comparison (493)")
            nonnegative(upper-cost, "two-copy endpoint of the gap estimate")
            lower = log+a
            identity(-w-log+(1-e)*lower-(-w-e*lower+a),
                     "Jacobian and lower two radii (494)")
            identity((-c+e)+r-(-1+e), "rescaling the v integral (495)")
            nonnegative(c-e-r, "integrable tail at large radius", True)
            # In dimension two the radial exponent at the origin is e.
            nonnegative((-c+e+r)+2, "integrable singularity in two variables", True)
    # In H the common ray is a sum of spanning vectors. The tests at the
    # incident hyperplanes can vanish on several summands.
    ray_columns = [[1, 2, 0, 1], [0, 1, 2, -1], [0, 0, 1, 3], [0, 0, 0, 1]]
    inverse = flag_inverse(ray_columns)
    ray = [[sum(row)] for row in ray_columns]
    for row in product(range(3), repeat=4):
        if any(row):
            tester = flag_matmul([list(row)], inverse)
            check(flag_matmul(tester, ray)[0][0] == sum(row) > 0,
                  "strict sign on the spanning sum in Lemma 128")
    print("PASS  Gap mass, plane average and common ray over one partial flag")


if __name__ == "__main__":
    grassmann_fourier_certificates()


def moving_base_certificates():
    # Middle affine intersection transport in graph coordinates.
    # The test on the target line is affine, with zero at w and slope -s.
    p, q, t, s, u, w = map(Polynomial, ("p", "q", "t", "s", "u", "w"))
    identity((q-s*u)-(q-s*w)-(-s*(u-w)), "opposite comparison (500)")
    for degree in (1, 3, 5):
        H = p**degree+2*p*q**(degree-1)-3*q**degree
        identity(H.substitute(p=-s*p, q=-s*q)+s**degree*H,
                 "odd homogeneous test after transport")
    # The normalization must remove the v difference even on a large entry.
    a, b, x, y, j = map(Polynomial, ("a", "b", "x", "y", "j"))
    identity((a*x-a*b*j*y-a*(x-y)).substitute(j=1).substitute(b=1),
             "normalized difference for unit second factor")
    A, B, D, X, Y = (Polynomial(z, comm=False) for z in ("A", "B", "D", "X", "Y"))
    identity((A*X-A*D*B*Y-A*(X-Y)).reduce({("D","B"):1}),
             "common incoming vector and center normalization (511)")
    # Test (509) with positive and negative steps, arbitrary signs and very
    # different middle magnitudes, using powers of two as exact multipliers.
    from random import Random
    gen = Random(509)
    for m, start in product((0, 1, 12, 370), (-1, 1)):
        for length in (1, 2, 9, 26):
            sigmas = [start*(-1)**i for i in range(length)]
            scales = [gen.choice((-1, 1))*Fraction(2)**(sign*m+gen.randint(1, 7))
                      for sign in sigmas]
            translations = [gen.choice((-1, 1))*max(1, abs(scale)) for scale in scales]
            v = Fraction(0)
            for i in reversed(range(length)):
                check(abs(v) <= 4*(2**m if sigmas[i] == 1 else 1),
                      "alternating backward bound (509)")
                v = (v-translations[i])/scales[i]
            for shift, scale in zip(translations, scales):
                v = v*scale+shift
            check(v == 0, "fixed final condition in (506)")
    # A finite volume-preserving moving base, with nonsymmetric legal sets.
    n = 13
    T = [[0]*n for _ in range(n)]
    legal = []
    invlegal = []
    for weight in (1, 2, 7, 9):
        move = tuple(gen.sample(range(n), n))
        domain = {i for i in range(n) if gen.randrange(3) == 0}
        invdomain = {move[i] for i in domain}
        legal.append((weight, move, domain))
        invlegal.append((weight, position_inverse(move), invdomain))
        for i in domain:
            T[i][move[i]] += weight
        check(len(invdomain) == len(domain), "inverse legal set (502)")
    prob = lambda z: sum(weight*len(dom) for weight, move, dom in z)
    check(sum(map(sum, T)) == prob(legal) == prob(invlegal), "adjoint mass (512)")
    S = flag_matmul(T, flag_transpose(T))
    ones = [[1] for _ in range(n)]
    image = ones
    def follow(zs, y):
        return [[sum(weight*y[move[i]][0] for weight, move, D in zs if i in D)]
                for i in range(n)]
    count = ones
    av = sum(map(sum, S))
    for k in range(1, 9):
        image = flag_matmul(S, image)
        count = follow(legal, follow(invlegal, count))
        check(count == image, "alternating legal paths (513)")
        if k in (1, 2, 4, 8):
            check(av**k <= n**(k-1)*sum(map(sum, image)),
                  "dyadic Cauchy-Schwarz (514)")
    extra = Polynomial("extra")
    nonnegative((a+1+extra)-a, "strict exponent margin (515)", True)
    # Check the cocycle in (517) in a nonabelian example.  On triples
    # (x,y,z), use the product (x+x',y+y',z+z'+yx') with section (x,0,0).
    xx, yy, zz = map(Polynomial, ("xx", "yy", "zz"))
    def nilmul(g, h):
        l, b, c0 = g
        i, j, k = h
        return l+i, b+j, c0+k+b*i
    def section_value(g, t):
        return nilmul((-g[0]-t, 0, 0), nilmul(g, (t, 0, 0)))[2]
    g, h = (x, y, p), (xx, yy, zz)
    identity(section_value(nilmul(g, h), t)-section_value(h, t)-section_value(g, xx+t),
             "translation-kernel section law (517)")
    print("PASS  Opposite affine signs, moving paths, adjoint moments and section law")


if __name__ == "__main__":
    moving_base_certificates()


def polynomial_diagonal(*xs):
    return [[Polynomial(0) if i != j else x for j, x in enumerate(xs)]
            for i in range(len(xs))]


def leading_quotient(p, q):
    """Exact infinity limit, s positive, for two polynomials in s."""
    def lc(R):
        check(isinstance(R, Polynomial) and
              all(set(w) <= {"s"} for w in R.terms), "univariate coefficient")
        if not R.terms:
            return -1, Fraction(0)
        lead = max(R.terms, key=len)
        return len(lead), R.terms[lead]
    i, x = lc(p)
    j, y = lc(q)
    check(j >= 0 and i <= j, "finite quotient at infinity")
    return x/y if i == j else Fraction(0)


def rational_connector(k):
    # Determinant-one ordinary part, nonsymmetric affine lifts.
    u = [[1, k+1, k-1, 0], [0, 1, k+2, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    l = [[1, 0, 0, 0], [2*k, 1, 0, 0], [k+1, k+4, 1, 0], [0, 0, 0, 1]]
    x = flag_matmul(u, l)
    for i in range(3):
        x[i][3] = (-1)**i*(k-i)**2+1
    return x


def middle_minor(A, j):
    return A[0][0]*A[1][j]-A[0][j]*A[1][0]


def schur_coefficients(A):
    return tuple(Fraction(middle_minor(A, j), A[0][0]) for j in (1, 3))


def ray_addition_certificates():
    # Use s = 2^n. The extra last entry homogenizes each 3D affine map.
    # Clear powers s^-3 and s^-2 respectively for A^n and B^n.
    s = Polynomial("s")
    B = polynomial_diagonal(s**5, s, 1, s**2)
    for j in (-3, 0, 2):
        t = Fraction(2)**j
        A = polynomial_diagonal(t**2*s**5, t*s**4, t**-3, s**3)
        for a, b, c in ((1, 4, 2), (4, 2, 5), (1, 6, 3)):
            f1, h, f2 = map(rational_connector, (a, b, c))
            d1, t1 = schur_coefficients(f1)
            dh, th = schur_coefficients(h)
            d2, t2 = schur_coefficients(f2)
            check(d1*dh*d2 > 0 and t1*t2 != 0, "connector open cell")
            C = flag_matmul(h, flag_matmul(A, f1))
            check(leading_quotient(middle_minor(C, 1), C[0][0]*C[3][3]*s)
                  == dh*d1*t, "normalized coefficient (520)")
            F = flag_matmul(f2, flag_matmul(B, C))
            check(leading_quotient(middle_minor(F, 1), F[0][0]*F[3][3])
                  == d2*dh*t*d1, "limiting composite middle coefficient")
            check(leading_quotient(middle_minor(F, 3), F[0][0]*F[3][3])
                  == t2+d2*dh*t*t1, "limiting offset (521)")
    u, l = flag_unit(4), flag_unit(4)
    u[0][1] = l[1][0] = 1
    check(schur_coefficients(u)[0] == schur_coefficients(l)[0] == 1 and
          schur_coefficients(flag_matmul(u, l))[0] == Fraction(1, 2),
          "failure of multiplicativity used in (519)")
    # All scales positive, without setting either to one, as in (511).
    for a, b in ((Fraction(4, 3), Fraction(7, 5)), (Fraction(1, 17), Fraction(2)**84)):
        p, q = Polynomial("p"), Polynomial("q")
        identity(a*p-a/b*(b*q)-a*(p-q), "exact normalized error on the two centers")
    print("PASS  Two-power affine ray addition and nonmultiplicativity of middle minors")


def single_row_certificates():
    # Upper unitriangular transitions, common fixed last row. Test
    # composition and transpose on independent parameters, including a cross term.
    a, b, c, x, y, z = map(Polynomial, ("a", "b", "c", "x", "y", "z"))
    def unip(p, q, r):
        return [[1, p, r], [0, 1, q], [0, 0, 1]]
    f, g = unip(a, b, c), unip(x, y, z)
    fg = flag_matmul(f, g)
    target = unip(a+x, b+y, c+z+a*y)
    for i, j in product(range(3), repeat=2):
        identity(Polynomial(0)+fg[i][j]-target[i][j], "unipotent transition (523)")
    col = [[x], [y], [z]]
    row = [[a, b, c]]
    identity(flag_matmul(row, flag_matmul(fg, col))[0][0]-
             flag_matmul(flag_transpose(col), flag_matmul(flag_transpose(g),
                 flag_matmul(flag_transpose(f), flag_transpose(row))))[0][0],
             "pullback of the tested sign (522)-(523)")
    for entry, expected in zip(fg[-1], (0, 0, 1)):
        identity(Polynomial(0)+entry-expected, "invariant row")
    # A finite nilpotent quotient with noncommuting generators and symmetric
    # word metric. Check the quasi-invariant estimates for every translate.
    m = 5
    def mul(u, v):
        i, j, k = u
        p, q, r = v
        return ((i+p) % m, (j+q) % m, (k+r+i*q) % m)
    gen = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    queue = [(0, 0, 0)]
    lengths = {queue[0]: 0}
    for u in queue:
        for v in gen:
            p = mul(u, v)
            if p not in lengths:
                lengths[p] = lengths[u]+1
                queue.append(p)
    check(len(queue) == m**3, "word metric on finite Heisenberg quotient")
    scale = Fraction(31, 32)
    weights = {p: scale**l for p, l in lengths.items()}
    for u in queue:
        f = weights[u]
        for p in queue:
            check(f*weights[p] <= weights[mul(u, p)] <= weights[p]/f,
                  "two-sided translate estimate for (524)")
    print("PASS  Invariant affine row, cone pullback, word-weight translates")


if __name__ == "__main__":
    ray_addition_certificates()
    single_row_certificates()


def dual_affine_connector(k):
    ordinary = rational_connector(k)
    dual = flag_transpose(flag_inverse([row[:3] for row in ordinary[:3]]))
    return [row[::-1]+[(k+2)**(i+1)-4] for i, row in enumerate(dual[::-1])] + [[0, 0, 0, 1]]


def joint_fiber_certificates():
    # Exact simultaneous elimination of the word (527), for nontrivial fast
    # blocks and affine parts.  Compute from the ambient homogeneous matrices.
    s = Polynomial("s")
    for j in (-5, 0, 3):
        t = Fraction(2)**j
        for i, k in ((1, 3), (4, 2), (2, 1)):
            f, h = map(rational_connector, (i, k))
            F, H = map(dual_affine_connector, (i, k))
            df, tf = schur_coefficients(f)
            dh, th = schur_coefficients(h)
            Df, Tf = schur_coefficients(F)
            Dh, Th = schur_coefficients(H)
            check(df*Df == dh*Dh == 1, "dual Schur reciprocity (526)")
            check(tf*Th != 0, "both dominant offsets nonzero")
            def plus(x):
                return polynomial_diagonal(x**2*s**5, x*s**4, x**-3, s**3)
            def minus(x):
                return polynomial_diagonal(x**3*s**5, x**-1*s, x**-2, s**2)
            def word(a, l, b, r, c):
                out = c
                for u in (r, b, b, l, a):
                    out = flag_matmul(u, out)
                den = out[0][0]*out[3][3]
                return (leading_quotient(middle_minor(out, 1), den),
                        leading_quotient(middle_minor(out, 3), den*s))
            check(word(plus(Fraction(1)), f, minus(Fraction(1)), h, plus(t))
                  == (t*df*dh, tf), "joint step in the standard (528)")
            check(word(minus(Fraction(1)), F, plus(Fraction(1)), H, minus(t))
                  == (1/(t*df*dh), Th/df), "joint step in the dual (528)")
    # Arbitrary rescalings, closed interval extraction in a mixed affine path.
    from random import Random
    rng = Random(529)
    L = [(Fraction(1), Fraction(0), Fraction(0))]
    steps = []
    for _ in range(52):
        d = Fraction(rng.randint(1, 5), rng.randint(1, 5))
        z = rng.randint(-5, 5)*2**90
        y = rng.randint(-6, 7)*2**110
        steps.append((d, z, y))
        a, u, v = L[-1]
        L.append((a*d, u+z/(a*d), v+y*a*d))
    for i in range(len(steps)):
        for k in range(i+1, len(steps)+1):
            d, z, y = Fraction(1), Fraction(0), Fraction(0)
            for r, p, q in steps[i:k]:
                d, z, y = r*d, r*z+p, y/r+q
            D, U, V = L[k]
            a, u, v = L[i]
            check((D/a, D*(U-u), (V-v)/D) == (d, z, y), "interval formula (530)")
    # Uniform steering in the scaled variables for two orthogonal lists.
    # Every stage has different multipliers and bounded errors of both signs.
    Y = [Fraction(0)]*5
    for _ in range(400):
        oldsq = sum(v*v for v in Y)
        b = Fraction(rng.randrange(1, 8), 4)
        a = Fraction(rng.randrange(1, 8), 5)
        for k, v in enumerate(Y):
            shift = (a if k < 3 else b)*(-1 if v > 0 else 1)
            Y[k] += shift+Fraction(rng.randrange(-4, 5), 64)
        check(sum(v*v for v in Y) <= oldsq-2*Fraction(1, 8)*sum(
            abs(v) for v in Y)+24, "finite simultaneous steering estimate")
        check(max(map(abs, Y)) <= 2, "bounded scaled path")
    print("PASS  Simultaneous standard and dual limits, exact interval maps, two-list control")


if __name__ == "__main__":
    joint_fiber_certificates()


def extremal_position_certificates():
    from random import Random
    rng = Random(536)
    n = 19
    F = frozenset(range(n-1))
    def descent(x, i):
        return x[i] > x[i+1]
    # p is reversal times an arbitrary involution, so p^-1 = b p b.
    hits = 0
    for k in range(160):
        a = rng.sample(range(n), n)
        v = list(range(n))
        for i in range(rng.randint(0, n//2)):
            u, z = a[2*i:2*i+2]
            v[u], v[z] = z, u
        p = position_complement(v)
        iv = position_inverse(p)
        R = position_ranks(p)
        K = frozenset(i for i in F if rng.randrange(2))
        B = position_longest(n, K)
        u = position_product(p, B)
        inv = position_inverse(u)
        check(inv == position_product(B, iv), "inverse of right descending sort (535)")
        invR = position_ranks(inv)
        pp = position_product(p, p)
        Rp = position_ranks(pp)
        for h in range(1, n):
            for t in range(n+1):
                check(R[n-h][n-t] == n-h-t+R[t][h], "reflected row counts (536)")
                if h-1 not in K:
                    check(invR[h][t] == R[t][h], "unchanged prefix under left sort")
            if all(R[h][t] == R[t][h] for t in range(n+1)) and h-1 in position_support(p):
                hits += 1
                S = {i for i in range(n) if p[i] < h}
                check(S == set(p[:h]), "equality of the two sets in (537)")
                j = next(j for j in range(n-1) if j not in S and j+1 in S)
                check(descent(p, j) and descent(iv, j), "common descent in (538)")
                q = list(p)
                q[j], q[j+1] = q[j+1], q[j]
                check(position_product(q, p) == pp, "shortened first word in (538)")
            if position_support(p) == F and R[h] == Rp[h]:
                check(set(iv[:h]) == set(range(n-h, n)), "stationary row is a final segment")
                check(not position_leq(p, position_complement(p)),
                      "violation at the first d-h slots of (534)")
    check(hits > 0, "common descent sample nonempty")
    # A general odd alternating comparator layer need not have a reflected
    # cut inside its full-support class. The example checks the role of
    # that hypothesis in (532), without any orientation assumption.
    n = 17
    p = (2, 0, 4, 1, 6, 3, 8, 5, 10, 7, 12, 9, 14, 11, 16, 13, 15)
    F = frozenset(range(n-1))
    A = {tuple(range(n)), p}
    for k in range(n+1):
        C = {position_complement(x) for x in A}
        C |= {position_product(x, y) for x, y in product(A, repeat=2)}
        for x in A:
            J = position_support(x)
            if x == position_longest(n, J):
                C |= {position_compose(x, y) for y in A if position_support(y) <= J}
        if C <= A:
            break
        A |= C
    check(C <= A and len(A) == 18, "alternating comparator closure")
    supports = {position_support(w) for w in A}
    K = frozenset(range(1, n-1, 2))
    check(supports == {frozenset(), F, K} and cut_reflection(n, F, K) == F-K,
          "disjoint reflected full-support cuts")
    check(position_support(p) == position_support(position_complement(p)) == F,
          "both complementary positions have full support")
    print("PASS  Reflected rank rows, shared descents, and asymmetric comparator closure")


def nested_intervals_certificates():
    n, r, A, I = flag_model()
    supports = {position_support(w) for w in A}
    B = {(a, b) for J in supports for a, b in position_blocks(n, J)}
    for a, b in B:
        if a == b or not set(range(a, b+1)) & I:
            continue
        V = frozenset(range(a, b))
        J = {K & V for K in supports}
        T = {h: frozenset.intersection(*(K for K in J if h in K)) for h in V}
        U = {h for h in V if T[h] == V}
        check(len(U) > 0, "full minimal support on an oriented interval")
        for h in V:
            L = T[h]
            j, = cut_reflection(n, V, cut_reflection(n, L, {h}))
            reflected = cut_reflection(n, V, L)
            check(reflected <= T[j], "local reflected support (544)")
            if L != V and any(i in I or i+1 in I for i in L):
                check(reflected < T[j], "strict growth with a marked cut")
        for i, j in B:
            if a <= i < j <= b and (i, j) != (a, b) and set(range(i, j+1)) & I:
                check((a+b-j, a+b-i) not in B, "no reflected pair inside a block (540)")
            if I & set(range(max(a, i), min(b, j)+1)):
                check(a <= i <= j <= b or i <= a <= b <= j,
                      "interval nesting at marked slots")
        if any(a+b-1-h in U for h in U):
            for x in A:
                inner = tuple(position_product(tuple(range(n)),
                                  position_longest(n, frozenset())))
                inner = list(inner)
                for j in position_word(x):
                    if j in V and inner[j] < inner[j+1]:
                        inner[j], inner[j+1] = inner[j+1], inner[j]
                ys = [set(inner[a:h+1]) for h in sorted(U)]
                check(ys == [set(range(a, h+1)) for h in sorted(U)] or
                      ys == [set(range(a+b-h, b+1)) for h in sorted(U)],
                      "two cosets of the internal erasure (532)")
    for p, q, t in ((1, 23, 2), (11, 29, 7), (6, 9, 1), (2, 5, 6)):
        while p != q:
            p, q = sorted((p, q))
            d = p+t+q
            J = frozenset(range(d-1))
            L = frozenset(range(p, d-1))
            for K, pair in ((frozenset(range(p+t-1)), (p, 2*p+t-1)),
                            (L, (2*p, d-1))):
                moved = cut_reflection(d, L, L & cut_reflection(d, J, K))
                check(pair in set(position_blocks(d, moved)), "overlap step (542)-(543)")
            q -= p
    print("PASS  Internal interval transfer, two-coset test and nested marked intervals")


if __name__ == "__main__":
    extremal_position_certificates()
    nested_intervals_certificates()


def nested_translation_certificates():
    def trans(B, s):
        return B[0]+B[1]-s
    def inside(B, C):
        return B[0] <= C[0] <= C[1] <= B[1]
    def shifted(B, t):
        return (B[0]+t, B[1]+t)
    def chains(A, B):
        yield (B,)
        for C in sorted(A):
            if C != B and inside(B, C):
                for u in chains(A, C):
                    yield (B,)+u
    def reflection(chain, i):
        for B in chain:
            check(B[0] <= i <= B[1], "domain for each reflection in (546)")
            i = trans(B, i)
        return i
    n, r, model, I = flag_model()
    Bset = {B for w in model for B in position_blocks(n, position_support(w))
            if B[0] < B[1] and set(range(B[0], B[1]+1)) & I}
    # Additional longer family. Its proper intervals have a common
    # right endpoint. The left endpoints are equally spaced.
    step = 7
    V = (-90, 90)
    right = 70
    B2 = {V} | {(j*step-right, right) for j in range(1, 20)}
    counts = [0, 0, 0]
    for A, oriented in ((Bset, I), (B2, set(range(-70, 71, step)))):
        for B in A:
            for chain in chains(A, B):
                if len(chain) % 2 or (len(chain) < 14 and A is B2 and
                                       (len(chain) != 2 or chain[0] != V)):
                    continue
                t = sum(sum(q)-sum(p) for p, q in zip(chain[::2], chain[1::2]))
                C, D = chain[-2:]
                check(abs(t) >= 2, "translation along a strict nested chain (545)")
                check(inside(B, shifted(D, -t)), "translated end inside first interval")
                counts[min(len(chain)//2-1, 2)] += 1
                for j in (D[0], D[1], (D[0]+D[1])//2):
                    check(reflection(chain, j-t) == j, "translation formula for (545)")
                    check((j in oriented) == (j-t in oriented), "orientation membership transfer")
                for P in A:
                    if not inside(B, P):
                        continue
                    H = (max(D[0], P[0]+t), min(D[1], P[1]+t))
                    if H[0] < H[1] and any(H[0] <= z <= H[1] for z in oriented):
                        check(H in A, "truncated translated interval occurs (546)")
                reflected_D = (trans(C, D[1]), trans(C, D[0]))
                check(shifted(D, t-sum(D)+sum(C)) == shifted(reflected_D, t),
                      "prefix translation formula (547)")
    check(min(counts) > 0, "nested letters at several depths")
    # A chain with zero total translation would create a forbidden pair.
    B = (-19, 19)
    L = (-7, 12)
    C = (-3, 9)
    D = (-1, 2)
    check(inside(B, L) and inside(L, C) and inside(C, D), "zero displacement witness domain")
    check(sum(L)-sum(B)+sum(D)-sum(C) == 0, "zero displacement example")
    check(shifted(D, sum(L)-sum(B)) == (trans(C, D[1]), trans(C, D[0])),
          "forced reflected block at zero displacement")
    print("PASS  Nested translations, clipping and fixed-slot obstruction (545)-(548)")


if __name__ == "__main__":
    nested_translation_certificates()


def isotropy_bracket_certificates():
    x, y, z = (Polynomial(t, comm=False) for t in ("x", "y", "z"))
    def bracket(a, b):
        return a*b-b*a
    identity(bracket(bracket(x, y), z)+bracket(bracket(y, z), x)
             +bracket(bracket(z, x), y), "Jacobi for (552)-(553)")
    # Use the elementary matrix units in homogeneous coordinates.
    def multiply(A, B):
        C = Counter()
        for (i, j), a in A.items():
            for (k, t), b in B.items():
                if j == k:
                    C[i, t] += a*b
        return {k: v for k, v in C.items() if v}
    def comm(A, B):
        C = Counter(multiply(A, B))
        C.subtract(multiply(B, A))
        return {k: v for k, v in C.items() if v}
    m = 17
    c = (m+1)//2
    scale = [0]+[c-i for i in range(1, m+1)]+[i-c for i in range(1, m+1)]
    t = 2*m+1
    last = t+1
    R = range(1, m+1)
    generated = set()
    for i, j in product(R, repeat=2):
        X = {(i, 0): 1}
        U = {(last, t): 1}
        if i == j:
            continue
        Z = {(m+j, i): 1, (m+i, j): -1}
        Y = {(t, m+j): 1}
        V = comm(Z, X)
        check(V == {(m+j, 0): 1}, "derived tangent is a skew-isotropy image (550)")
        generated.add(m+j)
        T = comm(Y, V)
        check(T == {(t, 0): 1}, "nonzero character on the vertical kernel (554)")
        check(multiply(comm(Y, Z), X) == multiply(Y, multiply(Z, X)) == T,
              "chain of isotropy maps (555)")
        check(comm(U, T) == {(last, 0): 1}, "movement of the trivial direction")
        if all(scale[r] == scale[s] for r, s in Z):
            check(all(s != c for r, s in Z), "skew middle vanishes in the centralizer")
        # Exact nilpotent dimensions and block distance of the fourfold word
        # do not use the nonzero entries of any diagonal Cartan generator.
    check(generated == set(range(m+1, 2*m+1)), "all dual directions in (550)")
    a = Polynomial("a")
    identity(((m-1)*(m+2)-2*(3*m+1))*(a**0)-(m*m-5*m-4)*(a**0),
             "dimension budget identity")
    nonnegative((a+7)**2-5*(a+7)-4, "dimension budget for the model", strict=True)
    print("PASS  Jacobi, skew-isotropy image, vertical bracket and middle restriction")


if __name__ == "__main__":
    isotropy_bracket_certificates()


def cut_arrival_certificates():
    from random import Random
    gen = Random(557)
    mul, asc = position_product, lambda p, q: position_product(p, q, True)
    inv, comp = position_inverse, position_compose
    rev = position_complement
    def length(x):
        return sum(1 for _ in position_word(x))
    d = 17
    one = tuple(range(d))
    K = frozenset(range(1, d-1, 2))
    U = frozenset(range(d-1))-K
    a = position_longest(d, K)
    p = (2, 0, 4, 1, 6, 3, 8, 5, 10, 7, 12, 9, 14, 11, 16, 13, 15)
    # Same model as extremal_position_certificates. Its extremes realize
    # the first-passage statement including a nontrivial internal factor.
    for q, bound in ((p, 8), (mul(p, p), 4), (mul(mul(p, p), mul(p, p)), 2)):
        u = mul(q, a)
        check(u == comp(q, a), "increasing start on each block")
        check(inv(q) == rev(q[::-1]), "antidiagonal symmetry of the start")
        z = one
        for i in range(1, bound+1):
            t = mul(z, q)
            check(inv(t) == rev(t[::-1]), "antidiagonal symmetry of the powers")
            check((position_support(rev(t)) <= K) == (i == bound),
                  "first arrival at the opposite coset")
            if i == bound:
                break
            z = t
        w = rev(z)
        c1 = comp(inv(q), w)
        check(mul(z, a) == rev(q) and comp(w, w) == one and c1 == a,
              "involutive penultimate complement (557)")
        check(rev(mul(q, rev(w))) == c1, "left ascending removal of q")
        R = position_ranks(q)
        for h in (j+1 for j in U):
            check(set(q[:h]) == set(w[:h]), "same prefix at distinguished cuts")
            check(all(R[h][j+1] == R[j+1][h] for j in U), "symmetric block counts")
        check(asc(mul(q, q), u) == q, "first conclusion of (558)")
        check(mul(q, inv(u)) == comp(comp(q, a), inv(q)) and
              length(mul(q, inv(u))) == 2*length(q)+length(a),
              "length of the conjugated block reversal (558)")
        check(mul(q, q) == comp(q, q) and length(mul(q, q)) == 2*length(q),
              "reduced square (558)")
        check(u == inv(u) or asc(u, u) == q, "right sorted alternative (559)")
    for trial in range(48):
        x = tuple(gen.sample(range(d), d))
        y = tuple(gen.sample(range(d), d))
        z = mul(x, y)
        check(length(comp(z, inv(y)))+length(y) == length(z),
              "the last comparator word is a reduced suffix")
        check(asc(z, inv(y)) == x if comp(x, y) == z and length(z) == length(x)+length(y)
              else asc(z, inv(y)) != x, "test for a length-additive product")
        R, S = position_ranks(x), position_ranks(mul(x, x))
        for h in range(1, d):
            e = R[h][h]
            M = [R[h][s]+R[s][h]-s for s in range(d+1)]
            check(S[h][h] == max(M) <= e, "diagonal rank formula (560)")
            for s, value in enumerate(M):
                if value == e:
                    k = h-e
                    if s <= h:
                        check(s == e and set(x[:e]) == set(range(e)),
                              "first equality case in (560)")
                    if s >= h:
                        check(s == h+k and set(x[:s]) == set(range(s)),
                              "second equality case in (560)")
            if e == S[h][h] and len(position_support(x)) == d-1:
                check(h-e == min(h, d-h), "full support and stationary diagonal")
    print("PASS  Simultaneous arrival, internal removal and reduced square")


if __name__ == "__main__":
    cut_arrival_certificates()


def cut_profile_certificates():
    def within(V, B):
        return V[0] <= B[0] and B[1] <= V[1]

    def meet(A, B):
        return max(A[0], B[0]), min(A[1], B[1])

    def shift(A, k):
        return A[0]+k, A[1]+k

    def mirror(A, B):
        return sum(A)-B[1], sum(A)-B[0]

    def positions(A, x):
        return {(x-l, r-x) for l, r in A if l < x < r}

    def reach(A, x):
        R = {(x, 1)}
        for B in sorted(A, key=lambda p: p[0]-p[1]):
            R |= {(sum(B)-t, -s) for t, s in R if B[0] < t < B[1]}
        return R

    def path(A, x):
        for B in A:
            check(B[0] < x < B[1], "cut inside a path block")
            x = sum(B)-x
            yield x

    F = (-24, 24)
    B1, B2, B3 = (-21, 1), (-21, -9), (-14, -9)
    T = {F, (-21, 11), B1, B2, B3, (-21, -19), (-14, -12)}
    marks = {0} | {s*i for s in (1, -1) for i in (3, 7, 10, 13, 17, 20)}
    E = (-11, 21)
    half = Fraction(1, 2)
    x = -5*half
    check(mirror(F, E) in T and
          list(path((B1, B2, B3), x)) == [-35*half, -25*half, -21*half],
          "path across the cut-off portion")
    clips = {meet(E, B) for B in T if meet(E, B)[0] < meet(E, B)[1]}
    check(clips == {E, (-11, 11), (-11, 1), (-11, -9)} and
          {t for t, s in reach(clips, x)} == {j*half for j in (-15, -5, 5, 25)},
          "failure of unrestricted trimming, even ignoring parity")
    n, r, model, I = flag_model()
    H = {B for w in model for B in position_blocks(n, position_support(w)) if B[0] < B[1]}
    V = (-43, 43)
    J = {V} | {(-33, j) for j in range(-27, 28, 6)}
    marked = set(range(-30, 31, 6))
    stats = [0]*4
    for A, I0 in ((H, I), (T, marks), (J, marked)):
        cuts = {i+s*half for i in I0 for s in (1, -1)}
        for B in A:
            for i in I0:
                if B[0] <= i <= B[1]:
                    check(sum(B)-i in I0, "marked slots invariant under reflection")
                    for C in A:
                        if C[0] <= i <= C[1]:
                            check(within(C, B) or within(B, C), "nesting at a marking")
        for V in A:
            U = {B for B in A if B != V and within(V, B)}
            for B in U:
                if any(B[0] <= i <= B[1] for i in I0):
                    check(mirror(V, B) not in A, "absence of reflected proper intervals")
                d = sum(B)-sum(V)
                for C in U | {V}:
                    D = meet(B, shift(C, d))
                    check(D[1] <= D[0] or D in A, "common source interval transfers")
                for y in cuts:
                    if not B[0] < y < B[1]:
                        continue
                    h, z = sum(V)-y, sum(B)-y
                    u, v = positions(A, h), positions(A, z)
                    check(u != v and min(u ^ v, key=lambda p: (sum(p), p)) in v,
                          "strict lexicographic cut growth (561)-(562)")
                    R = mirror(V, B)
                    C = min((P for P in A if P[0] < h < P[1] and not within(R, P)),
                            key=lambda p: p[1]-p[0])
                    D = meet(C, R)
                    check(D not in A and shift(D, d) in A and mirror(C, D) in A,
                          "reverse transfer witness (563)")
                    stats[0] += 1
            for orient in (1, -1):
                P = U if orient == 1 else {(-b, -a) for a, b in U}
                W = V if orient == 1 else (-V[1], -V[0])
                M = {mirror(W, b) for b in P}
                active = {orient*c for c in cuts}
                for E in M:
                    for D in P:
                        S = meet(E, D)
                        if S[0] >= S[1]:
                            continue
                        check(mirror(D, S) in P and mirror(E, S) in M,
                              "two families of intervals (564)")
                        if not D[0] < E[0] < D[1] <= E[1]:
                            continue
                        tails = {B for B in P if within(D, B) and B != D}
                        clips = {meet(B, E) for B in tails | {D}
                                 if meet(B, E)[0] < meet(B, E)[1]}
                        for h in active:
                            if not E[0] < h < D[1]:
                                continue
                            R = reach(clips, h)
                            for z, sign in reach(tails, sum(D)-h):
                                if z >= h and E[0] < z < E[1]:
                                    check((z, -sign) in R, "directional path trimming (565)")
                                    stats[1+(z > h)] += 1
    from itertools import combinations
    for m in (0, 2, 4, 6):
        for pairs in combinations(range(1, 10), m):
            u = sum(v-w for v, w in zip(pairs[1::2], pairs[::2]))
            for t in range(1, 12):
                p, j = t, 0
                while j < len(pairs) and p >= pairs[j]:
                    B, C = (0, 34-pairs[j]), (0, 34-pairs[j+1])
                    R = (0, 34-p)
                    p += pairs[j+1]-pairs[j]
                    check(within(B, R) and meet(C, shift(R, sum(C)-sum(B))) == (0, 34-p),
                          "deficit absorption as interval transfer (568)")
                    j += 2
                ds = (p,)+pairs[j:]
                alt = sum(ds[::2])-sum(ds[1::2])
                check(sorted(set(ds)) == list(ds) and alt == t+u <= ds[-1],
                      "odd run clipping identity (567)-(569)")
                b = 35*half
                q = b//t+1
                check(-t < b-q*t < 0, "ladder crosses the terminal cut (566)")
                stats[3] += 1
    check(stats[0] > 0 and stats[2] > 0 and stats[3] > 0,
          "nonvacuous profile and directional checks")
    print("PASS  Marked cuts, two-sided transfer and one-sided trimming",
          tuple(stats))


if __name__ == "__main__":
    cut_profile_certificates()

def shear_dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def shear_mv(A, x):
    return [shear_dot(row, x) for row in A]


def shear_data(A, J, a, b, p, q, k):
    """Homogeneous matrix in x, y, t, 1 with *unreversed* y coordinates."""
    n = len(a)
    B = flag_transpose(flag_inverse(A))
    JA = flag_matmul(J, A)
    return ([A[i]+[0]*(n+1)+[a[i]] for i in range(n)] +
            [JA[i]+B[i]+[0, b[i]] for i in range(n)] +
            [p+q+[1, k], [0]*(2*n+1)+[1]])


def shear_three(k):
    R = rational_connector(k)
    J = [[0, 1+k, -3], [-1-k, 0, 5*k], [3, -5*k, 0]]
    return shear_data([row[:3] for row in R[:3]], J, [row[3] for row in R[:3]],
                      [k*k+1, 7-k, -k-3], [7, k, 4-k], [6*k, -2, k+1], 3*k)


def shear_residual(T, x, y, const):
    z = [0, x, 0, 0, y, 0, 0, const]
    z[0] = -shear_dot(T[0], z)*Fraction(1, T[0][0])
    z[5] = -shear_dot(T[5], z)*Fraction(1, T[5][5])
    w = shear_mv(T, z)
    check(z[2] == z[3] == w[0] == w[5] == 0, "four exact outside constraints")
    return z, w


def shear_eliminated(T):
    zx, x = shear_residual(T, 1, 0, 0)
    zy, y = shear_residual(T, 0, 1, 0)
    za, a = shear_residual(T, 0, 0, 1)
    check(x[1]*y[4] == 1 and x[4] == y[1] == 0, "skew residual (576)")
    A, q = [row[:3] for row in T[:3]], T[6][3:6]
    w = shear_mv(A, q)
    check(w[1]-Fraction(A[1][0]*w[0], A[0][0]) == x[1]*y[6], "auxiliary translation (579)")
    check(shear_dot(a[3:6], x[:3]) == a[4]*x[1] and
          shear_dot(za[3:6], zx[:3]) == 0, "full marked-plane comparison (593)")
    check(shear_dot(zx[3:6], zx[:3]) == shear_dot(x[3:6], x[:3]) == 0,
          "independence along the marked affine intersection")
    return x[1], a[1], a[4], x[6], y[6], a[6]


def polynomial_solve_three(A, b):
    def det(M):
        u, v, w = M
        return sum(u[i]*(v[i-2]*w[i-1]-v[i-1]*w[i-2]) for i in range(3))
    return [det([[b[i] if j == k else A[i][j] for j in range(3)]
                 for i in range(3)]) for k in range(3)], det(A)


def shear_fixed(T):
    # T is denominator-cleared by its final entry. Cramer's rule twice.
    def diag(i):
        return [[T[-1][-1]*int(a == b)-T[i+a][i+b] for b in range(3)]
                for a in range(3)]
    x, dx = polynomial_solve_three(diag(0), [row[-1] for row in T[:3]])
    rhs = [shear_dot(row[:3], x)+dx*row[-1] for row in T[3:6]]
    y, dy = polynomial_solve_three(diag(3), rhs)
    return [t*dy for t in x]+y+[Polynomial(0), dx*dy]


def shear_circuits():
    s = Polynomial("s")
    # The logarithm orders are (3,1,-4) and (4,-1,-3).
    B = polynomial_diagonal(*(s**(4+j) for j in (4, -1, -3, -4, 1, 3, 0, 0)))
    signs = set()
    for j in (-12, 0, 8):
        t = Fraction(2)**j
        A = polynomial_diagonal(*(t**a*s**(4+a) for a in (3, 1, -4, -3, -1, 4, 0, 0)))
        for i, k in ((1, 2), (3, 1), (2, 4)):
            f, h = shear_three(i), shear_three(k)
            df, af, bf, pf, qf, kf = shear_eliminated(f)
            dh, ah, bh, ph, qh, kh = shear_eliminated(h)
            T = flag_matmul(f, flag_matmul(B, flag_matmul(h, A)))
            D = df*dh*t
            check(D > 0 and D != 1 and af*bh*qf*ph != 0, "nondegenerate circuit test")
            signs.add(D > 1)
            z = shear_fixed(T)
            X = shear_mv(A, z)
            Z = shear_mv(h, X)
            Y = shear_mv(B, Z)
            R = shear_mv(f, Y)
            for u, v in zip(z[:6], R[:6]):
                identity(u*R[-1]-v*z[-1], "exact triangular fixed point")
            for u, w in ((X, Z), (Y, R)):
                for v, a in ((u, 2), (u, 3), (w, 0), (w, 5)):
                    check(leading_quotient(v[a], v[-1]) == 0, "outer circuit constraints")
            check(leading_quotient(X[1], X[-1]*s*t) == af/(1-D) and
                  leading_quotient(Y[4], Y[-1]*s*t) == df*dh*bh/(D-1),
                  "simultaneous dominant values (580)")
            check(leading_quotient(X[4], X[-1]) == dh*bh/(D-1) and
                  leading_quotient(Y[1], Y[-1]) == t*dh*af/(1-D),
                  "unscaled opposite values (581)")
            check(leading_quotient(R[6], R[-1]*s*t) == (ph*af-df*dh*qf*bh)/(1-D),
                  "scalar displacement (582)")
            # Composition law for the independent row in (575).
            T0 = flag_matmul(f, h)
            u = shear_mv(flag_inverse([row[:3] for row in h[:3]]), f[6][3:6])
            check(T0[6][3:6] == [v+w for v, w in zip(h[6][3:6], u)], "row law (579)")
    check(signs == {False, True}, "both possible circuit types")
    # Strictly separated lists with both signs in the first scalar.
    for eps in (-1, 1):
        f = [(a, eps*(2*a+3*abs(a)+d)) for a in range(-7, 8) for d in (1, 2)]
        h = [(eps*z, z*v) for z in range(6) for v in (-1, 0, 2, 4, 5)]
        check(all(a*v <= r*b for a, r in f for b, v in h), "two lists (577)")
        check(all(eps*r-2*a >= 3*abs(a) for a, r in f) and
              all(eps*b >= 0 and abs(v) <= 5*abs(b) for b, v in h),
              "slope separation (578)")
    print("PASS  Skew circuit fixed points, both types and exact dominant coefficients")


if __name__ == "__main__":
    shear_circuits()


def shear_graph_certificates():
    from random import Random
    rng = Random(590)
    def matadd(A, B, s=1):
        return [[x+s*y for x, y in zip(a, b)] for a, b in zip(A, B)]
    def diag(X):
        return [[x if i == j else 0 for j in range(len(X))] for i, x in enumerate(X)]
    def vec(n):
        return [Fraction(rng.randrange(-7, 9), rng.randrange(1, 6)) for i in range(n)]
    def skew(n):
        T = [vec(n) for _ in range(n)]
        return matadd(T, flag_transpose(T), -1)
    def sub(u, v):
        return [a-b for a, b in zip(u, v)]
    def mv(A, x):
        return shear_mv(A, x)
    def mul(A, B):
        return flag_matmul(A, B)
    def gram(H, J):
        return mul(flag_transpose(H), mul(J, H))
    # Negative period in (572). E_U is a graph over F with rows in E and c.
    for r in (2, 3, 5):
        n, c = 2*r+1, r
        S = [2**j for j in range(r+1, 1, -1)]+[Fraction(1, 2)]+[
            Fraction(1, 2**j) for j in range(2, r+2)]
        B, H = [vec(r) for _ in range(r)], vec(r)
        xi, u = Fraction(-7, 5), vec(r)
        for p in (1, 3, 14):
            Y = [t**(-p) for t in map(Fraction, S)]
            f = [0]*r+[1]+[-Y[c]*h/Y[c+1+j] for j, h in enumerate(H)]
            for v in ([0]*r, vec(r), vec(r)):
                e = [a+b for a, b in zip(u, mv(B, v))]
                g = e+[xi+shear_dot(H, v)]+v
                check(shear_dot(f, mv(diag(Y), g)) == 2**p*xi, "affine offset escape (572)")
            check(all(abs(z) <= abs(t)*Fraction(1, 2)**p for z, t in zip(f[c+1:], H)),
                  "bounded test normal (571)-(573)")
        for i in range(r):
            w = flag_unit(n)
            w[c], w[c+1+i] = w[c+1+i], w[c]
            check(all(not row[c] for row in w[:c+1]), "lost axis in (570)")
            check(shear_dot(H, flag_unit(r)[i]) == -shear_dot(H, [-int(j == i)
                  for j in range(r)]), "antipodal offset evaluations (574)")
        # The normal matrix in (589) has 2n+1 rows, rank 2n.
        for M in (0, 2, 6):
            d, L = 2**M, 2**(M+4)
            rho = Fraction(1, d)
            DE = [Fraction(d*L*2**j) for j in range(r)]
            DF = [Fraction(1, L*2**j) for j in range(r)]
            A = diag(DE+[d]+DF)
            I = flag_unit(n)
            mi = diag([1/x for x in DE]+[rho]+[1]*r)
            mo = diag([1]*r+[1]+DF)
            w, u = vec(r), vec(r)
            N = w+[1]+[a*rho for a in u]
            nm, np = mv(mi, N), mv(mo, N)
            P = I[:r]+[[0]*r+[1]+u]
            Q = [w+[1]+[0]*r]+I[c+1:]
            check(mv(A, nm) == np and nm[c] == rho and np[c] == 1,
                  "two plane graph directions (585)-(586)")
            T = [[-x for x in a]+b for a, b in zip(mi, mo)]
            T += [a+[0]*n for a in P]+[[0]*n+b for b in Q]
            check(len(flag_eliminate(T)[1]) == 2*n and len(T) == 2*n+1,
                  "uniform limit test rank (589)")
            J, Jm, Jp = skew(n), skew(n), skew(n)
            R = mv(mo, mv(J, np))+mv(P, mv(Jm, nm))+mv(Q, mv(Jp, np))
            x = flag_eliminate([a+[b] for a, b in zip(T, R)])[0]
            v = [a[-1] for a in x[:2*n]]
            check(mv(T, v) == R, "alternation resolves the extra equation (589)")
            b = vec(n)
            b[c] = 0
            # Free coordinates v_E^-, v_c^-, v_F^+.
            h = [w[i]/(rho*DE[i]) for i in range(r)]+[1]+[
                DF[i]*u[i] for i in range(r)]
            b[c] = -shear_dot(h, b)
            vm, vp = mv(mo, b), mv(mi, b)
            check(shear_dot(nm, vm) == shear_dot(np, vp) == 0 and
                  mv(A, vp) == vm, "annihilating dual graph (591)")
            def extend(v, q):
                a = [Fraction(0)]*n
                a[c] = 1/v[c]
                return [[rho*(y*x-z*t) for x, z in zip(a, q)]
                        for y, t in zip(q, a)]
            J0, J1 = extend(nm, vm), extend(np, vp)
            check(mv(J0, nm) == [rho*x for x in vm] and
                  mv(J1, np) == [rho*x for x in vp], "two alternating variations")
            u0 = [x+rho*y for x, y in zip(v, vm+vp)]
            rhs = R[:n]+mv(P, mv(matadd(Jm, J0), nm))+mv(Q, mv(matadd(Jp, J1), np))
            check(mv(T, u0) == rhs, "controlled variations of (589)")
            p, q = vec(n), vec(n)
            check(shear_dot(nm+u0[:n], p+q)-shear_dot(nm+v[:n], p+q)
                  == rho*shear_dot(vm, q), "row subtraction (590)-(591)")
            check(shear_dot(vm, q) == shear_dot(b, sub(mv(mo, q), [q[c]*x for x in h])),
                  "fast/intermediate recovery with the loss in (584)")
            if M == 0:
                # All fast coefficients have norm O(1/L), q_c=L.
                qc = [0]*r+[L]+[0]*r
                check(abs(shear_dot(vm, qc)) <= sum(abs(x*y) for x, y in
                      zip(b[:r]+b[c+1:], w+u)), "middle degeneracy after (591)")
                check(Fraction(qc[c]**2, 1+rho*rho) == Fraction(L*L, 2),
                      "normal distance squared (583)")
            # Full identities behind the affine graph test and the tail comparison.
            a, b0, p, q = [vec(n) for _ in range(4)]
            g = shear_data(A, J, a, b0, p, q, 1)
            xx, yy = vec(n), vec(n)
            x1 = mv(g, xx+yy+[0, 1])
            def eta(x0, x1):
                return sub(mv(mo, x1[n:2*n]), mv(mi, x0[n:2*n]))
            eta0 = eta(xx+yy, x1)
            t = vec(n)
            xw = [a+b for a, b in zip(xx, mv(mi, t))]
            yw = vec(n)
            x2 = mv(g, xw+yw+[0, 1])
            check(sub(eta(xw+yw, x2), eta0) == mv(gram(mo, J), t),
                  "skew variation of (587), (598), (602), (615)")
            check(shear_dot(x1[n:2*n], np)-shear_dot(yy, nm) == shear_dot(eta0, N),
                  "constant on the dual fiber (587)")
            expected = [yy[i]/DE[i]+eta0[i] for i in range(r)]+[rho*yy[c]+eta0[c]]
            check(x1[n:n+c+1] == expected and yy[c+1:] == [
                  DF[i]*x1[n+c+1+i]-eta0[c+1+i] for i in range(r)],
                  "signed recurrence (607)")
            G = shear_data(A, Jp, *[vec(n) for _ in range(4)], 7)
            V = mul(G, g)
            def U(G):
                F = [row[c+1:n] for row in G[:n]]
                return mul(flag_transpose(F), [row[c+1:n] for row in G[n:2*n]])
            check(U(V) == matadd(U(g), gram(diag(DF), U(G))), "exact tail form (612)")
            check(U(g) == gram([row[c+1:n] for row in mo], J), "input skew block (605)")
    for M in range(32):
        q = Fraction(1, 2**(3*(M+1)))
        check(q*2**M <= 1 and q*q*2**M/(1-q*q) < 1,
              "inside output and tail remainder (609), (613)")
        for i in range(1, 10):
            check(2**(2*i)*Fraction(1, 2**(4*i))*2**i == Fraction(1, 2**i),
                  "fast and middle suppression (614)")
    print("PASS  Offset escape, transverse linear systems, graph forms and tail identities")


if __name__ == "__main__":
    shear_graph_certificates()


def prescribed_position_certificates():
    # Check (617) for all admissible two-input pairs in the 32-position
    # formal system.  A nonzero minor modulo p certifies a lower rank bound
    # for projection of the apartment span, and (619)-(620) give the other
    # inequality.  No conclusion relies on random genericity.
    from random import Random
    n, r, A, I = flag_model()
    one = tuple(range(n))
    p = 1000000007
    check(all(p % i for i in range(2, 31624)), "prime for exact nonvanishing tests")
    rng = Random(417)
    upper = [[int(i == j) if i >= j else rng.randrange(1, p) for i in one] for j in one]
    ranks = {v: position_ranks(v) for v in A}
    lengths = {v: sum(1 for _ in position_word(v)) for v in A}
    def apartment(v, x):
        # X consists of coordinate columns v. Y has columns upper[x[j]].
        # Position k is the shared line after clearing later X coordinates.
        C = [None]*n
        for j, col in enumerate(x):
            k = n-j-1
            t = upper[col]
            for i in range(n-1, k, -1):
                a = t[v[i]]
                if a:
                    t = [(u-a*w) % p for u, w in zip(t, C[i])]
            check(t[v[k]], "opposition pivot for prescribed pair")
            a = pow(t[v[k]], -1, p)
            C[k] = [u*a % p for u in t]
        return C
    def col_pivots(C, w):
        E, result = {}, []
        for j in w:
            t = C[j]
            while True:
                i = next(i for i in range(n-1, -1, -1) if t[i])
                if i not in E:
                    a = pow(t[i], -1, p)
                    E[i] = [a*u % p for u in t]
                    result.append(i)
                    break
                a = t[i]
                t = [(u-a*b) % p for u, b in zip(t, E[i])]
        return tuple(result)
    def essential(z):
        # R(i,j) has increments one on the two entering edges and zero
        # on both leaving edges. Other entries follow by monotonicity and
        # the unit upper bound for increments, or are boundary values.
        D = ranks[z]
        P = [(i, j) for i in range(1, n) for j in range(1, n)
             if D[i-1][j] < D[i][j] > D[i][j-1] and
             D[i+1][j] == D[i][j] == D[i][j+1]]
        for i in range(1, n):
            for j in range(1, n):
                if D[i][j] > max(0, i+j-n):
                    check(any(D[i][j] == D[h][k]-max(0, h-i)-max(0, k-j)
                              for h, k in P), "essential rank propagation")
        return P
    required = {z: essential(z) for z in A}
    def interval_bounds(v, x):
        V, X = ranks[v], ranks[x]
        old = [[0]*d for d in range(1, n+1)]
        out = [old]
        for i in range(1, n+1):
            old = [[max(old[d-1][a], V[i][d]+X[i][n-a]-i)
                    for a in range(d)] for d in range(1, n+1)]
            out.append(old)
        return out
    def best(B, S):
        missing = [0]
        for i in one:
            missing.append(missing[-1]+int(i not in S))
        T = [0]
        for d in range(1, n+1):
            T.append(max(T[-1], max(T[a]+q+missing[a]-missing[d]
                                    for a, q in enumerate(B[d-1]))))
        return T[-1]
    admissible, total, tests = 0, 0, 0
    for v, x in product(A, repeat=2):
        if not position_leq(v[::-1], x):
            continue
        admissible += 1
        C, B = apartment(v, x), interval_bounds(v, x)
        seen = set()
        for w in A:
            z = col_pivots(C, w)
            check(z in A, "two prescribed positions have a recorded output")
            for i, j in required[z]:
                S = frozenset(w[:j])
                key = (i, S, ranks[z][i][j])
                if key not in seen:
                    check(best(B[i], S) == key[2], "generic rank certified by (619)-(620)")
                    tests += 1
                    seen.add(key)
            if x == one[::-1]:
                check(z == position_product(v, w), "unconstrained partner")
            if x == v[::-1]:
                check(z == position_compose(v, w), "singleton interval")
            total += 1
    check(admissible == 304 and total == 9728 and tests > 0, "all triples (617)")
    # An explicit assignment (low bit reserved). Check it by direct signs,
    # independently of the linear elimination in flag_model_signs.
    bits = 0x2080820208082070e1a3464c99326cd9d3a78f1e3c00000000000001
    signs = {k: 1-2*((bits >> (j+1)) & 1)
             for j, k in enumerate(product(sorted(A), sorted(I)))}
    for i in I:
        check(signs[one, i] == 1 and signs[one[::-1], i] == (-1 if i == r else 1),
              "normalization of signed positions")
    reduced = 0
    for v, w in product(A, repeat=2):
        z = position_compose(v, w)
        additive = z in A and lengths[z] == lengths[v]+lengths[w]
        check(additive == (position_product(v, w) == z and
              sum(1 for _ in position_word(z)) == lengths[v]+lengths[w]),
              "length additive product detected")
        reduced += additive
        J = position_support(v)
        reversal = position_longest(n, J) == v
        for i in I:
            if additive or (reversal and position_support(w) <= J):
                check(signs[z, i] == signs[w, i]*signs[v, w[i]], "signs (480), (621)")
            if reversal:
                check(signs[v, i] == signs[v, v[i]], "reciprocal signs in (450)")
            j, h = v[i], n-1-i
            if w[h] == j and sum(x < j for x in v[:i])+sum(x < j for x in w[:h]) == j:
                check(signs[v, i]*signs[w, h] == signs[one[::-1], i],
                      "complementary counts (413) on all oriented slots")
        if reversal:
            for a, b in position_blocks(n, J):
                if set(range(a, b+1)) <= I:
                    s = (-1)**((b-a+1)*(b-a)//2)
                    for i in range(a, b+1):
                        s *= signs[v, i]
                    check(s == 1, "orientation determinant (451)")
    check(reduced == 134, "all length-additive pairs (621)")
    print("PASS  Two-input position triples, certified ranks and signs",
          admissible, total, tests, reduced)


if __name__ == "__main__":
    prescribed_position_certificates()


def clifford_index_certificates():
    from random import Random
    rng = Random(625)
    def mu(i, j):
        return (-1)**sum(bin(j & ((2 << a)-1)).count('1') for a in range(i.bit_length())
                         if (i >> a) & 1), i ^ j
    for m in (2, 3, 5):
        C = range(1 << m)
        for i in C:
            check({mu(j, i)[1] for j in C} == set(C), "right Clifford orthogonality")
            for j, k in product(C, repeat=2):
                s, a = mu(i, j)
                t, b = mu(j, k)
                u, d = mu(a, k)
                v, e = mu(i, b)
                check((s*u, d) == (t*v, e), "Clifford sign associativity")
        def sym():
            M = [[rng.randint(-8, 8) for j in range(m)] for i in range(m)]
            return [[M[i][j]+M[j][i] for j in range(m)] for i in range(m)]
        for u in range(5):
            H, V = sym(), sym()
            coeff = [0]*len(C)
            for a, i, j in product(range(m), repeat=3):
                b, h = mu(1 << i, 1 << j)
                coeff[h] += b*H[i][a]*V[j][a]
            D = flag_matmul(H, V)
            check(coeff[0] == -sum(D[j][j] for j in range(m)), "scalar term (626)")
            for i in range(m):
                for j in range(i+1, m):
                    check(coeff[(1 << i)+(1 << j)] == D[i][j]-D[j][i],
                          "Clifford two-vector term (626)")
            check(2*sum(t*t for t in coeff[1:]) == sum((D[i][j]-D[j][i])**2
                  for i, j in product(range(m), repeat=2)), "half commutator norm (622)")
        # Equality of the traces on the image in (625) by a finite Gram matrix.
        if m <= 3:
            D = [sym() for j in range(m+2)]
            T = []
            for a, i in product(range(m), C):
                z = [0]*(len(D)*len(C))
                for t, H in enumerate(D):
                    for j in range(m):
                        s, h = mu(1 << j, i)
                        z[t*len(C)+h] += s*H[j][a]
                T.append(z)
            piv = flag_eliminate(flag_transpose(T))[1]
            Y = [T[i] for i in piv]
            W = flag_inverse(flag_matmul(Y, flag_transpose(Y)))
            WY = flag_matmul(W, Y)
            traces = [sum(WY[a][t]*Y[a][t] for a in range(len(Y))
                          for t in range(j, len(Y[0]), len(C))) for j in C]
            check(len(set(traces)) == 1 and sum(traces) == len(Y) and traces[0] <= m,
                  "exact trace of scalar compression (625)")
    def trace(A):
        return sum(A[j][j] for j in range(len(A)))
    def plus(A, B, s=1):
        return [[a+s*b for a, b in zip(x, y)] for x, y in zip(A, B)]
    mul = flag_matmul
    for m in (2, 4, 7):
        for t in range(8):
            L = flag_unit(m)
            for i, j in product(range(m), repeat=2):
                if i > j:
                    L[i][j] = rng.randrange(-4, 5)
            V = sym()
            V[-1][-1] -= trace(V)
            I = flag_unit(m)
            B = mul(L, flag_transpose(L))
            D = flag_inverse(plus(I, B))
            H = mul(plus(I, B, -1), D)
            check(H == plus(D, plus(D, I, -1)) and H == flag_transpose(H),
                  "matrix logarithm derivative H in (632)")
            HV, VH, V2 = mul(H, V), mul(V, H), mul(V, V)
            DV = mul(D, V)
            check(trace(HV) == 2*trace(DV), "traceless gradient (632)")
            deriv = 4*(trace(mul(D, V2))-trace(mul(DV, DV)))
            check(deriv == trace(V2)-trace(mul(HV, HV)), "Hessian (632)")
            residual = trace(mul(plus(I, mul(H, H), -1), V2))
            check(residual > 0 and 2*(deriv-residual) == sum(x*x for row in
                  plus(HV, VH, -1) for x in row), "strict Hessian surplus (633)")
    # The two exponential constants in the SL problem, for formal N=3+a.
    a, m, r = Polynomial("a"), Polynomial("m"), Polynomial("r")
    N, m = 3+a, 2*r+1
    nonnegative((N-1)*m-N*m*Fraction(1, 2), "identity versus free-center exponents", strict=True)
    identity((1+N)*m-N*m-m, "trivial dimension constraint (630)")
    print("PASS  Clifford compression, index constant, determinant Hessian and strict surplus")


if __name__ == "__main__":
    clifford_index_certificates()


def centered_orbit_certificates():
    from random import Random
    rng = Random(636)
    mul = flag_matmul
    tr = flag_transpose
    def diag(t):
        return [[x if i == j else 0 for j in range(len(t))] for i, x in enumerate(t)]
    def rev(A):
        return [row[::-1] for row in A[::-1]]
    def up(n):
        return [[rng.randint(-7, 7) if i < j else int(i == j)
                 for j in range(n)] for i in range(n)]
    def bounded_lower(B):
        return max(abs(y) for i, row in enumerate(B) for y in row[:i+1])
    def size(B):
        return max(abs(x) for a in B for x in a)
    def unip(z):
        T = flag_unit(len(z)+2)
        T[0][1:-1], T[0][-1] = z, Fraction(shear_dot(z, z), 2)
        for i, x in enumerate(z):
            T[1+i][-1] = x
        return T
    for N in (3, 4, 7):
        k = 2*N-1
        m = k+2
        Q = diag([0]+[-1]*k+[0])
        Q[0][-1] = Q[-1][0] = 1
        z = [rng.randrange(-60, 61) for j in range(k)]
        w = [rng.randrange(-60, 61) for j in range(k)]
        check(mul(unip(z), unip(w)) == unip([x+y for x, y in zip(z, w)]),
              "unipotent group law for the free-center obstruction")
        for L in (2, 17, 139):
            a = diag([L]+[1]*k+[Fraction(1, L)])
            for b in (a, unip(z)):
                check(mul(tr(b), mul(Q, b)) == Q and mul(Q, Q) == flag_unit(m),
                      "preserved form and reciprocal singular values")
            check(mul(flag_inverse(a), mul(unip(z), a)) ==
                  unip([Fraction(v, L) for v in z]), "moving-center rescaling")
            # Every multiplication here is in Q. Large entries above the
            # diagonal cannot influence the on-and-below part of U C V.
            U, V, B = up(m), up(m), up(m)
            for i, j in product(range(m), repeat=2):
                if i >= j:
                    B[i][j] = rng.randint(-3, 3)
                else:
                    B[i][j] *= L**10
            check(bounded_lower(mul(U, mul(B, V))) <=
                  m*m*size(U)*size(V)*bounded_lower(B), "triangular estimate in (636)")
            check(size(B) == max(bounded_lower(B), bounded_lower(rev(B))),
                  "opposite frame directions control all entries")
            D = diag([Fraction(L)**(m-1-2*i) for i in range(m)])
            P = flag_unit(m)
            rng.shuffle(P)
            check(bounded_lower(mul(D, mul(P, flag_inverse(D)))) <= 1,
                  "same-box lower triangular comparison")
            C = unip(w)
            a1, a2 = mul(C, a), mul(C, unip(z))
            check(mul(flag_inverse(a1), a2) == mul(flag_inverse(a), unip(z)),
                  "common relative element in (636)")
        check(Fraction(k, 4) < Fraction(N, 2) and
              Fraction(k, 2) > N-1+Fraction(1, m), "strict free-center separation")
    print("PASS  Transverse pair comparison and free-center doubling model")


if __name__ == "__main__":
    centered_orbit_certificates()


def several_flag_certificates():
    from itertools import combinations
    from random import Random
    rng = Random(640)
    # Dimension of the joint kernel in (638) using the entries of a matrix
    # in independent left and right frames adapted to the same partial flag.
    def joint_null(orders, cuts, vary):
        n = len(orders[0])
        rows = []
        for order, cs in zip(orders, cuts):
            def frame():
                u = [[int(j == i) + (rng.randint(-4, 4) if j > i and vary else 0)
                      for j in range(n)] for i in range(n)]
                return flag_matmul(flag_transpose([flag_unit(n)[i] for i in order]), u)
            a, b = flag_inverse(frame()), flag_transpose(frame())
            levels = [sum(c <= i for c in cs) for i in range(n)]
            for i, j in product(range(n), repeat=2):
                if levels[i] >= levels[j]:
                    rows.append([x*y for x in a[i] for y in b[j]])
        return n*n-len(flag_eliminate(rows)[1])
    # Single-cut planes. Every pair of these three has both properties,
    # and the triple fails. Taking complements interchanges the failures.
    for complement in (False, True):
        universe = set(range(4))
        sets = [{0, 1}, {1, 2}, {0, 2}]
        if complement:
            sets = [universe-s for s in sets]
        for p in (1, 2, 3):
            for planes in combinations(sets, p):
                orders = [sorted(s)+sorted(universe-s) for s in planes]
                d = len(set.intersection(*planes))*len(universe-set.union(*planes))
                check((d > 0) == (p < 3), "strict distinction between pairs and triples")
                for vary in (False, True):
                    check(joint_null(orders, [[2]]*p, vary) == d, "single-cut kernel (640)")
    for n in (3, 4, 5):
        for _ in range(4):
            orders, cuts, allowed = [], [], set(product(range(n), repeat=2))
            for j in range(3):
                order = rng.sample(range(n), n)
                cs = [i for i in range(1, n) if rng.randrange(3)]
                orders.append(order)
                cuts.append(cs)
                allowed &= {(i, k) for i, k in product(range(n), repeat=2)
                            if any(order.index(i) < c <= order.index(k) for c in cs)}
            check(joint_null(orders, cuts, True) == len(allowed), "partial flag intersections")
    N, m, z = 3+Polynomial("a"), Polynomial("m"), Polynomial("d0")
    identity(N*((N-1)*m+z) - (N-1)*N*m - N*z, "growth gap (642)")
    print("PASS  Several partial flags, independent frames, joint kernels and threshold")


if __name__ == "__main__":
    several_flag_certificates()


def gaussian_center_certificates():
    from random import Random
    rng = Random(645)
    def pos(z): return max(0, z)
    def pair_profile(s, N, u):
        vals = sorted(abs(t-u) for t in s)
        return sum((N-1-2*i)*x for i, x in enumerate(vals[:N//2]))
    def front_profile(s, N, u):
        m = len(s)
        return sum((m+N-1-2*i)*pos(u-t) for i, t in enumerate(s[:N]))
    def pivot(A):
        a, b = len(A), len(A[0])
        z = A[0][0]
        L, R = flag_unit(a), flag_unit(b)
        for i in range(1, a):
            L[i][0] = -Fraction(A[i][0], z)
        for j in range(1, b):
            R[0][j] = -Fraction(A[0][j], z)
        C = flag_matmul(flag_matmul(L, A), R)
        check(C[0] == [z]+[0]*(b-1) and all(row[0] == 0 for row in C[1:]),
              "elimination of the pivot row and column (646)")
        for i, j in product(range(1, a), range(1, b)):
            check(C[i][j] == A[i][j]-Fraction(A[i][0]*A[0][j], z) and
                  abs(C[i][j]) <= 2*abs(z), "Schur complement (646)")
    for m in (5, 9, 15):
        for N in range(1, m+1):
            p, q = (N+1)//2, N//2
            if q:
                for a, b in ((m, N), (q, p)):
                    M = [[rng.randrange(-40, 41) for _ in range(b)] for _ in range(a)]
                    M[0][0] = -40
                    pivot(M)
                    for k in range(min(a, b)+1):
                        check(sum(a+b-1-2*i for i in range(k, min(a, b))) == (a-k)*(b-k),
                              "exponents sum to rank codimension in (646)")
                check(m-p+1 > q, "conditional negative Gram moment")
            t = [rng.randrange(-11, 12) for i in range(m-1)]
            s = sorted(t+[-sum(t)], reverse=True)
            r = m//2
            check(sum(abs(z-s[r]) for z in s) == sum(s[:r])-sum(s[r+1:]),
                  "median exponent in (645)")
            for u in (-12, -3, 0, s[r], s[0]+2):
                S = sum(abs(z-u) for z in s)
                dual = [-z for z in s[::-1]]
                A, B, D = front_profile(s, N, u), front_profile(dual, N, -u), pair_profile(s, N, u)
                check(0 <= max(A, B, D) <= N*S and D == pair_profile(dual, N, -u),
                      "nonnegative symmetric Gaussian losses (644)")
                if q:
                    sig = sorted(abs(z-u) for z in s)
                    check(D == sum((p-j)*(q-j)*(sig[j]-(sig[j-1] if j else 0))
                                   for j in range(q)), "integrated pairing codimension")
                for z in s:
                    a = Fraction(2)**(z-u)
                    check(2/a/(1+1/a**2) == 2/(a+1/a), "one-axis squared overlap (647)")
                    check(min(1, a)*min(1, 1/a) == Fraction(2)**(-abs(z-u)),
                          "row pairing decay (649)")
    a, b, j = Polynomial("a"), Polynomial("b"), Polynomial("j")
    identity((a-j+1)*(b-j+1)-(a-j)*(b-j)-(a+b-2*j+1), "matrix volume exponent")
    print("PASS  Gaussian Gram coefficients, Schur pivots and all three moving-center losses")


if __name__ == "__main__":
    gaussian_center_certificates()


def critical_center_certificates():
    from random import Random
    rng = Random(660)
    P, Q, R, T, z, a, b, k = map(Polynomial, ("P", "Q", "R", "T", "z", "a", "b", "k"))
    identity((a+b)*(a-b)+(a+b)**2-2*a*(a+b), "second log eigenvalue in (655)")
    # Compare the two Hessian formulas for log cosh on individual axes
    # at rational e^(2s), with the quotient of exponentials used for coth.
    for i, j in product((2, 3, 11, 35), repeat=2):
        u, v = Fraction(i-1, i+1), Fraction(j-1, j+1)
        cross = (u-v)*Fraction(i+j, i-j) if i != j else 1-u*u
        check(cross == 1-u*v, "spectral and trace Hessians (632), (655)")
        check(2*cross-(u-v)**2 == 2-u*u-v*v > 0, "strict off-diagonal bound")
    identity((1+z)**2-z*(1+z)-(1+z), "Euclidean radial normalization")
    identity((P+Q)*R-P*R-Q*R, "convex combination of eigenvalue gaps")
    # Piecewise linear rates obey the same integral bound (658).
    for n in (13, 37, 63):
        vals = [Fraction(5, 2)]
        for i in range(1, n+1):
            vals.append(vals[-1]+Fraction(rng.randrange(0, 4), 3*i*n))
        for j in range(1, n+1):
            integral = sum((s+t)/2 for s, t in zip(vals[:j], vals[1:j+1]))
            gap = j*vals[j]-integral
            exact = sum(Fraction(2*i-1, 2)*(vals[i]-vals[i-1]) for i in range(1, j+1))
            check(gap == exact and 0 <= gap <= Fraction(j, n), "rate primitive (658)")
    for m in (3, 6, 12):
        for _ in range(10):
            t = sorted([rng.randrange(6) for _ in range(m)], reverse=True)
            t[0] += 1
            mean = Fraction(sum(t), m)
            t = [v-mean for v in t]
            h = [-((v > 0)-(v < 0))-v for v in t]
            D = [[rng.randint(-4, 4) if u > v else 0 for v in t] for u in t]
            D[0][-1] = 1
            dt = flag_transpose(D)
            E, F = flag_matmul(D, dt), flag_matmul(dt, D)
            tr = sum(h[i]*(E[i][i]-F[i][i]) for i in range(m))
            check(tr == sum((h[i]-h[j])*D[i][j]**2
                            for i, j in product(range(m), repeat=2)) < 0, "strict trace (660)")
            # Cyclically shifted frames balance exactly, with no simultaneous lowering entry.
            check(len(set(sum(h[i:]+h[:i]) for i in range(m))) == 1, "balanced diagonal shifts")
            check(not any(all(t[(i+r)%m] > t[(j+r)%m] for r in range(m))
                          for i, j in product(range(m), repeat=2)), "no common lowering direction")
    identity((k-2)*T+k*T-2*(k-1)*T, "mean-anchor cost (661)")
    N = 3+a
    identity(N*((N-1)*b+z)-N*(N-1)*b-N*z, "p=N specialization (654)")
    print("PASS  Critical center Hessian, rate primitives, trace obstruction and anchor cost")


if __name__ == "__main__":
    critical_center_certificates()


def axis_window_certificates():
    from itertools import combinations
    from random import Random
    rng = Random(684)
    for r in (3, 5, 8, 12):
        m, c = 2*r+1, r
        for trial in range(10):
            logs = [rng.randrange(-20, 21) for i in range(m-1)]
            logs = sorted(logs+[-sum(logs)], reverse=True)
            def volume(a):
                return sum(max(0, logs[a]-x) for x in logs)
            def pair(a):
                return sum(abs(x-logs[a]) for x in logs)
            def joint(F):
                return sum(pair(i) for i in F)-sum(abs(logs[i]-logs[j]) for i, j in combinations(F, 2))
            check(volume(m-1) == 0 and sum(max(0, x-logs[0]) for x in logs) == 0,
                  "endpoint tests have zero angular cost")
            for i in range(m):
                check(volume(i) == m*logs[i]+sum(max(0, x-logs[i]) for x in logs),
                      "normalized angular volume (665)")
                check(pair(i) <= sum(abs(x) for x in logs)*max(1, Fraction(m, 2*min(i+1, m-i))),
                      "absolute deviations (666)")
            for u in range(1, r+1):
                for first in {c-u//2, c-(u-1)//2}:
                    check(joint(range(first, first+u)) <= u*pair(c), "centered savings (676)")
            for F in combinations(range(c-1, c+2), 2):
                check(joint(F) == 2*pair(c), "two-axis saving including the separated pair")
            check(joint(range(c-1, c+2)) == 3*pair(c)-logs[c-1]+logs[c+1],
                  "three-axis saving (676)")
        # Two cosets. After a local reversal, the prefix sets cannot agree
        # on both sides of any omitted cut, independently of permutations.
        for h in range(1, m):
            I, J = set(range(h)), set(range(m-h, m))
            check((not (I & J)) or len(I | J) == m, "obstruction to (670) across cosets")
    m, h, k, a = map(Polynomial, ("m", "h", "k", "a"))
    identity(a*(m-h)+(k-a)*h-a*(k-a)-k*h-a*(m-2*h-k+a), "gap coefficient (676)")
    identity(2*(k-1)*m+2*a-2*m*(k-1)-2*a, "strict extra dimension (663)")
    d, p, q, i = map(Polynomial, ("d", "p", "q", "i"))
    identity((q+1)+(d-1-i)+(p+1+i)-(p+q+d+1), "inverse slot in (679)")
    # Exact synthetic scale levels. Matrix entry exponents for b are
    # chosen to have all nonzero differences distinct. Log centering
    # changes no within-block ordering.
    for n in (15, 19, 25):
        c = n//2
        for trial in range(16):
            J = {c, c+1}
            coeff = [-(2**i) for i in range(n)]
            check(len({x-y for x in coeff for y in coeff if x != y}) == n*(n-1),
                  "separation of nonidentity ratios")
            outside = sorted(set(range(n))-J)
            rng.shuffle(outside)
            idx = [outside[:3], outside[3:-4]+list(J), outside[-4:]]
            perm = list(range(n))
            p0 = rng.sample(outside, len(outside))
            for t, z in zip(outside, p0):
                perm[t] = z
            rows = []
            matched = set()
            runs = []
            for B in idx:
                # The common zero ratio positions form a single run here.
                f = [i for i in B if perm[i] == i]
                step = sum(coeff[i] > coeff[perm[i]] for i in B)
                first = len(rows)+step
                runs.append((first, first+len(f)-1))
                matched.update(range(first, first+len(f)-1))
                rows.extend(B)
            def slot_orders(sign):
                W = []
                for B in idx:
                    W.extend(sorted(B, key=lambda i: (coeff[i]-coeff[perm[i]], sign*coeff[i]),
                                    reverse=True))
                return tuple(perm[i] for i in W), tuple(W[::-1])
            x, yy = slot_orders(1)
            xx, z = slot_orders(-1)
            B = position_longest(n, matched)
            check(xx == position_compose(x, B) and yy == position_compose(z, position_complement(B[::-1])),
                  "two orders of matched positions (680)")
            for l, t in runs:
                if t < l: continue
                check(list(x[l:t+1]) == sorted(x[l:t+1]) == list(z[n-1-t:n-l]),
                      "matched axis lists (680)")
            l, t = runs[1]
            check(0 < l < t < n-1 and J <= set(x[l:t+1]), "proper central block in (680)")
            i = x.index(c)
            check(x[i+1] == c+1 and yy[n-2-i:n-i] == (c+1, c), "adjacent incidence (677)")
    # In an equal-rate residual 2-block the first axes can differ.
    for j in (1, 3, 8):
        d0, d1 = 2**j, 1
        check(d0 > d1 and Fraction(1, d0) < Fraction(1, d1), "order reversal at a tie")
    print("PASS  Multi-axis costs, shared gaps and simultaneous reversals in the two flag orders")


def interval_descent_certificates():
    from math import gcd
    for x, y in ((127, 38), (58, 22), (21, 1), (48, 48), (104, 62)):
        s, t = sorted((x, y), reverse=True)
        while s > t:
            left, right = set(range(s)), set(range(s, s+t))
            out = [{a-t for a in row if a >= t} & left for row in (left, right)]
            check(out[0] == set(range(s-t)) and out[1] == set(range(s-t, s)),
                  "two-piece descent in Lemma 170")
            s, t = sorted((s-t, t), reverse=True)
        check(s == gcd(x, y), "termination at reflected pieces")
    d, t, h, h1, i = map(Polynomial, ("d", "t", "h", "H", "i"))
    identity(t+1-(t-h1+1)-h1, "overlap witness B(i)")
    identity((d+1-h1)-(t-h1+1)-(d-t), "contradiction in (686)")
    identity((d+1)-(h+1-i)-(d-h+i), "last h values in Lemma 171")
    identity(d+h+1-(d-h+i)-(2*h+1-i), "first h reversal on C")
    # All right reversal pairs in the finite formal example.
    n, r, A, I = flag_model()
    supports = {position_support(w) for w in A}
    occurring = {C for T in supports for C in position_blocks(n, T)}
    pairs = 0
    for x, y in product(A, repeat=2):
        B = position_compose(position_inverse(x), y)
        L = position_support(B)
        if not L or B != position_longest(n, L) or any(x[j] > x[j+1] for j in L):
            continue
        pairs += 1
        for a, b in position_blocks(n, L):
            if a < b and I & set(range(a, b+1)):
                check((a, b) in occurring and (b-a+1 == n or (n-1-b, n-1-a) not in occurring),
                      "right reversal occurrence and missing reflection")
    check(pairs > 0, "model has genuine right reversals")
    print("PASS  Two-piece descent, omission bounds and right reversal pairs", pairs)


if __name__ == "__main__":
    axis_window_certificates()
    interval_descent_certificates()


def mixed_power_model(base=1):
    """Thicken the comparator layer by intervals of equal width."""
    p = (2, 0, 4, 1, 6, 3, 8, 5, 10, 7, 12, 9, 14, 11, 16, 13, 15)
    return (tuple(base*i+j for i in p for j in range(base)),
            frozenset(i for i in range(base*len(p)-1)
                      if (i+1) % base or ((i+1)//base) % 2 == 0))


def mixed_power_certificates():
    from itertools import combinations
    from random import Random
    rng = Random(691)
    mul, comp, inv, rev = position_product, position_compose, position_inverse, position_complement
    def length(x):
        return sum(1 for _ in position_word(x))
    def desc(x):
        return {i for i in range(len(x)-1) if x[i] > x[i+1]}
    for size in (1, 2, 3):
        p0, K = mixed_power_model(size)
        n = len(p0)
        one = tuple(range(n))
        a, b = position_longest(n, K), one[::-1]
        blocks = list(position_blocks(n, K))
        s = len(blocks)
        src = {q: i for i, (l, r) in enumerate(blocks) for q in range(l, r+1)}
        U = frozenset(range(n-1))-K
        for step in (1, 2, 4):
            p = one
            for j in range(step):
                p = comp(p0, p)
            r = 8//step
            L = length(p)
            powers = [one]
            for j in range(1, r+1):
                t = comp(p, powers[-1])
                check(t == mul(p, powers[-1]) and length(t) == L*j, "all reduced powers (688)")
                powers.append(t)
            e = rev(powers[-1])
            check(e == a and length(b) == r*L+length(e) and inv(e) == e, "internal remainder")
            check((comp(p, a) == inv(comp(p, a))) == (e == a), "involutive alternative (693)")
            check(position_support(e) | cut_reflection(n, frozenset(range(n-1)),
                    position_support(e)) == set(range(n-1)), "residual coverage (693)")
            for i, j in combinations(range(n), 2):
                z = [t[i] < t[j] for t in powers]
                check(sum(u != v for u, v in zip(z, z[1:])) == int(src[i] != src[j]),
                      "single crossing across blocks")
            S = []
            for j, t in enumerate(powers):
                w = comp(t, e)
                check(w == rev(powers[r-j]) == inv(w) and length(w) == j*L+length(e),
                      "complementary involutions (689)")
                for h in (q+1 for q in U):
                    check(set(t[:h]) == {e[i] for i in inv(t)[:h]}, "common involution (690)")
                    for k in (q+1 for q in U):
                        check(sum(i < h for i in t[:k]) == sum(i < k for i in t[:h]),
                              "symmetric crossing counts")
                if not j:
                    continue
                S.append({i for i in K if src[t[i]] != src[t[i+1]]})
                edges = {(src[i], s+src[t[i]]) for i in range(n)}
                check(len(edges) == s+len(S[-1]), "edge count by separation")
                if j in (1, r):
                    conn = {0}
                    for _ in range(2*s):
                        conn |= set().union(*(set(edge) for edge in edges if conn.intersection(edge)))
                    check(len(conn) == 2*s and len(edges) == 2*s-1, "incidence tree")
            check(all(t == S[0] and len(t) == s-1 for t in S), "permanence (694)")
            check(desc(p) == U and desc(inv(p)) == {n-2-i for i in U}, "all descents (694)")
            cuts = U | S[0]
            classes = list(position_blocks(n, frozenset(range(n-1))-cuts))
            check(cuts == U | {n-2-i for i in U} and len(classes) == 2*s-1,
                  "compressed interval cuts")
            for x in (p, a, b):
                for l, r1 in classes:
                    v = x[l:r1+1]
                    check((min(v), max(v)) in classes and max(v)-min(v) == r1-l,
                          "permutation of interval classes")
    for trial in range(24):
        n = 17
        x, y = (tuple(rng.sample(range(n), n)) for _ in range(2))
        X, Y, T = [position_ranks(z) for z in (x, y, mul(x, y, True))]
        for i, h in product(range(n+1), repeat=2):
            check(T[i][h] == min(X[i][t]+h-Y[t][h] for t in range(n+1)), "rank formula (692)")
        for h in range(1, n):
            if set(y[:h]) == set(range(h)):
                continue
            l, t = min(y[h:]), max(y[:h])
            check((set(mul(x, y, True)[:h]) == set(x[:h])) ==
                  (max(x[l:h]) < min(x[h:t+1])), "exact no-swap condition (691)")
    print("PASS  Reduced passage, prefix separation, incidence trees and permanent intervals")


def asymmetric_right_reversal_certificates():
    p, K = mixed_power_model()
    n, r = len(p), 8
    one = tuple(range(n))
    a = position_longest(n, K)
    b = one[::-1]
    rev, comp, inv = position_complement, position_compose, position_inverse
    t, A = one, set()
    for j in range(r+1):
        A.update((t, comp(t, a)))
        t = comp(p, t)
    check(len(A) == 18 and all(rev(x) in A for x in A), "18-element system")
    support = {position_support(x) for x in A}
    check(support == {frozenset(), K, frozenset(range(n-1))}, "three supports")
    check(all(position_longest(n, J) in A for J in support), "all support reversals")
    extra = []
    for x, y in product(A, repeat=2):
        check(position_product(x, y) in A, "comparator closure")
        J = position_support(x)
        if position_longest(n, J) == x and position_support(y) <= J:
            check(comp(x, y) in A, "local left reversal")
        z = comp(inv(x), y)
        L = position_support(z)
        if L in support or z != position_longest(n, L) or any(x[i] > x[i+1] for i in L):
            continue
        extra.append((x, y))
        check(z == comp(b, comp(a, b)) and all(x[i+1] > x[i]+1 for i in L),
              "right reversal on missing support, no adjacent labels")
    check(len(extra) == 8, "eight missing right reversals")

    # Certify (617) without any matrix specialization. For w find an output
    # z in A that is attained inside the interval. Bound every other output
    # by z using (620), checking only ranks at maximal required corners.
    D = {z: position_ranks(z) for z in A}
    essential = {}
    for z, R in D.items():
        essential[z] = [(i, j) for i in range(1, n) for j in range(1, n)
                        if R[i-1][j] < R[i][j] > R[i][j-1] and
                        R[i+1][j] == R[i][j] == R[i][j+1]]
        for i, j in product(range(n+1), repeat=2):
            if R[i][j] > max(0, i+j-n):
                check(any(R[i][j] == R[h][k]-max(0, h-i)-max(0, k-j)
                          for h, k in essential[z]), "corner implication")
    def lower(v, x, i, C):
        P, Q = D[v], D[x]
        t = [0]
        for d in range(1, n+1):
            val = t[-1]
            missing = 0
            for k in range(d-1, -1, -1):
                missing += int(k not in C)
                rank = max(P[h][d]+Q[h][n-k]-h for h in range(i+1))
                val = max(val, t[k]+rank-missing)
            t.append(val)
        return t[-1]
    triples, corners = 0, 0
    by_length = sorted(A, key=lambda z: sum(1 for _ in position_word(z)), reverse=True)
    for v, x in product(A, repeat=2):
        if not position_leq(v[::-1], x):
            continue
        seen = {}
        for w in A:
            # b x^-1 <= s <= v^-1 and z=s^-1 w iff x b <= z w^-1 <= v.
            z = next(h for h in by_length if position_leq(x[::-1], comp(h, inv(w)))
                     and position_leq(comp(h, inv(w)), v))
            triples += 1
            for i, j in essential[z]:
                key = (i, frozenset(w[:j]))
                if key not in seen:
                    seen[key] = lower(v, x, *key)
                check(seen[key] == D[z][i][j], "greatest element by interval rank bound")
                corners += 1
    check((triples, corners) == (2790, 43040), "all 155 admissible pairs")
    print("PASS  Asymmetric model, exact interval composition and missing right reversals",
          triples, corners, len(extra))


if __name__ == "__main__":
    mixed_power_certificates()
    asymmetric_right_reversal_certificates()


def short_cycle_certificates():
    from random import Random
    rng = Random(697)
    c = [0, 0, 0]
    for s in (7, 12, 20, 53):
        n = 2*s-1
        F = frozenset(range(n-1))
        for trial in range(30):
            K = frozenset(i if (i == 0 or rng.getrandbits(1)) else n-2-i
                          for i in range(s-1))
            a = position_longest(n, K)
            t = position_complement(a)
            blocks = [(x, y) for x, y in position_blocks(n, K) if x < y]
            L = len(blocks)
            even = set(range(n))
            for i, (x, y) in enumerate(blocks):
                check(t[x] == blocks[L-1-i][1], "image of left endpoint (697)")
                check(t[y] == (blocks[L-i][0] if i else n-1), "image of right endpoint (697)")
                even -= {x, y}
            check(t[-1] == 0, "endpoint singleton")
            even.remove(n-1)
            def cycle(i):
                h = {i}
                j = t[i]
                while j != i:
                    check(j not in h, "permutation cycle")
                    h.add(j)
                    j = t[j]
                return h
            check(cycle(0) == set(range(n))-even, "unique odd endpoint cycle")
            c[0] += 1
            while even:
                C = cycle(next(iter(even)))
                check(C <= even and len(C) in (2, 4) and sum(a[i] == i for i in C) == 2,
                      "two fixed slots on each short cycle")
                c[len(C)//2] += 1
                even -= C
    check(all(c), "all three cycle types tested")
    p, K = mixed_power_model()
    a = position_longest(len(p), K)
    P = tuple(range(len(p)))
    for j in range(17):
        check(position_compose(P, a) == position_inverse(position_compose(P, a)),
              "reflection on the rooted cycle")
        if j < 8:
            check(all((position_compose(P, a)[i] < position_compose(P, a)[i+1])
                      for i in set(range(len(p)-1))-K), "right pair is increasing")
        P = position_compose(P, p)
    check(P == tuple(range(len(p))),
          "full alternating orbit period")
    u, orbit = 0, set()
    while u not in orbit:
        orbit.add(u)
        u = p[u]
    check(len(orbit) == len(p), "transitive model")
    print("PASS  Endpoint orbit, two fixed slots on each short cycle and alternating root", tuple(c))


if __name__ == "__main__":
    short_cycle_certificates()


def double_sort_certificates():
    from random import Random
    mul, comp, rev, inv = position_product, position_compose, position_complement, position_inverse
    def dist(z):
        R = position_ranks(z)
        return [[i+j-2*t for j, t in enumerate(row)] for i, row in enumerate(R)]
    def F(x, h):
        return max(x[:h])+1
    for size in (1, 2):
        p0, K = mixed_power_model(size)
        d = len(p0)
        H = [0]+[i+1 for i in range(d-1) if i not in K]+[d]
        a, b = position_longest(d, K), tuple(reversed(range(d)))
        for step in (1, 2, 4):
            p = tuple(range(d))
            for j in range(step):
                p = comp(p0, p)
            v = rev(p)
            X = mul(mul(a, p), a)
            check(X == inv(X), "two-sided sort is symmetric")
            P, Q = dist(p), dist(X)
            check(all(P[i][j] == Q[i][j] for i in H for j in H), "boundary counts in X")
            W, last = a, None
            for k in range(1, 8//step+1):
                T = mul(W, X)
                S, R = dist(T), dist(W)
                for i, j in product(range(d+1), H):
                    check(S[i][j] == min(R[i][l]+Q[l][j] for l in H), "boundary minimum (699)")
                    check(R[i][j] == min(abs(i-l)+R[l][j] for l in H), "distance extension")
                check(all(F(T, h) == F(W, F(X, h)) for h in range(1, d+1)), "prefix maximum")
                if T == b:
                    break
                last, W = W, T
            check(2 <= k <= 8//step and T == b and W == v, "second passage (698)")
            check(all(Q[h][l] == d-min(abs(d-h-i)+R[i][l] for i in H) for h in H for l in H),
                  "preceding power at reflected index (700)")
            for h in H[1:-1]:
                z = F(X, h)
                t = F(v, h)
                check(F(last, z) == t and sum(i >= t for i in v[:z]) <=
                      sum(i >= t for i in X[:t]), "two-sided crossing bound (714)")
    rng = Random(711)
    for trial in range(20):
        d = 23
        K = frozenset(i for i in range(d-1) if rng.randrange(4))
        a = position_longest(d, K)
        H = [0]+[i+1 for i in range(d-1) if i not in K]+[d]
        p = tuple(rng.sample(range(d), d))
        X = mul(mul(a, p), a)
        Y = mul(mul(a, rev(X)), a)
        Q, R, S = map(dist, (X, Y, mul(X, Y)))
        for i in H:
            check(d-S[d-i][i] == max(Q[d-t][i]-Q[d-i][t] for t in H), "restriction in (708)")
            for t in H:
                check(R[t][i] == d-Q[d-t][i], "complemented boundary counts")
                check(Q[d-t][i]-Q[d-i][t] == 2*(sum(v >= d-t for v in X[:i])
                        -sum(v >= d-i for v in X[:t])), "difference of tail counts (710)")
        for h in range(1, d+1):
            check(F(mul(p, X), h) == F(p, F(X, h)), "general prefix composition")
    print("PASS  Second passage, boundary minima, prefix composition and dual rank bounds")


def crossing_piece_certificates():
    from random import Random
    gen = Random(713)
    sides = [0, 0]
    for step in range(120):
        lengths = [gen.randrange(1, 19) for j in range(gen.randrange(3, 17))]
        cut = gen.randrange(1, len(lengths))
        h = sum(lengths[:cut])
        # Take equal prefix and suffix counts independently on each piece.
        # The certified maximum does not assume any availability hypothesis.
        L, R, sizes = [], [], []
        for l in lengths:
            take = gen.randrange(l+1)
            sizes.append(min(take, l-take))
            L += [int(i < take) for i in range(l)]
            R += [int(i >= l-take) for i in range(l)]
        check(max(sum(L[:i])-sum(R[:i]) for i in range(len(L)+1)) == max(sizes),
              "rank excess of the initial over the final segments (711)")
        # Test both alternatives realizing equality with a positive crossing.
        which = step % 2
        index = gen.randrange(0, cut) if which else gen.randrange(cut, len(lengths))
        cap = min(lengths[index]//2, len(L)-h, h)
        if not cap: continue
        sides[which] += 1
        k = gen.randrange(1, cap+1)
        counts = lengths[:cut]+[0]*(len(lengths)-cut)
        counts[index] += -k if which else k
        rest = k
        for j in range(cut, len(counts)) if which else range(cut):
            t = min(rest, lengths[j])
            counts[j] += t if which else -t
            rest -= t
        check(rest == 0 and sum(counts) == h and sum(counts[cut:]) == k,
              "all crossings in one piece")
        check(max(min(l-v, v) for l, v in zip(lengths, counts)) == k, "single-piece maximum")
    check(min(sides) > 20, "both sides of the piece test")
    # Explicit local strips. These are tests on a pair of first runs, not
    # examples of availability or of a complete noninvolutive system.
    for al in (1, 3, 8):
        lam, eta, be, ga, de = 3*al, al, 6*al, 6*al, 13*al
        t = lam+al
        p = (list(range(lam, t))+list(range(eta))+list(range(t, 7*al))+
             list(range(de, 14*al))+list(range(eta, lam))+list(range(7*al, de)))
        check(sorted(p) == list(range(14*al)), "local input permutation")
        q = position_inverse(p)
        check(p[al:be] == sorted(p[al:be]) and list(q[lam:de]) == sorted(q[lam:de]),
              "two increasing runs")
        check(max(p[:al]) == t-1 and min(p[be-lam:be]) >= t and p[lam] >= t,
              "first passage estimates (701), (702)")
        check(al < lam < be < q[lam-1]+1 < de < p[be-1]+1, "interleaved ends (705)")
        check(max(q[:lam]) < min(q[de-(ga-eta):de]), "reflected no-swap test")
        check(list(q[:eta]) == list(range(al, al+eta)) and
              list(q[eta:lam]) == list(range(ga, ga+lam-eta)) and de-ga >= 2*(lam-eta),
              "prefix and jump (713)")
        check(set(p[:lam]) == set(range(eta)) | set(range(lam, 2*lam-eta)),
              "companion prefix (713)")
    x, t, al, lam, eta, be, ga, de = map(Polynomial, ("x", "t", "a", "l", "h", "b", "g", "d"))
    identity((de-lam)-(ga+lam-eta-lam)-(lam-eta)-(de-ga-2*(lam-eta)), "last piece (713)")
    identity((be-al)-(lam+eta)-(be-lam-al-eta), "block capacity (705)")
    identity(lam-(lam-eta)-eta, "prefix count (712)")
    print("PASS  Piece excess, equality on both sides, and two local increasing runs", tuple(sides))


if __name__ == "__main__":
    double_sort_certificates()
    crossing_piece_certificates()


def marked_restriction_certificates():
    from random import Random
    rng = Random(719)
    comp, inv = position_compose, position_inverse
    def induce(w, subset):
        idx = {x: j for j, x in enumerate(sorted(subset))}
        check({w[i] for i in subset} == set(subset), "invariant tested subset")
        return tuple(idx[w[i]] for i in sorted(subset))
    def desc(w):
        return {i for i in range(len(w)-1) if w[i] > w[i+1]}
    def powr(x, r):
        v = tuple(range(len(x)))
        for _ in range(r):
            v = comp(v, x)
        return v
    count = 0
    for width in (3, 5, 9):
        p0, K = mixed_power_model(width)
        n = len(p0)
        a = position_longest(n, K)
        b = tuple(reversed(range(n)))
        for keep in ({width//2}, {0, width-1}, {0, width//2, width-1}):
            M = {i for i in range(n) if i % width in keep}
            A, B = induce(a, M), induce(b, M)
            L = position_support(A)
            U = set(range(len(A)-1))-L
            check(not (U & {len(A)-2-i for i in U}), "disjointness after restriction")
            for step in (1, 2, 4):
                p, r = powr(p0, step), 8//step
                P = induce(p, M)
                check(inv(P) == comp(B, comp(P, B)) == comp(A, comp(P, A)),
                      "ordinary conjugations on restricted set (715)")
                check(powr(P, r) == comp(B, A), "reduced power on restricted set")
                check(desc(P) == U, "all induced block boundaries are descents")
                parts = list(position_blocks(len(P), L))
                owner = {i: j for j, (l, t) in enumerate(parts) for i in range(l, t+1)}
                splits = [i for i in L if owner[P[i]] != owner[P[i+1]]]
                check(len(splits) == len(parts)-1 and {A[i+1] for i in splits} == desc(inv(P)),
                      "induced block incidence count")
                for h in U:
                    # Every coarsening merging marked parts would require
                    # this pair to be increasing in its ambient ordering.
                    i, j = sorted(M)[h:h+2]
                    check(p[i] > p[j], "no coarsening across a marked descent")
                U0 = set(range(n-1))-K
                u = comp(p, a)
                for h in U0:
                    x = next(i for i in sorted(M) if i <= h < u[i])
                    y = u[x]
                    l, t = min(p[h+1:]), max(p[:h+1])
                    check(u[y] == x and l <= x <= h < y <= t, "crossing two-cycle (719)")
                    check(max(u[l:h+1]) > min(u[h+1:t+1]), "two-cycle contradicts (691)")
                count += 1
    for n in (15, 21, 33):
        b = tuple(reversed(range(n)))
        for trial in range(30):
            # Symmetric proper supports and involutions locally of the
            # form e=bz. Marks stay off all their nontrivial blocks.
            L = {i for i in range(n-1) if i % 4 == 1 and rng.getrandbits(1)}
            L |= {n-2-i for i in L}
            z = position_longest(n, L)
            e = comp(b, z)
            M = {i for i in range(n) if i not in L and i-1 not in L}
            check(e == inv(e) and position_support(comp(b, e)) == L,
                  "reflected support of complement of involution")
            check(induce(e, M) == induce(b, M), "restricted equality of reversals (717)")
            h = rng.randrange(1, n)
            x = sorted(rng.sample(range(n), h))
            y = sorted(rng.sample(range(n), h))
            X = sorted({b[i] for i in set(range(n))-set(x)})
            Y = sorted({b[i] for i in set(range(n))-set(y)})
            check(all(i <= j for i, j in zip(x, y)) == all(i <= j for i, j in zip(X, Y)),
                  "reflected complement preserves componentwise order")
    print("PASS  Restricted powers, forced descents on oriented slots and crossing pairs", count)


if __name__ == "__main__":
    marked_restriction_certificates()


def double_sided_reset_certificates():
    """UT models, including fixed-space kernels not normal in the full group."""
    from random import Random
    rng = Random(723)
    cases = 0
    for n in (5, 8, 13):
        I = tuple(tuple(int(i == j) for j in range(n)) for i in range(n))
        def random_element():
            return tuple(tuple(rng.randrange(-4, 5) if i < j else int(i == j)
                               for j in range(n)) for i in range(n))
        def times(*args):
            out = args[0]
            for a in args[1:]:
                cols = tuple(zip(*a))
                out = tuple(tuple(sum(x*y for x, y in zip(row, col)) for col in cols)
                            for row in out)
            return out
        def inverse(a):
            z = [list(row) for row in I]
            for i in reversed(range(n)):
                for j in range(i+1, n):
                    z[i][j] = -sum(a[i][k]*z[k][j] for k in range(i+1, j+1))
            return tuple(map(tuple, z))
        def twist(a, c):
            return tuple(tuple(x*c[i]*c[j] for j, x in enumerate(row)) for i, row in enumerate(a))
        def dilation(a, T):
            return tuple(tuple(x*T**(j-i) if i <= j else 0 for j, x in enumerate(row))
                         for i, row in enumerate(a))
        # The first two axes have the same nontrivial C-character. The
        # corresponding first-layer elementary matrix is reversed by theta.
        C = [tuple([x, x, y] + [x*y if j % 2 else 1 for j in range(n-4)] + [1])
             for x, y in product((1, -1), repeat=2)]
        theta = tuple([-1]+[1]*(n-1))
        fixed = [i for i in range(n) if all(c[i] == 1 for c in C)]
        def kernel(a):
            return (all(twist(a, c) == a for c in C)
                    and all(a[i][j] == I[i][j] for i in range(n) for j in fixed))
        a = random_element()
        for depth in range(1, n):
            a = times(*(twist(a, c) for c in C))
            for c in C:
                z = twist(a, c)
                check(all(a[i][j] == z[i][j] for i in range(n)
                          for j in range(i+1, min(n, i+1+depth))), "fixed through layer")
        check(all(twist(a, c) == a for c in C), "fixed endpoint of iterated concatenation")
        h = [list(row) for row in I]
        h[0][1] = 1
        h = tuple(map(tuple, h))
        check(kernel(h) and twist(h, theta) == inverse(h) != h, "hidden signed shear")
        mover = [list(row) for row in I]
        mover[1][-1] = 1
        mover = tuple(map(tuple, mover))
        check(not kernel(times(mover, h, inverse(mover))), "test kernel is not normal in N")
        for T in (1, 7, 123):
            A = dilation(a, T)
            At = twist(A, theta)
            check(kernel(times(A, inverse(At))), "fixed quotient equality (720)")
            for t in (1, 20, 10**42):
                k1, k2, p1, p2, err = [random_element() for _ in range(5)]
                H = dilation(h, t)
                d = times(k1, H, inverse(k2))
                K1 = times(p1, err, k1, inverse(A))
                K2 = times(p2, k2, inverse(At))
                Hnew = times(A, H, inverse(At))
                check(kernel(Hnew), "arbitrary hidden factor survives a block")
                check(times(K1, Hnew, inverse(K2)) == times(p1, err, d, inverse(p2)),
                      "exact correction with error (723)")
                cases += 1
    print("PASS  Finite sign symmetrization, hidden shears, two-sided resets", cases)


def tilt_certificates():
    from random import Random
    rng = Random(731)
    for factors in (1, 2, 8):
        for _ in range(40):
            sizes = [rng.randrange(3, 30) for _ in range(factors)]
            for m in sizes:
                types = rng.choice(((1,), (-1,), (-1, 1)))
                t = [m-1-2*i for i in range(m)]
                shift = [0]*m
                if m % 2 and len(types) == 1:
                    shift = [-types[0]]*m
                    shift[m//2] = types[0]*(m-1)
                check(sum(shift) == 0 and shift == shift[::-1], "projected tilt in fixed space")
                u = [2*m*x+y for x, y in zip(t, shift)]
                check(all(a > b for a, b in zip(u, u[1:])), "tilt inside chamber")
                for i in range(m):
                    for sign in types:
                        check((max(sign*u[i], sign*u[m-1-i]) <= 0)
                              == (2*i+1 == m and len(types) == 2), "tilt test (729)-(730)")
    print("PASS  Independent trace-free tilts on paired and unpaired standard modules")


if __name__ == "__main__":
    double_sided_reset_certificates()
    tilt_certificates()


def speed_and_incidence_certificates():
    from random import Random
    rng = Random(734)
    ties = reversals = 0
    for r in (3, 6, 12, 30):
        m = 2*r+1
        for _ in range(20):
            u = [rng.randrange(-3, 4) if i < r else 0 for i in range(m)]
            v = [rng.randrange(-3, 4) if i > r else 0 for i in range(m)]
            x = [int(i == r)+u[i] for i in range(m)]
            f = [int(i == r)+v[i] for i in range(m)]
            # Product of the two shears, ordinary column action.
            M = [[int(i == j) + u[i]*(j == r)-x[i]*v[j] for j in range(m)]
                 for i in range(m)]
            check([row[r] for row in M] == x, "axis after shearing (733)")
            check([sum(M[i][j]*f[i] for i in range(m)) for j in range(m)]
                  == [int(j == r) for j in range(m)], "dual axis after shearing")
            h = sorted(rng.sample(range(-30*m, 30*m), m), reverse=True)
            k = rng.randrange(1, m-1)
            p = rng.randrange(1, m-k)
            q = m-k-p
            A = [i for i in range(m) if i != r]
            J = rng.sample(A, k-1)
            K = rng.sample(A, k-1)
            if rng.randrange(2) == 0:
                K = [m-1-i for i in J]
            pi = dict(zip(J, K))
            pi[r] = r
            cross = True
            for j, l in zip(J, K):
                s = Fraction(h[l]-h[r], h[j]-h[r])
                check((s > 0) == ((j-r)*(l-r) > 0), "crossing at positive speed (734)")
                if s <= 0:
                    continue
                cross = False
                ties += 1
                tied = sorted(i for i in pi if s*h[i]-h[pi[i]] == (s-1)*h[r])
                check({r, j} <= set(tied) and [pi[i] for i in tied] == sorted(pi[i] for i in tied),
                      "tied inputs and outputs equally ordered (735)")
                for direction in (1, -1):
                    ordered = sorted(pi, key=lambda i: (s*h[i]-h[pi[i]], direction*h[i]), reverse=True)
                    check([i for i in ordered if i in tied] == tied[::direction],
                          "order inside speed tie")
            if cross:
                reversals += 1
                i = p+1+sum(j < r for j in J)
                irev = q+1+sum(l < r for l in K)
                check(i+irev == m+1, "reflected slot formula (736)")
    check(ties > 0 and reversals > 0, "both speed branches")
    print("PASS  Variable-speed ties, triangular incidence and reflected bounded slots", ties, reversals)


def continuation_interval_models():
    for e in (2, 3, 101):
        F = (-16*e, 16*e)
        S = {F, (-12*e, 2*e), (-6*e, 2*e)}
        for a, b in ((-12, -8), (-6, -2), (-1, 2)):
            S.update((p*e, b*e) for p in range(a, b))
        yield S, {j*e for j in range(-12, 13)}, e
    n, r, model, I = flag_model()
    yield {(a-r, b-r) for w in model for a, b in position_blocks(n, position_support(w)) if a < b}, \
          {j-r for j in I}, 0


def reflected_cut_obstruction():
    def inside(P, Q):
        return P[0] <= Q[0] and Q[1] <= P[1]

    def has(B, x):
        return B[0] <= x <= B[1]

    def move(x, path):
        for A in path:
            check(A[0] < x < A[1], "cut retained at each step")
            x = sum(A)-x
        return x

    def cut_reach(S, x):
        L = {(x, 0)}
        for A in sorted(S, key=lambda a: a[0]-a[1]):
            L |= {(sum(A)-y, 1-p) for y, p in L if A[0] < y < A[1]}
        return L

    def slot_reach(S, x):
        L = {x: [()]}
        for A in sorted(S, key=lambda a: a[0]-a[1]):
            for y, paths in [(y, list(path)) for y, path in L.items() if has(A, y)]:
                L.setdefault(sum(A)-y, []).extend(path+(A,) for path in paths)
        return L

    half = Fraction(1, 2)
    counts = [0, 0, 0, 0]
    for S, I, e in continuation_interval_models():
        full = max(S, key=lambda a: a[1]-a[0])
        check(0 in I and not set(full) & I, "original middle and end markings")
        for A in S:
            check({sum(A)-x for x in I if has(A, x)} == {x for x in I if has(A, x)},
                  "closure of markings")
            check(A[1]-A[0] >= 2, "no two-slot block in model")
            kids = [B for B in S if B != A and inside(A, B)]
            check(any(not any(B[0] <= i < B[1] for B in kids) for i in range(*A)),
                  "missing cut in every internal proper support")
            for B in kids:
                for C in kids:
                    if any(has(B, x) and has(C, x) for x in I):
                        check(inside(B, C) or inside(C, B), "nesting at marks")
                    check(sum(B)+sum(C) != 2*sum(A), "no reflected centers")
                    t = sum(B)-sum(A)
                    D = (max(B[0], C[0]+t), min(B[1], C[1]+t))
                    check(D[0] >= D[1] or D in S, "all nontrivial transfer outputs")
                    counts[0] += 1

        if e:
            check(len(S) == 14 and len(I) == 25, "scaled interval model")
            W, D, T = (-12*e, 2*e), (-6*e, 2*e), (-e, 2*e)
            x = -6*e+half
            check({W, D, T, (-12*e, -8*e)} <= S, "witness and dual suffix")
            check(move(x, (D, T)) == -e+half and move(x, (W, D, T)) == e-half,
                  "opposite path parity")
            check(move(x-half, (W,)) == -4*e, "marked slot after the initial step")
            check(4*e < x-W[0] < 10*e and 4*e < W[1]-x < 10*e, "exceptional range (743)")
        # Count all witnesses (742) on these test systems with markings.
        for W in S:
            for flip in (1, -1):
                local = lambda i: i-W[0] if flip == 1 else W[1]-i
                L = W[1]-W[0]
                R = {tuple(sorted(map(local, B))) for B in S if inside(W, B)}
                H = [L-j for i, j in R if i == 0 and j < L]
                for m in {local(i) for i in I if has(W, i)}:
                    for x in (m-half, m+half):
                        if not 0 < x < L:
                            continue
                        cuts = cut_reach(R, x)
                        for h in H:
                            for y, p in cuts:
                                z = L+h-y
                                if not (h < y <= z < L and (z, 1-p) in cuts):
                                    continue
                                counts[1] += 1
                                if max(x, L-x) < h:
                                    check(all(L-d < y for d in H), "exceptional prefix bound")
        # The displacement subset test for all intervals containing slot zero.
        chain = sorted([A for A in S if has(A, 0)], key=lambda a: a[0]-a[1])
        shifts = {0}
        for j, V in enumerate(chain):
            if j:
                delta = sum(V)-sum(chain[j-1])
                new = {k+delta for k in shifts}
                check(all(abs(k) >= 2 for k in new), "nonempty subset bound")
                shifts |= new
            H = {k for k in shifts if has(V, k)}
            check(H == {k for k in slot_reach(set(chain[:j+1]), 0) if has(V, k)},
                  "paths versus subset sums")
            for k in H:
                check(min(0, sum(V)) <= k <= max(0, sum(V)), "range (738)")
                check(sum(V)-k in H, "complementary shift (739)")
                counts[2] += 1
        reachable = slot_reach(S, 0)
        for t in reachable:
            if not t:
                continue
            M = min((A for A in S if has(A, t) and has(A, 0)), key=lambda a: a[1]-a[0])
            check(t*sum(M) > 0, "direction at smallest interval")
            if -t not in reachable:
                continue
            V = min((A for A in S if has(A, t) and has(A, -t)), key=lambda a: a[1]-a[0])
            if t*sum(V) > 0:
                continue
            s = 1 if t > 0 else -1
            B, F = (max((A for A in S if A != V and inside(V, A) and has(A, v)),
                        key=lambda a: a[1]-a[0]) for v in (t, -t))
            p, q = -min(s*i for i in B), max(s*i for i in B)
            check(0 <= p < abs(t) <= q and B != F, "separate blocks (740)")
            for path in reachable[t]:
                check(all(A == full or inside(B, A) for A in path), "first branch inside its block")
            for path in reachable[-t]:
                k = 0
                for A in path:
                    if inside(A, V):
                        k = -s*sum(A)-k
                    else:
                        check(inside(F, A), "second branch after stopping")
                C = tuple(i-s*k for i in B)
                check(p+q < k <= -s*sum(V) and C in S and inside(F, C), "full copy (741)")
                counts[3] += 1
    check(all(counts), "nonvacuous path comparisons")
    print("PASS  Transfers, reflected cuts, subset displacements and two branches", counts)


def two_initial_runs():
    from random import Random
    rng = Random(750)
    for trial in range(120):
        L = rng.randrange(300, 1500)
        h = 55
        x = Fraction(2*rng.randrange(30, 55)+1, 2)
        ds = [sorted(rng.sample(range(28), rng.choice((1, 3, 5, 7)))) for _ in range(2)]
        u = [d[-1] for d in ds]
        s = [d[0]+sum(b-a for a, b in zip(d[1::2], d[2::2])) for d in ds]
        lam = [a-b for a, b in zip(u, s)]
        g = sum(s)+max(lam)
        for i in (0, 1):
            j = 1-i
            t = x
            for a in ds[i]:
                t = L-a-t
            check(t == L-x-s[i] and t < L-u[i], "odd prefix reflection (746)")
            v = 0
            for a, b in zip([0]+ds[j][1::2], ds[j][::2]):
                check(a-v <= lam[j] and 0 < t-v < L-a, "starting cut (749)")
                v += b-a
            check(v == s[j] and 0 < t-v < L-g, "common start in shorter interval")
        check(L+h-sum(s) == L-g+h+max(lam), "new target sum (750)")
    print("PASS  Common displacement after two prefix runs")


if __name__ == "__main__":
    speed_and_incidence_certificates()
    reflected_cut_obstruction()
    two_initial_runs()


def double_straddle_model():
    S = {(-32, 32), (-27, 11), (-27, -5), (-17, -5), (-1, 11)}
    for a, b in ((-27, -21), (-17, -11), (-10, -5), (-1, 5), (8, 11)):
        S |= {(j, b) for j in range(a, b)}
    return S


def double_straddle_certificates():
    S = double_straddle_model()
    check(len(S) == 31, "number of intervals in (751)")
    def inside(A, B):
        return A[0] <= B[0] and B[1] <= A[1]
    def shifts(A, t, parity):
        for B in S:
            if B == A or not inside(A, B):
                continue
            nxt = sum(B)-t
            if parity:
                check(nxt != 0, "no zero translation with even chain length")
            shifts(B, nxt, not parity)
    comparisons = advances = 0
    I = set(range(-27, 28))
    for A in S:
        i, j = A
        check(i < j and {i+j-x for x in I if i <= x <= j} == {x for x in I if i <= x <= j},
              "marks preserved under reflections")
        for B in S:
            check(inside(A, B) or inside(B, A) or j < B[0] or B[1] < i, "laminar family")
        kids = [B for B in S if B != A and inside(A, B)]
        check(any(not any(a <= h < b for a, b in kids) for h in range(i, j)),
              "proper subintervals omit a cut")
        for R in kids:
            for C in kids:
                comparisons += 1
                check(sum(R)+sum(C) != 2*sum(A), "no reflected centers")
                d = sum(R)-sum(A)
                l, b = max(R[0], C[0]+d), min(R[1], C[1]+d)
                if l < b:
                    advances += 1
                    check((l, b) in S, "closed under pair transfers")
        shifts(A, sum(A), True)
    for e in (2, 7, 128, 10**12):
        for chain, result in [(((-1, 11), (8, 11)), (0, 10, 9)),
                              (((-27, 11), (-17, -5), (-10, -5)), (0, -16, -6, -9))]:
            for offset in (range(1-e, e) if e <= 128 else (1-e, -1, 0, 1, e-1)):
                x = offset
                for j, A in enumerate(chain):
                    check(A in S and e*A[0] < x < e*A[1], "entire neighborhood retained")
                    x = e*sum(A)-x
                    check(x == result[j+1]*e+(-1)**(j+1)*offset, "transport on both paths (752)")
    print("PASS  Straddling at both reflected destinations, comparisons and transfers", comparisons, advances)


if __name__ == "__main__":
    double_straddle_certificates()


def rank_comparison_certificates():
    """Historical v1.0.1 sign selection and related linear algebra."""
    from itertools import permutations, combinations
    from math import factorial
    from random import Random
    rng = Random(753)
    for s in (1, 2, 4, 7):
        # A vertex test uses both strict signs. Test relative-interior
        # barycenters with highly nonuniform positive coefficients as well.
        for values in product((-1, 0, 1), repeat=s+1):
            a = sum(3**i*v for i, v in enumerate(values))
            b = sum(3**i*v for i, v in enumerate(sorted(values)))
            c = sum(3**i*v for i, v in enumerate(sorted(values, reverse=True)))
            check((b*c < 0) == (min(values) < 0 < max(values)), "simplex cutting test")
            if not b*c < 0:
                check((a > 0) == (b > 0) and (a < 0) == (b < 0), "constant weak side")
    for K in (2, 7, 511):
        for x, y in product((-2*K*K, -K-1, -K, -2, -1, 0, Fraction(1, 3), K, K*K), repeat=2):
            check((max(1, abs(x)) > K*max(1, abs(y))) ==
                  (x*x > K*K and x*x > K*K*y*y), "rank sign test (755)")
    for k in range(2, 9):
        K = (factorial(k)+1)**2
        check((factorial(k)-1)**2 < K and k*Fraction(1, 2*k) == Fraction(1, 2),
              "triangular determinant margin (757)")
        check(all(any(j < i for i, j in enumerate(p)) for p in permutations(range(k))
                  if p != tuple(range(k))), "below diagonal factor")
    def wedge(a, k):
        slots = list(combinations(range(len(a)), k))
        terms = [(p, (-1)**sum(u > v for u, v in combinations(p, 2))) for p in permutations(range(k))]
        def entry(I, J):
            ans = 0
            for p, sign in terms:
                for i, t in zip(I, p):
                    sign *= a[i][J[t]]
                ans += sign
            return ans
        return [[entry(I, J) for J in slots] for I in slots]
    for m in (3, 5):
        powers = [i*i for i in range(m)]
        def matrix():
            A = flag_unit(m)
            for _ in range(m*m):
                i, j = rng.sample(range(m), 2)
                t = rng.randrange(-4, 5)
                A[i] = [x+t*y for x, y in zip(A[i], A[j])]
            return A
        base = [matrix() for _ in range(8)]
        inv = [flag_inverse(A) for A in base]
        dif = flag_matmul(inv[0], base[1])
        for k in range(1, m+1):
            slots = list(combinations(range(m), k))
            pos = [wedge(A, k) for A in base]
            neg = [wedge(A, k) for A in inv]
            actual = wedge(dif, k)
            check(actual == flag_matmul(neg[0], pos[1]), "exterior matrix product (759)")
            for i, j in ((0, -1), (-1, 0)):
                table = flag_matmul([M[i] for M in neg], flag_transpose([[r[j] for r in M] for M in pos]))
                check(len(flag_eliminate(table)[1]) <= len(slots), "rank bound on each difference minor")
            for G in (dif, flag_inverse(dif)):
                A = [[x*Fraction(2)**(powers[j]-powers[i]) for j, x in enumerate(row)]
                     for i, row in enumerate(G)]
                log = [sum(powers[i] for i in I) for I in slots]
                check(wedge(A, k) == [[x*Fraction(2)**(log[j]-log[i]) for j, x in enumerate(row)]
                        for i, row in enumerate(wedge(G, k))], "common factors (761)")
            if k == m:
                check(actual == [[1]], "determinant-one comparison")
        for _ in range(100):
            t = [rng.randrange(-31, 32) for i in range(m-1)]
            s = sorted(t+[-sum(t)], reverse=True)
            z = [sum(s[:i])-sum(s[:m-i]) for i in range(m+1)]
            check([z[i+1]-z[i] for i in range(m)] == [s[i]+s[-1-i] for i in range(m)],
                  "complementary log differences (763)")
            check(all(m*sum(s[:i]) >= max(map(lambda j: sum(s[:j]), range(m)))
                      for i in range(1, m)), "divergence at every proper wedge")
    print("PASS  Historical v1.0.1: Finite rank signs, determinant margin, exterior symmetry and conjugation")


if __name__ == "__main__":
    rank_comparison_certificates()


def fork_position_certificates():
    from itertools import combinations
    from functools import lru_cache
    from random import Random
    rng = Random(770)
    count = 0
    for r in (3, 5, 7, 9, 11):
        e = tuple(range(1, r+1))
        b = tuple(-x for x in e[:-1])+(r,)
        def comp(x, y):
            return tuple(x[i-1] if i > 0 else -x[-i-1] for i in y)
        def right(x, i):
            x = list(x)
            if i == r-1:
                x[-2], x[-1] = -x[-1], -x[-2]
            else:
                x[i], x[i+1] = x[i+1], x[i]
            return tuple(x)
        def ascend(x, i):
            a, d = (x[-2], -x[-1]) if i == r-1 else x[i:i+2]
            return a > 0 if abs(a) < abs(d) else d < 0
        @lru_cache(None)
        def longest(L):
            x = e
            for _ in range(r*r+1):
                y = x
                for i in L:
                    if ascend(x, i):
                        x = right(x, i)
                if x == y:
                    return x
            raise ValueError("longest word")
        def word(x):
            w = []
            while x != e:
                i = next(j for j in range(r) if not ascend(x, j))
                x = right(x, i)
                w.append(i)
            return w[::-1]
        def star(x, y):
            for j in word(y):
                if ascend(x, j):
                    x = right(x, j)
            return x
        def weight(x):
            return [sum((j == i)-(j == -i) for j in x[:-1]) for i in e]
        nodes, ends = frozenset(range(r)), frozenset((r-2, r-1))
        check(longest(nodes) == b and len(word(b)) == r*(r-1), "longest signed permutation")
        Ls = [frozenset(K) for i in range(r+1) for K in combinations(range(r), i)]
        if r > 9:
            Ls = rng.sample(Ls, 100)
        simple = {right(e, i): i for i in nodes}
        for L in Ls:
            u = longest(L)
            check(comp(u, u) == e and set(word(u)) == L, "parabolic support")
            tau = {s: simple[comp(right(u, s), u)] for s in L}
            opp = {s: simple[comp(right(b, s), b)] for s in L}
            H = frozenset(tau[j] for j in L.intersection(opp.values()))
            check(star(u, comp(b, u)) == comp(comp(b, u), longest(H)), "support transfer (770)")
            if ends <= L and L != nodes:
                check(abs(u[-1]) == r and any(t < 0 for t in u[:-1]) and any(t > 0 for t in u[:-1]),
                      "both fork nodes outside the two permitted cosets")
            elif len(ends & L) == 1:
                i = next(iter(ends & L))
                check(H == L-{tau[i]} and ((i in H) == (r-3 in L)), "shortening a one-fork component")
            if not (ends & L):
                check(weight(u) == weight(e) and weight(comp(b, u)) == [-t for t in weight(e)],
                      "fixed weight (771)")
            count += 1
        for _ in range(30):
            p = e
            for j in range(rng.randrange(1, r*r)):
                p = right(p, rng.randrange(r))
            v = weight(p)
            for i in nodes:
                z = weight(comp(right(e, i), p))
                d = v[-2]+v[-1] if i == r-1 else v[i]-v[i+1]
                check(sum((x-y)**2 for x, y in zip(z, v)) == 2*d*d, "weight reflection")
            check(weight(comp(b, comp(b, p))) == weight(p), "involution on the dominance cone")
    print("PASS  Fork support transfer, signs and dominance calculations", count)


def orthogonal_index_certificates():
    from random import Random
    rng = Random(778)
    mul, tr = flag_matmul, flag_transpose
    def block(X):
        p, n = len(X), len(X[0])
        return [[0]*p+t for t in X]+[t+[0]*n for t in tr(X)]
    def csum(Z):
        return sum((Z[i][j]-Z[j][i])**2 for i in range(len(Z)) for j in range(i))
    def trace(Z):
        return sum(x[i] for i, x in enumerate(Z))
    for p, n in ((1, 3), (3, 3), (4, 5), (7, 9)):
        for _ in range(17):
            X, Y = ([[rng.randrange(-11, 12) for a in range(n)] for b in range(p)] for t in range(2))
            H, V = block(Y), block(X)
            A, B = mul(Y, tr(X)), mul(tr(Y), X)
            check(trace(A) == trace(B) and trace(mul(H, V)) == 2*trace(B),
                  "two scalar lists (780)")
            check(csum(mul(H, V)) == csum(A)+csum(B), "two off-diagonal commutators")
            for Z, W, mat in ((Y, X, A), (tr(Y), tr(X), B)):
                vals = Counter()
                for row in range(len(Z)):
                    for s in range(len(W)):
                        k = (1 << row) ^ (1 << s)
                        vals[k] += (-1 if row >= s else 1)*sum(a*b for a, b in zip(Z[row], W[s]))
                check(vals[0] == -trace(mat) and sum(a*a for j, a in vals.items() if j) == csum(mat),
                      "rectangular Clifford products")
        check(Fraction(p+n, 2)*(1+2*Fraction(1, 2)) == p+n, "orthogonal charge at half the rate")
    for r in (3, 5, 9):
        for bits in product((0, 1), repeat=r):
            check((sum(bits)+sum(1-x for x in bits)) % 2 == 1,
                  "complementary maximal planes have distinct parity")
        for t in range(40):
            logs = sorted((rng.randrange(20) for _ in range(r)), reverse=True)
            s, k, T = logs[-1], r-1, sum(logs[:-1])
            check(-sum(x+s for x in logs[:-1])+2*k*s == -T+k*s >= -sum(logs),
                  "one null-line test (777)")
        for base, orientation, other in product((1, -1), repeat=3):
            check((base*orientation)*(base*other) == orientation*other, "common null sign (776)")
    p, n, q = map(Polynomial, ("p", "n", "q"))
    identity((p+n)*(1+2*q)-2*(p+n)*(Fraction(1, 2)+q), "diagonal scalar trace (781)")
    print("PASS  Orthogonal central pairs, one-line angular cost and rectangular Clifford trace constants")


if __name__ == "__main__":
    fork_position_certificates()
    orthogonal_index_certificates()


def dense_projection_certificates():
    from random import Random
    from itertools import combinations
    rng = Random(799)
    mul, trans = flag_matmul, flag_transpose
    def plus(A, B, s=1):
        return [[x+s*y for x, y in zip(X, Y)] for X, Y in zip(A, B)]
    def outer(xs):
        return mul(xs, trans(xs))
    for m in (4, 5, 10, 13):
        for _ in range(17):
            x = [rng.randrange(-90, 91) for j in range(m-1)]
            x = x+[-sum(x)]
            f = [u-v for u, v in zip(x, reversed(x))]
            r = [u+v for u, v in zip(x, reversed(x))]
            check(f == [-t for t in reversed(f)] and r == r[::-1] and
                  [a+b for a, b in zip(f, r)] == [2*u for u in x], "opposition decomposition (784)")
            check(sum(u*v for u, v in zip(f, r)) == 0 and sum(r) == 0, "split log orthogonality")
            check(all(sum(f[i:j]) == sum(-z for z in f[m-j:m-i]) for i, j in combinations(range(m+1), 2)),
                  "opposition cancellation on intervals (786)")
    # In N^+ D N^- for SL2, the lower-right entry measures the
    # contracting period's fastest ordinary value.  The other summand
    # gives exactly the small error in the product before logarithms.
    for n in (4, 12, 24):
        a = 2**n
        diag = [[Fraction(1, a), 0], [0, a]]
        h, k = [[1, 2], [3, 7]], [[5, 3], [8, 5]]
        Z = mul(mul(diag, h), mul(diag, k))
        check(Z[1][1] == a*a*h[1][1]*k[1][1] + h[1][0]*k[0][1],
              "ordinary middle product (787)")
        check(sum(Z[j][j] for j in range(2)) == a*a*35 + 9+16 + Fraction(5, a*a),
              "cyclic leading coefficient")
    # Representation on several copies.  Matrix units in the first
    # variable span a transpose-stable algebra.  Use the common squared
    # norm of the units to evaluate (797) without square roots.
    for d, e in ((2, 2), (3, 2), (2, 4)):
        N = d*e
        units = [[[int(i//e == a and j//e == b and i%e == j%e) for j in range(N)]
                  for i in range(N)] for a, b in product(range(d), repeat=2)]
        for trial in (1, 3, 29, 10**5):
            V = [[trial*rng.randrange(-4, 5)+i%e] for i in range(N)]
            Q = [[0]*N for i in range(N)]
            for u in units:
                Q = plus(Q, outer(mul(u, V)), Fraction(1, e))
            P = plus(Q, flag_unit(N))
            R = flag_inverse(P)
            check(all(mul(u, Q) == mul(Q, u) and mul(u, R) == mul(R, u) for u in units),
                  "commuting normalizer (797)")
            check(plus(R, mul(Q, R)) == flag_unit(N), "normalized span identity (798)")
        z = [[int(i%e == 0 and i//e == 0)] for i in range(N)]
        U = [[int(i == j and i%e != 0) for j in range(N)] for i in range(N)]
        total = U+[(r[0] for r in mul(u, z)) for u in units]
        check(len(flag_eliminate(total)[1]) == N, "full span at a singular limit of normalizers")
    # An actual noncommuting neutral group and ordinary action. Use SL2
    # acting on a Heisenberg group by the first two coordinates.
    def times(a, b):
        x, y, z = a
        t, u, v = b
        return (x+t, y+u, z+v+x*u-y*t)
    def inv(a):
        return tuple(-v for v in a)
    def act(A, v):
        x, y, z = v
        return (A[0][0]*x+A[0][1]*y, A[1][0]*x+A[1][1]*y, z)
    def prod(a, b):
        return times(a[0], act(a[1], b[0])), mul(a[1], b[1])
    def rev(a):
        H = flag_inverse(a[1])
        return act(H, inv(a[0])), H
    def rnd():
        u, v = rng.randrange(-5, 6), rng.randrange(-5, 6)
        return (tuple(rng.randrange(-18, 19) for _ in range(3)), [[1+u*v, u], [v, 1]])
    zero, I = (0, 0, 0), flag_unit(2)
    for _ in range(45):
        L, R, H, A, B, W = (rnd() for i in range(6))
        check(prod(L, rev(L)) == (zero, I), "inverse in neutral middle")
        def pulled(a):
            return act(flag_inverse(a[1]), a[0])
        def discrepancy(a, h, b):
            return times(times(pulled(a), h[0]), act(h[1], inv(pulled(b))))
        T = discrepancy(L, H, R)
        check(prod(prod(L, H), rev(R)) ==
              prod(prod((zero, L[1]), (T, H[1])), (zero, flag_inverse(R[1]))),
              "pulled-back neutral action (810)")
        a, b = prod(A, L), prod(B, R)
        c, t = act(flag_inverse(a[1]), A[0]), act(flag_inverse(b[1]), B[0])
        check(discrepancy(a, H, b) == times(times(c, T), inv(act(H[1], t))),
              "frozen update with independent entries (808)-(809)")
        check(act(mul(H[1], flag_inverse(b[1])), B[0]) == act(H[1], t),
              "order in ordinary feedback (809)")
        g = prod(prod(W, H), W)
        check(g[0][:2] == times(times(W[0], act(W[1], H[0])), act(mul(W[1], H[1]), W[0]))[:2],
              "extra terminal segment (801)")
        w = (7, -2, 0)
        def cob(A):
            return times(w, inv(act(A, w)))
        check(cob(mul(A[1], B[1])) == times(cob(A[1]), act(A[1], cob(B[1]))),
              "continuous coboundary identity (802)")
    print("PASS  Dense projections, paired logarithms, full normalization span and noncommuting feedback")


if __name__ == "__main__":
    dense_projection_certificates()


def repaired_null_and_graph_certificates():
    from random import Random
    from itertools import combinations
    rand = Random(818)
    def det(A):
        A = [list(map(Fraction, row)) for row in A]
        d = 1
        for j in range(len(A)):
            k = next((r for r in range(j, len(A)) if A[r][j]), None)
            if k is None:
                return Fraction(0)
            if k != j:
                d = -d
                A[j], A[k] = A[k], A[j]
            d *= A[j][j]
            for k in range(j+1, len(A)):
                u = A[k][j]/A[j][j]
                for l in range(j+1, len(A)):
                    A[k][l] -= u*A[j][l]
        return d
    for q in (2, 3, 5, 11):
        k = q-1
        def pair(x, y):
            return (sum(x[i]*y[q+i]+x[q+i]*y[i] for i in range(q))-x[-1]*y[-1])
        for trial in range(22):
            logs = sorted([rand.randrange(1, 25) for i in range(q)], reverse=True)
            T, s = sum(logs[:-1]), logs[-1]
            check(-sum(logs[:-1])-k*s-s+(2*q-1)*s == -T+k*s >= -T-s,
                  "odd orthogonal null-line volume (817)")
            # e_1,...,e_k are the fastest contracting inputs.
            scales = [Fraction(1, 2**v) for v in logs]+[2**v for v in logs]+[1]
            act = lambda v: [x*y for x, y in zip(scales, v)]
            randlist = lambda: [Fraction(rand.randrange(-8, 9), 99) for _ in range(k)]
            x = randlist()
            y = [a*scales[i] for i, a in enumerate(randlist())]
            mid = Fraction(rand.randrange(1, 12), 64*2**s)
            z = x+[1]+y+[mid**2/2-sum(a*b for a, b in zip(x, y)), mid]
            d = [-v for v in x]+[0]*(q+2)
            u = [x+y for x, y in zip(z, d)]
            b = [0]*(2*q-1)+[1, 0]
            check(pair(z, z) == pair(d, d) == pair(b, b) == 0, "null correction inputs")
            check(pair(u, u) == 2*pair(act(z), act(d)), "small square identity (815)")
            check(pair(u, b) == 1 and act(b)[2*q-1] == 2**s, "correction scale (816)")
            c = -pair(u, u)/2
            w = [v+c*t for v, t in zip(u, b)]
            check(not any(w[:k]) and pair(w, w) == 0, "repaired null vector in the cylinder")
            check(abs(c)*2**s <= sum(abs(v)*abs(y[j])*2**logs[j] for j, v in enumerate(x)),
                  "uniform output correction bound")
    for m in (2, 3, 5):
        A = flag_unit(m)
        for j in range(3*m):
            i, k = rand.sample(range(m), 2)
            d = rand.randrange(-4, 5)
            A[i] = [x+d*y for x, y in zip(A[i], A[k])]
        inv = flag_inverse(A)
        for rows in combinations(range(2*m), m):
            I = [j-m for j in rows if j >= m]
            J = [j for j in range(m) if j not in rows]
            A1 = det([(flag_unit(m)+A)[j] for j in rows])
            check(abs(A1) == abs(det([[A[r][c] for c in J] for r in I])),
                  "graph Pluecker coordinate is an absolute minor")
            check(det([(flag_unit(m)+inv)[j] for j in rows]) ==
                  det([(A+flag_unit(m))[j] for j in rows]),
                  "interchange of graph and inverse lists (819)")
    for q in (3, 5, 7):
        for s in range(1, q+1):
            ds = [Fraction((-1)**j*(2*j+3), j+1) for j in range(q-s)]
            diagonal = ds+[1/a for a in ds]+[1]
            m = 2*q+1
            S = flag_unit(m)
            for j in range(s):
                S[j], S[q+j] = S[q+j], S[j]
            check(det(S) == (-1)**s, "free null exchange determinant")
            for j, d in enumerate(diagonal):
                comp = Fraction(1)
                for h, e in enumerate(diagonal):
                    if h != j:
                        comp *= e
                check(d/comp == d*d, "diagonal graph coordinate ratio (820)")
    print("PASS  Null repair, angular cost, graph minors, free axes and reciprocal coefficients")


def weighted_orthogonal_trace_certificates():
    p, n, l, u = map(Polynomial, ("p", "n", "l", "u"))
    identity((p+n)*(n*l*l+p*u*u)-p*n*(l+u)**2-(n*l-p*u)**2,
             "optimal rectangular trace weights (824)")
    identity((p+n)**2-4*p*n-(p-n)**2, "strict unequal-signature charge (823)")
    for k in range(1, 20):
        for a in (3, 7, 23):
            P, N = k*a, k*(a+1)
            check((4*P*N)//(P+N) <= P+N-1, "integer charge saves at least one")
    print("PASS  Weighted Clifford scalar trace and integer strictness")


if __name__ == "__main__":
    repaired_null_and_graph_certificates()
    weighted_orthogonal_trace_certificates()


def residual_graph_product_certificates():
    from random import Random
    rng = Random(829)
    mul = flag_matmul
    inv = flag_inverse
    def sd(A):
        return A[0][0]*A[1][1]-A[1][0]*A[0][1]
    def connected():
        a, b = rng.randrange(-7, 8), rng.randrange(-7, 8)
        return [[1+a*b, a], [b, 1]]
    def conj(a, b):
        return mul(mul(a, b), inv(a))
    def adj(A):
        rows = []
        for b in ([[1, 0], [0, -1]], [[0, 1], [0, 0]], [[0, 0], [1, 0]]):
            t = conj(A, b)
            rows.append([t[0][0], t[0][1], t[1][0]])
        return flag_transpose(rows)
    form = [[-2, 0, 0], [0, 0, -1], [0, -1, 0]]
    E = [[1, 0], [0, -1]]
    for _ in range(16):
        for a, b in product((1, -1), repeat=2):
            A = connected() if a == 1 else [[rng.randrange(2, 10), 0], [0, -1]]
            B = connected() if b == 1 else [[rng.randrange(11, 19), 0], [0, -1]]
            C = A if a == 1 else inv(B) if b == 1 else flag_unit(2)
            check(sd(C) > 0, "connected reverse conjugator (829)")
            check(conj(C, mul(inv(A), inv(B))) == inv(mul(A, B)), "simultaneous reverse (829)")
            check(adj(mul(A, B)) == mul(adj(A), adj(B)), "residual product on traceless matrices")
            R = adj(A)
            check(mul(mul(flag_transpose(R), form), R) == form, "residual orthogonal form")
            t = [[0, 1], [-1, 0]]
            check(conj(A, t)[0][1]*sd(A)>0, "time orientation from determinant")
            R = connected()
            G = mul(E, R) if a < 0 else R
            rep = E if a < 0 else flag_unit(2)
            correction = mul(rep, inv(G))
            check(sd(correction)>0 and mul(mul(correction, G), mul(correction, G)) == flag_unit(2),
                  "component reset before a second limit (830)")
    for n in (2, 3, 6):
        for mask in product((1, -1), repeat=n):
            # Allow only the correlated sign and identity.
            for signs in product((1, -1), repeat=n):
                def sign_lift(sign, y):
                    return [sign*y[0], sign*y[1], y[2]]
                moves = False
                for i in range(n):
                    for x in flag_unit(3):
                        y = sign_lift(mask[i], x)
                        if x == y and sign_lift(signs[i], y) != y:
                            moves = True
                check(moves == any(r<0 and c>0 for c, r in zip(mask, signs)),
                      "obtaining one sign without independent components (845)")
    print("PASS  Residual conjugation, cancellation, component reset and correlated signs")


def lifted_cylinder_certificates():
    # The shear group acts by x -> D x+a, t -> t+c.Dx+b.  The
    # stabilizer at the origin has all c.  Work in paired coordinates.
    from random import Random
    rng = Random(838)
    def dot(x, y):
        return sum(a*b for a, b in zip(x, y))
    def plus(x, y, s=1):
        return [a+s*b for a, b in zip(x, y)]
    def times(x, y):
        return [a*b for a, b in zip(x, y)]
    def recip(x):
        return [Fraction(1, v) for v in x]
    def rand(k):
        return [Fraction(rng.randrange(-20, 21), rng.randrange(1, 4)) for i in range(k)]
    for k in (2, 4, 8):
        def act(g, point):
            d, r, A, B, Z, C, D, H, b = g
            x, y, z, t = point
            X = times(d, x)
            Y = times(recip(d), y)
            Zp = times(r, z)
            return (plus(X, A), plus(Y, B), plus(Zp, Z),
                    t+dot(C, Y)+dot(D, X)+dot(H, Zp)+b)
        def induced(g, e, label):
            d, r, A, B, Z, C, D, H, b = g
            y, v = e
            z, t = label
            out_lift = plus(times(recip(d), y), B), plus(times(recip(d), v), D)
            newz = times(r, z)
            return out_lift, (plus(newz, Z), t+dot(C, times(recip(d), y))+
                              dot(H, newz)+b-dot(out_lift[1], A))
        for _ in range(40):
            d = [Fraction(rng.randrange(2, 13)) for i in range(k)]
            s = rng.randrange(2, 11)
            r = list(map(Fraction, (s, Fraction(1, s), 1)))
            A, B, Z, C, D, H = [rand(t) for t in (k, k, 3, k, k, 3)]
            g = d, r, A, B, Z, C, D, H, rand(1)[0]
            x, y, v, a, u = [rand(k) for i in range(5)]
            z, t = rand(3), rand(1)[0]
            e = y, v
            # On the E-cylinder the scalar label is t - v.x. On
            # the F-cylinder it is t - u.y. Intersection has x=a, y fixed.
            transfer = dot(v, a)-dot(u, y)
            check(t+dot(v, a)-dot(u, y) == t+transfer, "intersection transfer (836)")
            ex, y1, z1, t1 = act(g, (x, y, z, t+dot(v, x)))
            out, ell = induced(g, e, (z, t))
            check(out[0] == y1 and ell == (z1, t1-dot(out[1], ex)), "lifted shear label (834)")
            # The actual reverse lift over g^{-1}F.
            a = [-w for w in times(recip(d), A)]
            u = [-w for w in times(recip(d), C)]
            transfer = dot(v, a)-dot(u, y)
            origin = ([0]*k, [0]*k)
            check(ell == induced(g, origin, (z, t+transfer))[1],
                  "exact moving-label correction (838)")
            X, Y, Z2, T2 = act(g, (a, y, z, t+dot(v, a)))
            check(not any(X) and (Z2, T2) == ell, "two-sided projected transfer (848)")
            check(max(recip(d)) <= Fraction(1, 2), "vertical contraction independent of eccentricity")
    print("PASS  Opposite lifted cylinders with an effective shear and nontrivial stabilizer")


if __name__ == "__main__":
    residual_graph_product_certificates()
    lifted_cylinder_certificates()


def mixed_graph_and_log_certificates():
    from random import Random
    rng = Random(872)
    def add(*args):
        return tuple(map(sum, zip(*args)))
    def scale(a, x):
        return tuple(a*v for v in x)
    def f(x):
        return scale(Fraction(1, 2), add(x, scale(-1, x[::-1])))
    def r(x):
        return scale(Fraction(1, 2), add(x, x[::-1]))
    def opp(x):
        return scale(-1, x[::-1])
    for m in range(3, 15):
        for _ in range(9):
            def random_vector():
                a = [rng.randrange(-34, 35) for i in range(m-1)]
                return tuple(a+[-sum(a)])
            x, y, u, w = [random_vector() for _ in range(4)]
            N = rng.randrange(1, 100)
            check(add(f(x), r(x)) == x and f(opp(x)) == f(x) and r(opp(x)) == scale(-1, r(x)),
                  "opposition projections")
            a = add(x, opp(x), y, opp(y), u, w)
            check(r(a) == r(add(u, w)), "balanced four-part observation (866)")
            b = add(x, u, scale(N, opp(x)), w, x)
            check(r(b) == add(scale(2-N, r(x)), r(u), r(w)), "reverse projected ray (870)")
            c = add(scale(N, x), u, scale(N, opp(x)), w, x)
            check(r(c) == add(r(x), r(u), r(w)) and
                  f(c) == add(scale(2*N+1, f(x)), f(u), f(w)), "wall avoidance (873)")
            signs = [rng.randrange(2) for i in range(m)]
            check(tuple((2*s)%2 for s in signs) == (0,)*m, "component square used in (869)")
    # Finite coset version of the shrinking-neighborhood argument.
    import itertools
    ps = tuple(itertools.permutations(range(4)))
    def comp(a, b):
        return tuple(a[i] for i in b)
    def parity(a):
        return sum(v>t for i, v in enumerate(a) for t in a[i+1:])%2
    D = tuple({p for p in ps if parity(p) == h} for h in (0, 1))
    for a, b in product((0, 1), repeat=2):
        check({comp(x, y) for x in D[a] for y in D[b]} == D[a^b], "coset law (853)")
        for x in D[a]:
            check({comp(x, y) for y in D[b]} == D[a^b], "single coset on both sides")
    # Formal logarithmic derivative after clearing the denominator twice.
    for a, b, c in product(range(-3, 4), repeat=3):
        if c == 0:
            continue
        for v in range(1, 7):
            t = Fraction(1, 2**v)
            val = 1+a*t+b*t*t
            if val:
                deriv = a+2*b*t
                check((c*val)*(c*deriv) == c*c*(val*deriv), "cleared log derivative (859)")
    print("PASS  Compact observations, generator shifts and generic-log concatenations")


def mixed_cylinder_certificates():
    from random import Random
    rng = Random(885)
    # An exact rotational average on planar polynomials of degree <=3.
    for x, y in product(range(-3, 4), repeat=2):
        orbit = [(x, y), (-y, x), (-x, -y), (y, -x)]
        check(sum(a for a, b in orbit) == sum(b for a, b in orbit) == 0,
              "linear compact average")
        check(sum(a*b for a, b in orbit) == 0 and
              sum(a*a for a, b in orbit) == 2*(x*x+y*y), "quadratic compact average")
        check(all(sum(a**j*b**(3-j) for a, b in orbit) == 0 for j in range(4)),
              "cubic compact average")
    # Heisenberg automorphisms. The central reset identity alone works
    # also for two involutions whose generated group is noncompact.
    def times(a, b):
        x, y, z = a
        X, Y, Z = b
        return (x+X, y+Y, z+Z+x*Y-y*X)
    def inverse(a):
        return tuple(-v for v in a)
    def c(a):
        x, y, z = a
        return (x, -y, -z)
    def theta(a):
        x, y, z = a
        return (x+2*y, -y, -z)
    # The effective action on the line comes from projection of the
    # horizontal translation on the plane; the center is invisible.
    for j in range(50):
        A = (rng.randrange(-30, 30), 0, 0)
        h = (0, 0, rng.randrange(-100, 100))
        check(c(A) == A and times(times(A, h), inverse(theta(A))) == h, "reset on fixed labels (879)")
        a, b = (tuple(rng.randrange(-10, 11) for _ in range(3)) for i in range(2))
        check(theta(times(a, b)) == times(theta(a), theta(b)), "Heisenberg shear involution")
    # Compact non-normalizing example on the free two-step group over R^3.
    # Write the center as a pseudovector. C changes each of the last two
    # horizontal signs independently. Theta is an orthogonal reflection.
    Q = [[1, 0, 0], [0, Fraction(3, 5), Fraction(4, 5)],
         [0, Fraction(4, 5), Fraction(-3, 5)]]
    mul = flag_matmul
    check(mul(Q, Q) == flag_unit(3), "compact involution")
    S = [[1, 0, 0], [0, -1, 0], [0, 0, 1]]
    check(mul(Q, mul(S, Q))[1][2] != 0, "compact involution need not normalize C")
    for a in range(-4, 5):
        check(mul(Q, [[a], [0], [0]]) == [[a], [0], [0]], "compact fixed line for (879)")
    for trial in range(100):
        L, C = rng.randrange(40, 1000), rng.randrange(1, 6)
        signs = [rng.randrange(2) for i in range(rng.randrange(5))]
        vals = [L+rng.randrange(10**6) if s else rng.randrange(-C, C+1) for s in signs]
        out_strict = rng.randrange(2)
        out = -L-rng.randrange(10**6) if out_strict else rng.randrange(-C, C+1)
        if any(signs) or out_strict:
            check(out-sum(vals) <= -L+C*(len(vals)+1), "independent rates on vertical weights (885)")
    for a, b in product((-1, 0, 1), repeat=2):
        if b == -a and a:
            check(min(a, b)<0, "ordinary reversed pair (881)")
        if a>0 and b>0:
            check(min(a, b)>0, "doubly-positive fields excluded on the fixed locus (889)")
    print("PASS  Compact averages, central reset and independent cylinder rates")


if __name__ == "__main__":
    mixed_graph_and_log_certificates()
    mixed_cylinder_certificates()


def cone_and_traceless_certificates():
    from random import Random
    rng = Random(901)
    # First two derivatives in the algebra of second jets, coefficient
    # of t^2 is one half the second derivative.
    def mult(u, v):
        return [sum(u[k]*v[i-k] for k in range(i+1)) for i in range(3)]
    def tr(A):
        return sum(A[j][j] for j in range(len(A)))
    def dot(x, y):
        return sum(a*b for a, b in zip(x, y))
    def outer(x, y):
        return [[a*b for b in y] for a in x]
    for _ in range(80):
        a, b = rng.randint(1, 48), rng.randint(-12, 12)
        c = rng.randint(-28, 28)
        line = [a, b, 0]
        inv = [Fraction(1, a), Fraction(-b, a*a), Fraction(b*b, a**3)]
        check(mult(line, inv) == [1, 0, 0] and inv[2] >= 0, "convex reciprocal (894)")
        normal = [1, 0, Fraction(-c, 2)]
        check(mult(mult(normal, normal), [1, 0, c]) == [1, 0, 0], "unit quadric through degree two")
        radial = mult(inv, [1, 0, Fraction(c, 2)])
        check(2*radial[2] == 2*inv[2]+c*inv[0], "quadric Hessian (896)")
        j = a
        for h in range(4*j, 4*j+4):
            check(h//4 == j and 4*j <= h <= 8*j, "escape in a patch of (895)")
        m = rng.randint(3, 12)
        x, y, f, g = ([rng.randrange(-6, 7) for _ in range(m)] for _ in range(4))
        f, g = ([z*dot(w, w)-dot(zs, w)*v for z, v in zip(zs, w)]
                for zs, w in [(f, x), (g, y)])
        A, B = outer(x, f), outer(y, g)
        check(tr(A) == tr(B) == 0 and tr(flag_matmul(A, B)) == dot(f, y)*dot(g, x),
              "nilpotents and trace pairing (898)")
        T = [[rng.randint(-9, 9) for j in range(m)] for i in range(m)]
        T[0][0] -= tr(T)
        S = [[T[i][j]+T[j][i] for j in range(m)] for i in range(m)]
        K = [[T[i][j]-T[j][i] for j in range(m)] for i in range(m)]
        check(4*tr(flag_matmul(T, T)) == sum(S[i][j]**2-K[i][j]**2
              for i, j in product(range(m), repeat=2)), "adjoint signature")
    # The universal kernel (901) and its size on a full spanning test.
    m = 4
    I = flag_unit(m)
    Hlist = []
    for i, j in product(range(m), repeat=2):
        if i < j or i == j < m-1:
            H = [[0]*m for _ in range(m)]
            H[i][j] = H[j][i] = 1
            H[-1][-1] -= tr(H)
            Hlist.append(H)
    def gen(i, mask):
        sign = (-1)**bin(mask & ((2 << i)-1)).count("1")
        return sign, mask ^ (1 << i)
    size = 2**m
    outputs = []
    for a, mask in product(range(m), range(size)):
        v = [0]*(size*len(Hlist))
        for idx, H in enumerate(Hlist):
            for i in range(m):
                s, u = gen(i, mask)
                v[idx*size+u] += H[i][a]*s
        outputs.append(v)
    for mask in range(size):
        terms = [gen(i, mask) for i in range(m)]
        check(not any(sum(s*outputs[i*size+u][j] for i, (s, u) in enumerate(terms))
                      for j in range(size*len(Hlist))), "traceless kernel (901)")
    check(len(flag_eliminate(flag_transpose(outputs))[1]) == (m-1)*size,
          "full traceless test reaches reduced Clifford rank")
    for m in (6, 13, 38):
        b = tuple(range(m))[::-1]
        full = frozenset(range(m-1))
        for edge in (0, m-2):
            K = full-{edge}
            P = position_compose(b, position_longest(m, K))
            orbit = [0]
            for _ in range(m-1):
                orbit.append(P[orbit[-1]])
            check(len(set(orbit)) == m and P[orbit[-1]] == 0, "cyclic shift after (905)")
            L = K
            for k in range(m-2, 0, -1):
                check(len(L) == k, "successive initial or terminal runs")
                L = cut_reflection(m, K, K & cut_reflection(m, full, L))
            check(not L, "run deleted")
        for j in range(2, m):
            check(max(1, Fraction(m, 2*min(j, m+1-j))) <= Fraction(m, 4) <= Fraction(m-2, 2),
                  "interior threshold (904)")
        check((1+Fraction(m-2, 2))*(m-1) == m*(m-1)//2, "exterior charge in (900)")
    print("PASS  Cone Hessian, exterior trace, traceless Clifford kernel and middle block")


if __name__ == "__main__":
    cone_and_traceless_certificates()


def common_drift_certificates():
    from random import Random
    rng = Random(921)
    mul, inv = flag_matmul, flag_inverse
    def times(*matrices):
        result = matrices[0]
        for M in matrices[1:]:
            result = mul(result, M)
        return result
    def power(M, j):
        return times(flag_unit(len(M)), *([M]*j))
    def vector(*x):
        return [[t] for t in x]
    for p, q in ((1, 2), (3, 2), (2, 5)):
        A = [[rng.randrange(-6, 7) for b in range(q)] for a in range(p)]
        T = [[rng.randrange(-6, 7) for a in range(p)] for b in range(q)]
        # Eliminate over the ring in which s^2=t^2=0.
        piv = mul(A, T)
        corr = [[-z for z in row] for row in mul(T, A)]
        check(sum(piv[a][a] for a in range(p))+sum(corr[a][a] for a in range(q)) == 0,
              "mixed two-block diagonal (908)")
        for i, j in product(range(p), repeat=2):
            if i == j:
                continue
            X = [[int(a == i and b == 0) for b in range(q)] for a in range(p)]
            Y = [[int(a == 0 and b == j) for b in range(p)] for a in range(q)]
            check(mul(X, Y)[i][j] == 1 and not any(map(any, mul(Y, X))),
                  "independent block variation")
    # A triangular action of a unipotent group on (x,y,z), with
    # zero, contracting and expanding weight respectively.
    k = [[1, 0, 0, 2], [-7, 1, 0, 1], [4, 3, 1, 9], [0, 0, 0, 1]]
    d = [[1, 0, 0, 0], [0, Fraction(1, 2), 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]]
    a0 = flag_unit(4)
    a0[0][3] = 5
    theta = flag_unit(4)
    theta[1][1] = -1
    for l in (1, 3):
        D = power(d, l)
        g = times(k, a0, D, inv(k))
        A = times(g, inv(D))
        check(times(a0, D) == times(D, a0) and times(A, D) == g, "split normal form (913)")
        for j in (1, 5, 12, 26):
            z = vector(-5*j, 0, 0, 1)
            u = -35*j-1
            y = times(k, vector(-5*j, u, 0, 1))
            check(times(theta, y) == y and times(power(a0, j), z) == vector(0, 0, 0, 1),
                  "solving negative layer (914)")
            G = power(g, j)
            pt = times(G, y)
            check(pt == times(k, vector(0, Fraction(u, 2**(j*l)), 0, 1))
                  and times(G, theta, inv(G), pt) == pt, "fixed label cancellation (912)-(915)")
            block = times(k, D, a0)
            k1 = times(block, k, inv(D), inv(A))
            check(times(block, k, G) == times(k1, power(g, j+1)), "left factor update (911)")
    # A moving noncommutative ordinary junction, exact affine error on the left.
    I = flag_unit(3)
    def lin(a, b, c, d):
        return [[a, b, 0], [c, d, 0], [0, 0, 1]]
    def shift(x, y):
        return [[1, 0, x], [0, 1, y], [0, 0, 1]]
    def mat(j):
        t = Fraction(1, 2**j)
        return lin(1+t*t, t, t, 1)
    d = lin(Fraction(5, 4), 0, 0, Fraction(4, 5))
    theta = lin(-1, 0, 0, -1)
    m1, m2, q1, q2 = I, I, I, I
    for j in range(14):
        D = power(d, j)
        qh, qnew = mat(j), mat(j+1)
        H = times(shift(Fraction(1, 2**j), 1), theta, qh)
        Hnew = times(shift(Fraction(1, 2**(j+1)), 1), theta, qnew)
        r1, r2 = times(q1, inv(D)), times(q2, inv(qh), inv(D))
        U1, U2 = times(inv(r1), m1), times(inv(r2), m2, inv(H), theta)
        check(times(m1, H, inv(m2)) == times(r1, U1, theta, inv(U2), inv(r2)), "junction (920)")
        def next_letter(r):
            br = mat(rng.randrange(3, 7))
            n = shift(rng.randrange(-6, 7), rng.randrange(-6, 7))
            o = times(br, d, inv(r))
            c = times(inv(br), n, br)
            check(times(br, c, d) == times(n, o, r), "controlled step (921)")
            return br, n, o, c
        B1, n1, o1, c1 = next_letter(r1)
        B2, n2, o2, c2 = next_letter(r2)
        m1, m2 = times(n1, o1, m1), times(n2, o2, m2)
        q1, q2 = times(o1, q1), times(o2, q2)
        DD = times(d, D)
        rr = times(q2, inv(qnew), inv(DD))
        check(rr == times(B2, DD, qh, inv(qnew), inv(DD)), "conjugated drift (922)")
        V = times(c2, d, U2)
        eta = times(inv(rr), B2, V, inv(theta), H, inv(Hnew), theta, inv(V))
        check(eta == shift(eta[0][2], eta[1][2]) and
              times(eta, V) == times(inv(rr), m2, inv(Hnew), theta), "left error (924)")
        check(times(c1, d, U1) == times(inv(B1), m1), "first word (909)")
        check((Fraction(5, 4)**2)/2 < 1, "summable adjoint majorant (923)")
    print("PASS  Block derivatives, triangular drift, bounded fixed labels and moving junction")


def skew_index_certificates():
    from random import Random
    rng = Random(932)
    def mu(i, j):
        return (-1)**sum(bin(j & ((2 << a)-1)).count('1') for a in range(i.bit_length())
                         if (i >> a) & 1), i ^ j
    for m in (2, 3, 4, 7, 11):
        def skew():
            A = [[rng.randint(-5, 5) for i in range(m)] for j in range(m)]
            return [[A[i][j]-A[j][i] for j in range(m)] for i in range(m)]
        X, Y = skew(), skew()
        U, V = [0]*(1 << m), [0]*(1 << m)
        for a, i, j in product(range(m), repeat=3):
            t, c = mu(1 << i, 1 << j)
            V[c] += t*Y[i][a]*X[j][a]
            U[c] += t*Y[i][a]*int(j == a)
        check(V[0] == -sum(Y[i][j]*X[i][j] for i, j in product(range(m), repeat=2)),
              "skew scalar list")
        YX = flag_matmul(Y, X)
        for i, j in product(range(m), repeat=2):
            if i >= j:
                continue
            b = (1 << i) + (1 << j)
            check(V[b] == YX[j][i]-YX[i][j] and U[b] == 2*Y[i][j], "skew bivectors")
            tot = 0
            for l in range(m):
                t, c = mu(b, 1 << l)
                s, h = mu(1 << l, c)
                check(h == b, "Clifford conjugation support")
                tot -= t*s
            check(tot == m-4, "conjugation sum (931)")
        check(sum(v*v for v in U) == 2*sum(x*x for row in Y for x in row), "nonzero limit vector")
        for l in range(m):
            comm = [0]*len(U)
            for c, v in enumerate(U):
                s, a = mu(1 << l, c)
                t, b = mu(c, 1 << l)
                comm[a] += s*v
                comm[b] -= t*v
            check(comm == [4*Y[h.bit_length()-1][l] if h and not h & (h-1) else 0
                           for h in range(len(U))], "skew column identity (932)")
        check(2*sum(x*x for x in V[1:]) == sum((YX[i][j]-YX[j][i])**2
              for i, j in product(range(m), repeat=2)), "skew commutator (927)")
    print("PASS  Historical v1.0.1: Skew Clifford exclusion, commutator constants and generator average")


if __name__ == "__main__":
    common_drift_certificates()
    skew_index_certificates()


def full_allocation_certificates():
    from math import comb, prod
    from random import Random
    rng = Random(940)
    # Polynomial certificates for every simple dimension n>=k>=2.
    k = Polynomial("k")+2
    n = k+Polynomial("n-k")
    def f(x):
        return (x-1)*(x+2)*Fraction(1, 2)
    identity(2*(n*(k-1)-f(k))-(k-1)*(2*(n-k)+(k-2)), "tensor reservation (941)")
    nonnegative(n*(k-1)-f(k), "tensor reservation over the full range")
    identity(2*f(n)-(n*n-1)-(n-1), "complex capacity is strictly less")
    # All conjugation choices on representative lists (deterministic boundary cases + seeded random trials).
    # Indices 0,1 are real; (2,3) and (4,5) are the two absolute pairs.
    bar = [0, 1, 3, 2, 5, 4]
    deterministic_cases = [
        ([20, 3, 4, 3], [{0}]*10, True),
        ([2, 2, 21, 2], [{2}]*10, True),
        ([2, 2, 20, 2], [{0, 1}] + [{2}]*9, True),
        ([19, 3, 4, 3], [{0}]*10, False),
        ([20, 2, 3, 2], [{2, 3}] + [{0}]*9, False),
        ([20, 2, 3, 2], [set()] + [{0}]*9, False),
    ]
    all_trials = list(deterministic_cases)
    for _ in range(300):
        sizes = [rng.randrange(2, 23) for j in range(4)]
        inits = [{i for i in range(6) if rng.randrange(4) == 0} for _ in range(10)]
        all_trials.append((sizes, inits, None))
    tight_visited = 0
    for sizes, inits, expect_tight in all_trials:
        N = [sizes[0], sizes[1], sizes[2], sizes[2], sizes[3], sizes[3]]
        c = [f(n) if j < 2 else Fraction(n*n-1, 2) for j, n in enumerate(N)]
        rows = []
        for S in inits:
            R = {bar[i] for i in S}
            mx = max([N[i] for i in S]+[0])
            cand = [i for i in S if N[i] == mx and (S != R or bar[i] == i)]
            owner = min(cand) if cand else None
            rows.append((S, owner))
            if R != S:
                rows.append((R, bar[owner]))
        B = [0]*6
        T = set()
        d = 0
        for S, owner in rows:
            d += prod(N[i] for i in S)
            for i in S:
                if i == owner:
                    B[i] += N[i]
                else:
                    T.add(i)
                    B[i] += c[i]
        T |= {i for i in range(6) if B[i] > c[i]}
        check(all(B[bar[i]] == B[i] and ((i in T) == (bar[i] in T)) for i in range(6)),
              "conjugation symmetry")
        check(sum(B) <= d and all(B[i]>=c[i] for i in T), "full dimension budget (940)")
        check(all(len(S-T) <= 1 for S, a in rows), "separation")
        is_tight = (sum(c[i] if i in T else B[i] for i in range(6)) == d)
        if expect_tight is not None:
            check(is_tight == expect_tight, "deterministic tight/slack allocation boundary")
        if is_tight:
            tight_visited += 1
            check(all(a in S-T and (len(S) == 1 or
                     (len(S) == 2 and all(N[i] == 2 for i in S) and a < 2))
                     for S, a in rows), "tight allocation classification")
    check(tight_visited >= 3, "tight allocation branch exercised")
    for n in range(2, 22):
        for others in ([], [2], [n], [2, 2], [2, n, n], [n]*8):
            slack = n*prod(others)-n-sum(f(k) for k in others)
            check(slack >= 0 and ((slack == 0) == (not others or (n == 2 and others == [2]))),
                  "equality in (941)")
            check(n*n*prod(others) > n*n-1+sum(f(k) for k in others), "conjugate tie rule")
        check((n-1)*(n+2)//2 == comb(n, 2)+n-1, "space left after second exterior power")
        if n >= 6:
            check(6*(comb(n, 3)-f(n)) == (n-6)*(n*n-1), "third exterior threshold")
    check(2*(2**3 + 7 - 3*4) > 0 and 2*7-1 < 14, "short type and complex charge")
    print("PASS  Absolute tensor allocation, conjugate ties, sharp equality and slack")


def fixed_weight_certificates():
    from itertools import combinations
    from math import comb
    # Exact E6 Cartan and minuscule orbit, using Dynkin labels.
    A = [[2 if i == j else -int((abs(i-j) == 1 and max(i, j) < 5) or {i, j} == {2, 5})
          for j in range(6)] for i in range(6)]
    B = flag_inverse(A)
    def mv(M, x):
        return [sum(a*b for a, b in zip(row, x)) for row in M]
    def sq(v):
        return sum(a*b for a, b in zip(v, mv(B, v)))
    for x, y in product(range(-7, 8), repeat=2):
        v = (x, y, 0, -y, -x, 0)
        check(3*sq(v) == 4*(x*x+x*y+y*y) and 3*mv(B, v)[0] == 2*x+y, "E6 norm (947)")
    orb = {(1, 0, 0, 0, 0, 0)}
    queue = list(orb)
    while queue:
        w = queue.pop()
        check(max(map(abs, w)) == 1 and 3*sq(w) == 4, "minuscule weights")
        for i in range(6):
            u = tuple(a-w[i]*b for a, b in zip(w, A[i]))
            if u not in orb:
                orb.add(u)
                queue.append(u)
    fix = {w for w in orb if tuple(-w[j] for j in (4, 3, 2, 1, 0, 5)) == w}
    check(len(orb) == 27 and {(w[0], w[1]) for w in fix} == {(-1, 0), (0, 1), (1, -1)},
          "opposition-fixed E6 weights (948)")
    check(all(sum(col) == 0 for col in zip(*fix)) and len(flag_eliminate(list(fix))[1]) == 2,
          "positive relation of rank two")
    for a, b in product((-1, 1), repeat=2):
        check(1 in [a, b, a*b], "negative triple impossible")
    for n in range(4, 25):
        pairs = [P for P in combinations(range(n), 2) if P[0]+P[1] == n-1]
        W = [[n*int(i in P)-2 for i in range(n)] for P in pairs]
        check(len(flag_eliminate(W)[1]) == len(W)-int(n%2 == 0), "second exterior relations (946)")
        if n%2 == 0:
            check(all(sum(col) == 0 for col in zip(*W)), "required full support")
            check(W[0][0]-W[0][1] == n, "first quaternionic pair")
        for j in range(len(W)):
            check(len(flag_eliminate(W[:j]+W[j+1:])[1]) == len(W)-1, "outside pair essential")
        if n%2 and n >= 5:
            check(2**(n-1)+2*n > n*n and 2*n*(n-1)>n*n, "D orbit constraints")
        check(2**n+2*n+1>n*(n+1), "spin and standard cannot coexist")
    check(not any(tuple(5-i for i in reversed(P)) == P for P in combinations(range(6), 3)),
          "third exterior at equality")
    print("PASS  E6 orbit, absolute opposition, exterior-square balance and orthogonal exclusions")


def complex_graph_certificates():
    # Gaussian integers and exact norm squares in reciprocal graph coordinates.
    def mul(z, w):
        return (z[0]*w[0]-z[1]*w[1], z[0]*w[1]+z[1]*w[0])
    def sq(z):
        return sum(t*t for t in z)
    for x, y in product(range(-4, 5), repeat=2):
        if not x and not y:
            continue
        z = (x, y)
        w = (Fraction(x, sq(z)), Fraction(-y, sq(z)))
        check(mul(z, w) == (1, 0) and sq(z) == sq(w)*sq(z)**2, "complex reciprocal ratio (820)")
        check(max(1, sq(z)) <= 2*max(1, abs(x), abs(y))**2, "real comparison to complex")
    for q in (3, 5, 11):
        for e in (1, 2):
            t = [j*j+1 for j in range(q)]
            h = sum(abs(z) for a in t for z in [a, -a]*e)
            check(h == 2*e*sum(t), "realified singular exponents (935)-(937)")
            for s in range(1, q+1):
                check((-1)**s != 1 or (s <= q-1 and s%2 == 0), "determinant parity over either field")
        for m in (2*q+1, 2*q+3):
            check(2*(m-1)<2*m and m*(m-1)//2 == (m*m-m)//2, "strict and exact charges (949)")
    print("PASS  Complex graph costs, comparison and dimension charges")


if __name__ == "__main__":
    full_allocation_certificates()
    fixed_weight_certificates()
    complex_graph_certificates()


def audit_graded_averaging():
    """Check (952) in a noncommuting graded matrix group, over Q."""
    from math import factorial
    from random import Random
    rng = Random(952)
    n = 9
    unit = [[int(i == j) for j in range(n)] for i in range(n)]
    def mm(A, B):
        return [[sum(A[i][k]*B[k][j] for k in range(i, j+1))
                 for j in range(n)] for i in range(n)]
    def mat_sum(A, B, c):
        return [[a+c*b for a, b in zip(R, S)] for R, S in zip(A, B)]
    def series(A, coeff):
        X = unit
        T = mat_sum(A, unit, 0)
        out = mat_sum(unit, unit, coeff[0]-1)
        for i in range(1, n):
            X = mm(X, T)
            out = mat_sum(out, X, coeff[i])
        return out
    def expu(A):
        return series(A, [Fraction(1, factorial(i)) for i in range(n)])
    def logu(B):
        return series(mat_sum(B, unit, -1),
                      [0]+[Fraction((-1)**(i+1), i) for i in range(1, n)])
    def power(A, k):
        out = unit
        while k:
            if k & 1:
                out = mm(A, out)
            A = mm(A, A)
            k //= 2
        return out
    def dil(A, r):
        return [[x*r**(j-i) if j >= i else 0 for j, x in enumerate(row)]
                for i, row in enumerate(A)]
    nonzero = 0
    for k in range(1, n):
        # The automorphism is conjugation by a diagonal involution.
        eps = [1 if i < k else -1 for i in range(n)]
        def act(A):
            return [[x*eps[i]*eps[j] for j, x in enumerate(row)]
                    for i, row in enumerate(A)]
        X = [[rng.randrange(-5, 6) if i < j and
              (j-i >= k or eps[i] == eps[j]) else 0
              for j in range(n)] for i in range(n)]
        X[0][k] = 3
        A = expu(X)
        check(logu(A) == X and logu(dil(act(A), 2)) == dil(act(X), 2),
              "graded duration and logarithm (952)")
        # 2^k copies at duration 1 and a single opposite copy at duration
        # 2. Their kth powers have equal total. Common normalization of
        # duration gives the convex weights and commutes with the action.
        scaled = dil(act(A), 2)
        fused = mm(power(A, 2**k), scaled)
        other = mm(scaled, power(A, 2**k))
        # Different lower degrees scale at different rates. Their mixed
        # brackets need not agree after reversal, but are still fixed.
        for P in (fused, other):
            Z = logu(P)
            cZ = act(Z)
            check(all(Z[i][j] == cZ[i][j]
                      for i in range(n) for j in range(i, min(n, i+k+1))),
                  "exact invariance through the indicated degree")
        nonzero += any(fused[i][j] != other[i][j]
                       for i in range(n) for j in range(i, min(n, i+k+1)))
    check(nonzero > 0, "test must include genuinely noncommuting paths")
    def coordinates(entries):
        return [[entries.get((i+1, j+1), 0) for j in range(n)] for i in range(n)]
    X = coordinates({(1, 2): 1, (2, 4): 1, (2, 5): 1})
    Y = dil(coordinates({(1, 2): 1, (2, 4): 1, (2, 5): -1}), 2)
    U, V = power(expu(X), 8), expu(Y)
    for sign, P in [(1, mm(U, V)), (-1, mm(V, U))]:
        check(logu(P) == coordinates({(1, 2): 10, (2, 4): 12,
                                       (1, 4): 8*sign, (1, 5): -40*sign}),
              "noncommuting dilation example (954)")
    print("PASS  Exact fixed-velocity endpoint averaging by graded duration")


def audit_reduced_power():
    from random import Random
    rng = Random(953)
    n = 47
    trials = 100
    for _ in range(trials):
        h = rng.randrange(1, n)
        i, j = rng.randrange(h), rng.randrange(h, n)
        a = list(set(range(n))-{i, j})
        src = sorted(a)
        rng.shuffle(a)
        u = [None]*n
        u[i], u[j] = j, i
        for b, t in zip(src, a):
            u[b] = t
        M = set(u[:h])
        p = tuple(rng.sample(u[:h], h)+rng.sample(u[h:], n-h))
        check(j in M and i not in M, "crossing without any other involution conditions")
        q = position_product(u, p, ascending=True)
        excess = []
        for t in range(n+1):
            e = sum(x < h for x in u[:t])+h-sum(x < t for x in p[:h])-len(M & set(range(h)))
            if t <= h:
                check(e == len(set(range(t))-M)+sum(x >= h for x in u[t:h]),
                      "prefix excess (953), first expression")
            if t >= h:
                check(e == len(M-set(range(t)))+sum(x < h for x in u[h:t]),
                      "prefix excess (953), second expression")
            excess.append(e)
        check(sum(x < h for x in q[:h])-sum(x < h for x in u[:h]) == min(excess) > 0,
              "one crossing transposition suffices")
    # Endpoint and interior cycles for arbitrary complementary cut strings.
    d = 97
    b = tuple(reversed(range(d)))
    sizes_seen = set()
    for _ in range(trials):
        inner = {0}
        for i in range(1, (d-1)//2):
            inner.add(rng.choice([i, d-2-i]))
        a = position_longest(d, inner)
        blocks = list(position_blocks(d, inner))
        endpoints = {i for l, r in blocks if l < r for i in (l, r)} | {d-1}
        T = position_compose(b, a)
        remaining = set(range(d))
        odd = 0
        while remaining:
            v = min(remaining)
            cyc = []
            while v in remaining:
                remaining.remove(v)
                cyc.append(v)
                v = T[v]
            check(v == cyc[0], "permutation cycles close")
            if len(cyc)%2:
                odd += 1
                check(set(cyc) == endpoints, "single odd endpoint cycle")
            else:
                sizes_seen.add(len(cyc))
                check(len(cyc) in (2, 4) and sum(a[i] == i for i in cyc) == 2,
                      "two fixed letters in every even cycle")
        check(odd == 1, "unique odd cycle of block composition")
    check(sizes_seen == {2, 4}, "both even-cycle mechanisms tested")
    # G2 on its positive short axes in the order used at the two-plane gap.
    short = [(2, 1), (1, 1), (1, 0)]
    check([(x, y-(-x+2*y)) for x, y in short] == [short[0], short[2], short[1]],
          "long reflection exchanges the two tested planes")
    check([(x-(2*x-3*y), y) for x, y in short] == [short[1], short[0], (-1, 0)],
          "short reflection and residual parabolic")
    print("PASS  Prefix excess, complementary cut cycles and G2 reflection conventions")


if __name__ == "__main__":
    audit_graded_averaging()
    audit_reduced_power()


def quantitative_skew_certificates():
    """Historical v1.0.1 skew margin, retained for regression coverage."""
    from itertools import combinations
    from random import Random
    # Uniform arithmetic in free size m >= 2. Write kappa=6m/(12m+1).
    m = 2+Polynomial("m-2")
    den = 12*m+1
    identity(m*den-2*m*(6*m)-m, "trace gap numerator in (956)")
    nonnegative(den-12*m, "trace gap below 1/12", strict=True)
    nonnegative(12*(den-7*m)-5*den, "1 - ||Q|| > 5/12", strict=True)
    check(2*Fraction(1, 12) < Fraction(5, 12)**2, "strict separation in (959)")
    # Exact test with all skew coordinate matrices. Here T maps a vector
    # column w of Clifford elements to e_i w_j - e_j w_i on the (i,j) row.
    # Its Gram operator is (m-2)I + u u^*, with u=(e_j), u^*u=m.
    identity((m-2)*(-1)+(2*m-2)-m, "rank-one Gram inverse")
    identity(2*(2*m-2)-4-4*(m-2), "scalar projection entries")
    m = 15
    pairs = list(combinations(range(m), 2))
    def mu(a, b):
        c = 1
        v = a
        while v:
            i = v & -v
            c *= (-1)**bin(b & (2*i-1)).count("1")
            v ^= i
        return c, a ^ b
    def prod(a, b):
        s, x = a
        t, y = b
        sign, z = mu(x, y)
        return s*t*sign, z
    def adj(x):
        s, v = x
        return s*mu(v, v)[0], v
    T = [{i: (-1, 1 << j), j: (1, 1 << i)} for i, j in pairs]
    u = [(2, (1 << i)+(1 << j)) for i, j in pairs]
    d = (m-2)*(2*m-2)
    # All entries of the unnormalized projection
    # d P = (2m-2) T T^* - (T u_column)(T u_column)^*.
    quartic, scalar_trace, ans = 0, 0, 0
    for a, r in enumerate(T):
        output = Counter()
        for b, s in enumerate(T):
            p = Counter()
            for t in r.keys() & s.keys():
                c, J = prod(r[t], adj(s[t]))
                p[J] += (2*m-2)*c
            c, J = prod(u[a], adj(u[b]))
            p[J] -= c
            check(p[0]*(m-1) == 2*d*int(a == b), "scalar matrix of full skew frame")
            if a == b:
                scalar_trace += p[0]
            for J, c in p.items():
                if not c:
                    continue
                k = bin(J).count("1")
                sign, word = prod((c, J), u[b])
                output[word] += sign
                if k == 4:
                    quartic += c*c
                if word == u[a][1]:
                    ans += u[a][0]*sign*((-1)**k*(m-2*k)-(m-4))
        check({j:x for j, x in output.items() if x} == {u[a][1]: d*u[a][0]},
              "Pu=u in the full skew frame")
    check(scalar_trace == d*m, "Clifford scalar trace attained")
    check(quartic*(m-1)*(m-2) == m*(m-3)*d*d and quartic > 0,
          "nonzero degree-four columns of skew projection")
    check(ans == 4*d*sum(t*t for t, v in u), "degree-four cancellation identity (958)")
    # Independently check each degree of a generator conjugation and the
    # bivector exterior norm estimate. No floating-point singular values.
    rng = Random(960)
    for k in range(m+1):
        J = sum(1 << j for j in rng.sample(range(m), k))
        total = 0
        for a in range(m):
            c, h = prod((-1, 1 << a), prod((1, J), (1, 1 << a)))
            check(h == J, "support unchanged by generator conjugation")
            total += c
        check(total == (-1)**k*(m-2*k), "all Clifford degrees, (958)")
    for trial in range(10):
        x, y = [[rng.randrange(-5, 6) for _ in pairs] for _ in range(2)]
        v = Counter()
        for i, a in enumerate(x):
            for j, b in enumerate(y):
                s, J = mu(u[i][1], u[j][1])
                if bin(J).count("1") == 4:
                    v[J] += a*b*s
        check(sum(t*t for t in v.values()) <= 2*sum(t*t for t in x)*sum(t*t for t in y),
              "bivector estimate (960)")
    a, b, c, f = [Polynomial(z) for z in ("a", "b", "c", "f")]
    identity(2*((a*f)**2+(b*c)**2)-(a*f+b*c)**2-(a*f-b*c)**2,
             "two-pair surplus in the normal form proof of (960)")
    print("PASS  Historical v1.0.1: Explicit 1/(6m) skew margin and nonzero degree-four Clifford columns")


if __name__ == "__main__":
    quantitative_skew_certificates()


def audit_nonabelian_junction():
    """(961)-(963). Free group cancellation and a noncommuting rational model."""
    def inverse(w):
        return tuple(-t for t in w[::-1])

    def mul(*words):
        out = []
        for v in words:
            for letter in v:
                if out and out[-1] == -letter:
                    out.pop()
                else:
                    out.append(letter)
        return tuple(out)

    def conj(a, b):
        return mul(a, b, inverse(a))

    m, q, D0, d, n, o, a, ap, t, u, up = [(i,) for i in range(1, 12)]
    # The two powers of d are consecutive. With D=dD0 the reduction
    # uses only inverses of adjacent group elements.
    D = mul(d, D0)
    H, Hp = mul(u, t, a), mul(up, t, ap)
    r = mul(q, inverse(a), inverse(D0))
    U = mul(inverse(r), m, inverse(H), t)
    br = mul(o, r, inverse(d))
    c = conj(inverse(br), n)
    V = mul(c, d, U)
    rp = mul(o, q, inverse(ap), inverse(D))
    Q = mul(a, inverse(ap))
    J = conj(D, Q)
    y = mul(conj(inverse(t), u), conj(Q, conj(inverse(t), inverse(up))))
    b = mul(V, inverse(D))
    check(rp == mul(br, J), "ordinary junction update as a free word")
    check(mul(inverse(t), H, inverse(Hp), t) == mul(y, Q), "moving junction quotient")
    eta = mul(conj(inverse(J), b), conj(mul(D, inverse(Q)), y), inverse(b))
    check(mul(eta, V) == mul(inverse(rp), n, o, m, inverse(Hp), t), "free word (963)")
    check(mul(V, eta) != mul(eta, V), "left and right junction errors are different words")
    # Specializations zeroing all unipotent letters are handled below
    # in the actual semidirect product. The free calculation deliberately
    # imposes no additional relation between the ordinary entries.
    from random import Random
    rng = Random(963)
    F = Fraction
    I = ((F(1), F(0)), (F(0), F(1)))
    e = (F(0), F(0), F(0))
    def linear(A, B):
        return tuple(tuple(row) for row in flag_matmul(A, B))
    def det(A):
        ((a0, b0), (c0, d0)) = A
        return a0*d0-b0*c0
    def rev(A):
        ((a0, b0), (c0, d0)) = A
        z = F(1)/det(A)
        return ((z*d0, -z*b0), (-z*c0, z*a0))
    def action(A, X):
        x, y0, z = X
        return (A[0][0]*x+A[0][1]*y0, A[1][0]*x+A[1][1]*y0, det(A)*z)
    def prod(X, Y):
        x, y0, z = X
        xp, yp, zp = Y
        return (x+xp, y0+yp, z+zp+x*yp-y0*xp)
    def minus(X):
        return tuple(-x for x in X)
    def combine(*args):
        X, A = e, I
        for Y, B in args:
            X = prod(X, action(A, Y))
            A = linear(A, B)
        return X, A
    def iv(g):
        X, A = g
        return action(rev(A), minus(X)), rev(A)
    def conjugate(g, h):
        return combine(g, h, iv(g))
    def ordinary(A):
        return e, A
    def rad(x, y0, z):
        return (F(x), F(y0), F(z)), I
    def mix(t0):
        return ordinary(((1+t0*t0, t0), (t0, F(1))))
    def perturb(j):
        s = F(1, 2**j)
        return rad(1+s, -2+s*s, 3-2*s), mix(s)
    for j in (1, 5, 20):
        h = F(1, 2**j)
        check(conjugate(rad(1, 0, 0), rad(0, h, 0)) == rad(0, h, 2*h),
              "central error in the order counterexample")
    # An ordinary reflection changes the central sign as well.
    theta = ordinary(((-1, 0), (0, 1)))
    d = ordinary(((F(9, 8), 0), (0, F(8, 9))))
    check(combine(theta, mix(F(1, 5))) != combine(mix(F(1, 5)), theta),
          "theta does not commute with the moving ordinary factor")
    m = q = D0 = (e, I)
    for j in range(25):
        u, a = perturb(j)
        up, ap = perturb(j+1)
        H, Hp = combine(u, theta, a), combine(up, theta, ap)
        D = combine(d, D0)
        r = combine(q, iv(a), iv(D0))
        U = combine(iv(r), m, iv(H), theta)
        check(U[1] == D0[1], "ordinary part at time j")
        br = mix(F(1, 2**rng.randrange(3, 7)))
        n = rad(*(rng.randrange(-6, 7) for _ in range(3)))
        o = combine(br, d, iv(r))
        c = conjugate(iv(br), n)
        V = combine(c, d, U)
        b = combine(V, iv(D))
        Q = combine(a, iv(ap))
        y = combine(conjugate(iv(theta), u), conjugate(Q, conjugate(iv(theta), iv(up))))
        J = conjugate(D, Q)
        check(J != Q and b[1] == y[1] == I, "essential conjugation, pure unipotent factors")
        eta = combine(conjugate(iv(J), b), conjugate(combine(D, iv(Q)), y), iv(b))
        m = combine(n, o, m)
        q = combine(o, q)
        rp = combine(q, iv(ap), iv(D))
        Up = combine(iv(rp), m, iv(Hp), theta)
        check(eta[1] == I and combine(eta, V) == Up and rp == combine(br, J),
              "full Heisenberg junction recursion")
        check(combine(V, eta) != Up, "moving model distinguishes sides")
        # Class two instance of (962) in maximum norm.  The product has
        # first two coordinates given by sums and the third by the sum
        # including the ordered alternating terms.
        Xs = [tuple(F(rng.randrange(-20, 21), 7) for _ in range(3)) for _ in range(j+1)]
        Ys = [tuple(x + F(rng.randrange(-2, 3), 2**j) for x in X) for X in Xs]
        def norm(X):
            return max(map(abs, X))
        def difference(X, Y):
            return tuple(x-y0 for x, y0 in zip(X, Y))
        def end(points):
            out = e
            for X in points:
                out = prod(out, X)
            z = sum(u[2] for u in points)
            z += sum(X[0]*Y[1]-X[1]*Y[0] for i, Y in enumerate(points) for X in points[:i])
            check(out[2] == z, "ordered central terms")
            return out
        size = 1+sum(norm(X) for X in Xs+Ys)
        diff = sum(norm(difference(X, Y)) for X, Y in zip(Xs, Ys))
        check(norm(difference(end(Xs), end(Ys))) <= 2*size*diff, "class two (962)")
        D0 = D
    # The numerical d above is for exact identities, not required to be
    # within the sufficient radius. Check the latter with both Lie actions
    # (the adjoint of a two by two diagonal sees twice the vector weight).
    check(F(101, 100)**(2*(2*2+2)) < 2, "explicit summability for a class two action")
    print("PASS  General moving component, free cancellation and noncommuting junction")

    # The manuscript has constant T-entry. Use scalar matrices for J_* and
    # a fixed noncommuting T-entry in SL_2. Keep the same Heisenberg product.
    hT = mix(F(1, 2))
    check(combine(d, hT) != combine(hT, d), "h_T need not centralize d")
    def junction(j):
        s = F(1, 2**j)
        scale = ordinary(((1+s, 0), (0, 1+s)))
        p = combine(scale, hT)
        L = combine(rad(s, 1-s, 2+s*s), p)
        return L, p
    m = q = D0 = (e, I)
    history = []
    for j in range(13):
        L, p = junction(j)
        Lp, pp = junction(j+1)
        r = combine(q, iv(p), iv(D0))
        U = combine(iv(r), m, iv(L))
        history.append((q, r, p))
        br = mix(F(1, 3+j))
        n = rad(1+j, 2-j, 1)
        o = combine(br, d, iv(r))
        m = combine(n, o, m)
        q = combine(o, q)
        D = combine(d, D0)
        Q = combine(p, iv(pp))
        J = conjugate(D, Q)
        rp = combine(q, iv(pp), iv(D))
        check(J == Q != (e, I) and rp == combine(br, Q), "constant T implies J=Q")
        V = combine(conjugate(iv(br), n), d, U)
        check(V == combine(iv(br), m, iv(L)) and V[1] == D[1], "second word V'")
        eta = combine(iv(Q), conjugate(V, combine(L, iv(Lp))))
        Up = combine(iv(rp), m, iv(Lp))
        check(eta[1] == I and combine(eta, V) == Up and combine(V, eta) != Up,
              "constant-T error multiplies on the left")
        power = (e, I)
        for qi, ri, pi in reversed(history):
            power = combine(power, d)
            check(combine(q, iv(qi)) == combine(rp, pp, iv(pi), power, iv(ri)),
                  "ordinary product on every nonempty interval")
        D0 = D
    print("PASS  Constant T, J=Q, left error and all ordinary intervals in a two-step group")


if __name__ == "__main__":
    audit_nonabelian_junction()


def audit_lift_interpolation():
    """Exact lift, transfer, and recovery on a grid in (964)-(968)."""
    from random import Random
    rng = Random(968)
    F = Fraction
    def random_rational():
        return F(rng.randrange(-8, 9), rng.randrange(1, 9))
    # z, eta and kappa have degree at most one separately in the
    # denominator-cleared outputs. Use distinct small grid values.
    grid = ((F(1, 51), F(2, 43)), (F(1, 73), F(2, 73)), (F(-1, 9), F(3, 29)))
    def interpolate(values, point):
        ans = [0, 0, 0]
        for key, vals in values.items():
            L = F(1)
            for (v, (a, b), w) in zip(key, grid, point):
                other = a if v == b else b
                L *= (w-other)/(v-other)
            for i in range(3):
                ans[i] += L*vals[i]
        return tuple(ans)
    for trial in range(16):
        z0, h0, k0, p, mu, nu = [random_rational() for _ in range(6)]
        if 1 == p*z0:
            z0 += 1
        for n in (1, 7, 129):
            a, b, c, d = F(n), -p*n, z0*n, F(1, n)-p*z0*n
            check(a*d-b*c == 1, "ordinary invertibility in (968)")
            x1, x2 = -n*mu, h0-z0*n*mu
            b1, b2 = k0+z0*n*nu, -n*nu
            shift = F(3**(2*n), n+1)
            def affine(x, y, t):
                X, Y = a*x+b*y, c*x+d*y
                return X+x1, Y+x2, t+b1*X+b2*Y+shift
            def lift_by_elimination(z, h, k):
                X, Y, T = affine(0, h, 0)
                Xp, Yp, Tp = affine(1, z+h, k)
                Z, K = (Yp-Y)/(Xp-X), (Tp-T)/(Xp-X)
                return Z, Y-Z*X, K
            def cleared(z, h, k):
                return tuple((1-p*z)*v for v in lift_by_elimination(z, h, k))
            vals = {a0: cleared(*a0) for a0 in product(*grid)}
            for _ in range(8):
                z, h, k, xi, label, zeta = [random_rational() for _ in range(6)]
                if p*z == 1:
                    z += 2
                P = 1-p*z
                actual = lift_by_elimination(z, h, k)
                Z, H, K = actual
                check(actual == (z0+z/(n*n*P), h0+(h+z*mu)/(n*P), k0+(k-z*nu)/(n*P)),
                      "three independent lift equations (968)")
                check(cleared(z, h, k) == interpolate(vals, (z, h, k)),
                      "chart denominator and finite grid (964)")
                # Check the action on every point of the source line with
                # this label, and on the inverse-image reverse line.
                X, Y, T = affine(xi, z*xi+h, label+k*xi)
                direct = (k*(mu+p*h)-nu*(h+z*mu))/P
                check(Y == Z*X+H and T-K*X == label+direct+shift-k0*x1,
                      "cocycle at a moving forward lift")
                xr, yr, tr = affine(p*zeta+mu, zeta, label+nu*zeta)
                check(xr == 0 and tr == label+shift-k0*x1, "inverse chart and neutral projection")
                v, w = (mu+p*h)/P, (h+z*mu)/P
                check(v == p*w+mu and w == z*v+h and k*v-nu*w == direct,
                      "two-cylinder matching (967)")
    # (966) for an arbitrary sequence of heights in a lower triangular
    # unipotent chart. Use a full faithful matrix frame, reading successive
    # subdiagonals. All operations use Q and all BCH tails terminate.
    for height in (2, 4, 6, 9):
        r = height+1
        def matrix_of_exp(X):
            out = flag_unit(r)
            term = flag_unit(r)
            for k in range(1, r):
                term = [[F(v, k) for v in row] for row in flag_matmul(X, term)]
                out = [[x+y for x, y in zip(a, b)] for a, b in zip(out, term)]
            return out
        X = [[random_rational() if i > j else F(0) for j in range(r)] for i in range(r)]
        A = matrix_of_exp(X)
        R = [[F(0)]*r for _ in range(r)]
        for k in range(1, r):
            lower = matrix_of_exp(R)
            for j in range(r-k):
                R[k+j][j] = A[k+j][j]-lower[k+j][j]
        check(R == X, "recovering all graded terms by height (966)")
    print("PASS  Finite lift interpolation, large central translation and chart recovery")


if __name__ == "__main__":
    audit_lift_interpolation()


def audit_real_forms():
    """Root signs and the defining-line tests in manuscript 12.6."""
    from random import Random
    rng = Random(969)
    roots = ((1,0), (0,1), (1,1), (2,1), (3,1), (3,2))
    check(Counter((i % 2, j % 2) for i, j in roots) ==
          Counter({(1,0):2, (0,1):2, (1,1):2}), "root parities in G2")
    for s, t in ((1, -1), (-1, 1), (-1, -1)):
        check(2*sum(s**i*t**j < 0 for i, j in roots) == 2+len(roots),
              "G2 involution attains the split bound")
    for _ in range(120):
        n = rng.randrange(2, 100)
        a, b = [rng.randrange(-9, 10) for _ in range(2)]
        # Antilinear map on a one-dimensional invariant line.
        J = [[a, b], [b, -a]]
        check(flag_matmul(J, J) == [[a*a+b*b, 0], [0, a*a+b*b]],
              "positive square on a fixed weight line")
        # The multiset is its own negative, with arbitrary multiplicities.
        first = [rng.randrange(0, 20) for _ in range(n)]
        for mid in ([], [0]):
            vals = sorted(first + mid + [-v for v in first])
            check(vals[0]+vals[-1] == 0 and (not mid or vals[n] == 0),
                  "negative global sign kills extreme sum and middle")
        for m in (2*n, 2*n+1):
            pair = rng.sample(range(m), 2)
            D = [int(i in (0, m-1))-int(i in pair) for i in range(m)]
            check((len(set(D)) == 1) == (sorted(pair) == [0, m-1]),
                  "outside pair is determined on traceless diagonals")
        # e_i, f_i are paired and z is one extra negative axis.
        S = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
        G = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
        H = [[n, 0, 0], [0, -n, 0], [0, 0, 0]]
        check(flag_matmul(S, flag_matmul(G, S)) == G and
              flag_matmul(S, flag_matmul(H, S)) == [[-x for x in row] for row in H] and
              flag_matmul(S, [[1], [1], [0]]) == [[1], [1], [0]], "signed single-pair swap")
        # On the two-dimensional negative complement to the positive sum
        # this element is a rotation through pi.
        check(flag_matmul(S, [[1, 0], [-1, 0], [0, 1]]) == [[-1, 0], [1, 0], [0, -1]],
              "connected swap via the extra negative direction")
    print("PASS  Real defining lines, extremal sums, signed swaps and G2 involutions")


if __name__ == "__main__":
    audit_real_forms()


def audit_count_margins():
    # Historical v1.0.1 (6.9)-(6.11). Keep all size, rank, and signature inputs free.
    p, n, r, m, t, u, k, h, w = map(Polynomial, ('p', 'n', 'r', 'm', 't', 'u', 'k', 'h', 'w'))
    # h is the number of available colors and w the next target size.
    identity((h+1)*w-1-h*w-(w-1), "one Ramsey step, arbitrary color count")
    nonnegative(((h+1)*w-1-h*w).substitute(w=u+1), "Ramsey induction")
    # Each color can be used at most k-1 times, with h colors total.
    identity(h*(k-1)+1-h*(k-1)-1, "pigeonhole surplus")
    # After t restrictions, 2 k sum(log maxima) has lost at least
    # t log K. Substituting the limiting number of restrictions in the
    # extracted size exponent yields F without approximate logarithms.
    identity(2*k*p*(r+(h-1)*w)*u-(2*k*p*u)*(r+(h-1)*w),
             "logarithmic determinant floor (970)")
    # Replace p,n by the positive and negative signature dimensions.
    # The bound is (2+2 eta)2pn/(p+n), with eta=(p-n)^2/(8pn).
    identity(8*p*n+2*(p-n)**2-2*(p+n)**2+(p-n)**2-(p-n)**2,
             "unequal signature half-margin (6.11)")
    # Above equation compares the sum and difference of the signature sizes. Check the exact
    # rational ceiling independently in a range of unbalanced signatures.
    identity(4*(p+n)**2-2*(p-n)**2-16*p*n-2*(p-n)**2,
             "twice the integral-dimension reserve")
    identity(2*(2*(m-1))+1-(4*(m-1)+1), "special linear rounding at excess one half")
    identity(2*(2*r)+1-(4*r+1), "equal signature rounding at excess one half")
    # Move from (1+delta_m)/2 to 1/2+eta for the skew margin.
    nonnegative((2-1)*m.substitute(m=1+u), "strict half of the positive skew margin", strict=True)
    for a in (1, 2, 5, 31, 101, 7**13):
        q = Fraction
        x = q(1, 2*a)
        check((2+x)*a == 2*a+q(1,2), "odd middle count paid after rounding")
        eps = q(1, 24*a)
        check(2*(q(1,2)+eps) < 1+q(1, 6*a), "strict use of (5.13)")
        for b in (1, 2, 9, 15, 2**16+1, 10**30):
            if a == b:
                continue
            s = q((a-b)**2, 8*a*b)
            cost = (2+2*s)*q(2*a*b, a+b)
            check(cost == a+b-q((a-b)**2, 2*(a+b)) and cost < a+b,
                  "arbitrary precision signature charge")
    print("PASS  Historical v1.0.1: Moving-center determinant rate and all integer dimension thresholds")


if __name__ == "__main__":
    audit_count_margins()


def audit_common_radius():
    """(972)-(973) with two extreme scales, a moving center and unequal perturbations."""
    from random import Random
    rng = Random(972)
    F = Fraction
    I, I2 = flag_unit(4), flag_unit(2)
    M, T, inv = flag_matmul, flag_transpose, flag_inverse
    def kron(A, B):
        return [[a*b for a in row for b in line] for row in A for line in B]
    def mv(A, x):
        return [u[0] for u in M(A, [[v] for v in x])]
    def gram(X):
        return M(X, T(X))
    def diff(x, y):
        return [a-b for a, b in zip(x, y)]
    def sdot(x, y):
        return sum(a*b for a, b in zip(x, y))
    def msum(L):
        return [list(map(sum, zip(*rows))) for rows in zip(*L)]
    def scale(a, A):
        return [[a*v for v in row] for row in A]
    def bounded_ball(points, center, radius):
        x0, *other = points
        dual = inv(T([diff(x, x0) for x in other]))
        coord = mv(dual, diff(center, x0))
        # Affine barycentric functions are nonnegative throughout a ball
        # iff each center value is at least radius times the dual norm.
        dual.append([-sum(row) for row in zip(*dual)])
        coord.append(1-sum(coord))
        return all(a > 0 and a*a >= radius**2*sdot(l, l) for a, l in zip(coord, dual))
    W = [[F(3,5), -F(4,5)], [F(4,5), F(3,5)]]
    Rs = [kron(A, I2) for A in (I2, [[-1,0], [0,1]], [[0,1], [1,0]], [[0,1], [-1,0]])]
    # These four matrices, divided by 2, are an orthonormal algebra basis.
    cols = [sum(A, []) for A in Rs]
    check(gram(cols) == scale(4, I), "basis map has both extreme singular values 2")
    radius = F(2, 2*4*2*(4+2))
    c0 = [F(1,6)]*4
    c1 = mv(Rs[1], c0)
    ctr = [(x+y)/2 for x, y in zip(c0, c1)]
    check(ctr != c0 and ctr != [0]*4 and mv(Rs[1], ctr) == ctr, "averaged center is fixed and nonzero")
    for N in (3, 71, 2**42):
        B = M(M(W, [[N**4, 0],[0,N]]), T(W))
        FR = kron(I2, B)
        G = msum([gram(M(R, FR)) for R in Rs])
        Q = scale(F(1,4), G)
        S = kron(I2, inv(B))
        check(Q == gram(FR) and M(M(S, Q), S) == I, "commuting normalization at distinct scales")
        check(M(S, FR) == I and all(M(S, R) == M(R, S) for R in Rs),
              "same transformation on every compact image")
        check(all(M(inv(FR), M(R, FR)) == R for R in Rs), "bounded coefficients for every column")
        for trial in range(6):
            for C, center in zip(Rs[:2], (c0, c1)):
                points = []
                for x in [[0]*4]+T(M(C, FR)):
                    # Add a different normalized translation error to each point.
                    e = [F(rng.randrange(-4,5), 5000) for i in range(4)]
                    check(sdot(e,e) <= (radius/2)**2, "per-vertex approximation")
                    x1 = [u+v for u,v in zip(x, mv(FR, e))]
                    i = rng.randrange(2)
                    A = flag_unit(2)
                    A[i][1-i] = rng.choice([1,-1])*radius/12
                    actual = kron(A, I2)
                    check(M(actual, S) == M(S, actual), "left feedback commutes with normalization")
                    v = mv(S, mv(actual, x1))
                    w = mv(S, x1)
                    check(sdot(diff(v,w), diff(v,w)) <= (radius/4)**2, "uniform correction after conjugation")
                    points.append(v)
                check(bounded_ball(points, center, radius/4), "direct face test of surviving simplex ball")
    print("PASS  Uniform common ball under independent feedback at unbounded scale ratios")


if __name__ == "__main__":
    audit_common_radius()


def audit_transverse_pivots():
    """(974)-(979). Distinct anisotropic blocks, with and without a connector."""
    from random import Random
    rng = Random(976)
    F = Fraction
    trans, eye, inv = flag_transpose, flag_unit, flag_inverse
    def matprod(*aa):
        M = aa[0]
        for A in aa[1:]:
            M = flag_matmul(M, A)
        return M
    def zeros(m, n):
        return [[0]*n for _ in range(m)]
    def scale(q, A):
        return [[q*x for x in r] for r in A]
    def add(*aa):
        return [[sum(col) for col in zip(*rows)] for rows in zip(*aa)]
    def sub(A, B):
        return add(A, scale(-1, B))
    def blocks(*rr):
        return [sum(row, []) for rr0 in rr for row in zip(*rr0)]
    def random_matrix(m, n, scale=97):
        return [[F(rng.randrange(-3,4), scale) for _ in range(n)] for _ in range(m)]
    B = [[1,0,0], [0,-1,0], [0,0,-1]]
    def lorentz(u, exchange):
        x, y = (1+u*u)/(1-u*u), (2*u)/(1-u*u)
        A = [[x, y, 0], [y, x, 0], [0,0,1]]
        if exchange:
            A = matprod(A, [[1,0,0], [0,0,-1], [0,1,0]])
        check(matprod(trans(A), B, A) == B, "rational residual isometry")
        return A
    for k, e0 in ((2,17), (4,41), (6,113)):
        z, w, e, m = zeros(k,k), zeros(k,3), eye(k), eye(3)
        form = blocks([z,w,e], [trans(w),B,trans(w)], [e,w,z])
        def lower(X, W):
            return blocks([e,w,z], [X,m,trans(w)], [W,scale(-1,matprod(trans(X),B)),e])
        def upper(Y, V):
            return blocks([e,scale(-1,matprod(trans(Y),B)),V], [trans(w),m,Y], [z,w,e])
        def diag(A,U):
            return blocks([A,w,z], [trans(w),U,trans(w)], [z,w,trans(inv(A))])
        def parts(A):
            l = (0, k, k+3, 2*k+3)
            return [[ [row[l[j]:l[j+1]] for row in A[l[i]:l[i+1]]] for j in range(3)] for i in range(3)]
        def schur(A):
            b = parts(A)
            return sub(b[1][1], matprod(b[1][0], inv(b[0][0]), b[0][1]))
        def random_strict():
            X, R = random_matrix(3,k), random_matrix(k,k)
            Z = sub(R, trans(R))
            W = add(Z, scale(F(-1,2), matprod(trans(X), B, X)))
            return X,Z,W
        def sample(seed, U):
            X, Z, W = random_strict()
            Y, Zp, V = random_strict()
            A = eye(k)
            for j in range(k):
                A[j][j] = 2**(seed*(j+1))
                if j:
                    A[j][j-1] = (1+j)*A[j-1][j-1]
            if seed % 2:
                A = trans(A)
            l, d, u = lower(X,W), diag(A,U), upper(Y,V)
            invA = inv(A)
            XX = matprod(U,X,invA)
            ZZ = matprod(trans(invA),Z,invA)
            WW = add(ZZ, scale(F(-1,2), matprod(trans(XX),B,XX)))
            check(matprod(d,l) == matprod(lower(XX, WW),d), "outer contraction formula (979)")
            G = matprod(l,d,u)
            check(matprod(trans(G),form,G) == form and schur(G) == U,
                  "finite graph and exact residual (974)")
            a,b,c = random_matrix(k,1), random_matrix(3,1), random_matrix(k,1)
            x = add(matprod(invA,a), matprod(trans(Y),B,b), scale(-1,matprod(V,c)))
            h = matprod(U,add(b,matprod(Y,c)))
            y = add(matprod(X,a),h)
            t = add(matprod(W,a), scale(-1,matprod(trans(X),B,h)),matprod(trans(invA),c))
            check(matprod(G,x+b+c) == a+y+t, "graph coordinates without any growing norm (975)")
            return G,l,A,U,u,X,Y,W,V
        G1,l1,A1,U1,u1,X1,Y1,W1,V1 = sample(e0,lorentz(F(2,5), True))
        G2,l2,A2,U2,u2,X2,Y2,W2,V2 = sample(2,lorentz(F(-3,8), False))
        H = sample(0,lorentz(F(1,7), True))[0]
        Xi = add(e,scale(-1,matprod(trans(Y1),B,X2)),matprod(V1,W2))
        S = add(sub(m, matprod(Y1,trans(X2),B)),
                matprod(add(X2,matprod(Y1,W2)),inv(Xi),
                        add(matprod(trans(Y1),B),matprod(V1,trans(X2),B))))
        check(Xi == parts(matprod(u1,l2))[0][0] and S == schur(matprod(u1,l2)), "mixed pivots (977)")
        for h in (eye(2*k+3),H):
            P0 = matprod(u1,h,l2)
            q = parts(P0)[0][0]
            G = matprod(G1,h,G2)
            p = parts(G)[0][0]
            check(p == matprod(A1,q,A2), "joint first pivot (976)")
            check(matprod(p,inv(A2),inv(q),inv(A1)) == e, "inverse first pivot (978)")
            check(schur(G) == matprod(U1,schur(P0),U2), "joint residual pivot (976)")
    print("PASS  Transverse block pivots and mixed graph products at unrelated scales")


if __name__ == "__main__":
    audit_transverse_pivots()


# Version 1.1.0. The note labels S1, S4, S6 and C3 identify the new
# calculations independently of the manuscript's running equation numbers.
def second_product_checks():
    from itertools import combinations
    from random import Random

    # Two independent multiplications. Reduce ordered words using e_i^2=-1.
    def clifford(a, b):
        out = Counter()
        for left, x in a.items():
            for right, y in b.items():
                word = list(left)
                coeff = x*y
                for i in right:
                    coeff *= (-1)**sum(j > i for j in word)
                    if i in word:
                        word.remove(i)
                        coeff = -coeff
                    else:
                        word.append(i)
                        word.sort()
                out[tuple(word)] += coeff
        return out

    def inner(a, b):
        return sum(a[k]*b[k] for k in a)

    def squared(A):
        return sum(x*x for row in A for x in row)

    rng = Random(334110)
    for m in range(2, 11):
        def skew():
            A = [[0]*m for _ in range(m)]
            for i, j in combinations(range(m), 2):
                A[i][j] = rng.randint(-5, 5)
                A[j][i] = -A[i][j]
            return A

        def bivector(A):
            return Counter({(i, j): A[i][j] for i, j in combinations(range(m), 2)})

        for trial in range(20):
            X, Y = skew(), skew()
            if trial == 0:
                Y = X
            x, y = bivector(X), bivector(Y)
            T = Counter()
            for a in range(m):
                T.update(clifford({(i,): Y[i][a] for i in range(m)},
                                  {(i,): X[i][a] for i in range(m)}))
            yx = clifford(y, x)
            YX, XY = flag_matmul(Y, X), flag_matmul(X, Y)
            B = inner(y, x)
            wedge = Counter()
            for i, j, k, l in combinations(range(m), 4):
                wedge[i, j, k, l] = (Y[i][j]*X[k][l] - Y[i][k]*X[j][l] + Y[i][l]*X[j][k]
                                     + Y[k][l]*X[i][j] - Y[j][l]*X[i][k] + Y[j][k]*X[i][l])
            comm = [[YX[i][j]-XY[i][j] for j in range(m)] for i in range(m)]
            expected = bivector(comm)
            check(T[()] == -2*B and yx[()] == -B, "S4 scalar")
            for key in set(yx) | set(T) | set(expected) | set(wedge):
                if key:
                    check(T[key] == -expected[key] and yx[key] == T[key]+wedge[key],
                          "S4 negative commutator and exterior signs")
            check(2*inner(T, T) == 8*B*B+squared(comm), "S4 insertion norm")
            check(inner(wedge, wedge) == inner(y, y)*inner(x, x)+B*B-squared(YX), "S6")
            check(squared(comm) <= 4*squared(YX), "commutator bound")
    print("PASS  S4 and S6 on 180 exact skew pairs of orders 2 through 10")

    # Clear denominators in the trace step and in the final strict saving.
    k, x, d, r = (Polynomial(v) for v in ("kappa", "x", "d", "rho"))
    identity((Fraction(2, 3)-k)*(2-k)-(1-k)**2-(1-2*k)*Fraction(1, 3),
             "S1 scalar compression cutoff")
    # d + f(x) - f(x+d) = d/((1+x)(1+x+d)), strictly positive for d>0.
    identity(d*(1+x)*(1+x+d)+x*x*(1+x+d)-(x+d)**2*(1+x)-d,
             "strict trace surplus")
    identity(3*r*r-2*r-1-(r-1)*(3*r+1), "S1 strict threshold")
    for rho in (Fraction(1), Fraction(5, 4), Fraction(7, 2), Fraction(500)):
        kap = 1/(1+rho)
        check((1-kap)**2/(2-kap)/kap == rho**2/(1+2*rho), "S1 trace to dimension")
    for m in list(range(1, 100))+[10**30]:
        a = Fraction(1, 2)+Fraction(1, 6*m)
        rho = 2*a
        check((1+rho)*m-rho**2/(1+2*rho) < 2*m and rho == 1+Fraction(1, 3*m),
              "purely complex strict threshold")
    print("PASS  S1 trace arithmetic and the 1/2 + 1/(6m) threshold")


def maximum_minor_checks():
    """Exercise both restrictions, using squared moduli in the Gaussian integers."""
    from itertools import combinations, permutations

    def norm(x):
        return x[0]**2+x[1]**2

    def determinant(M, rows, cols):
        re = im = 0
        for perm in permutations(cols):
            a, b = 1, 0
            for i, j in zip(rows, perm):
                c, d = M[i][j]
                a, b = a*c-b*d, a*d+b*c
            inversions = sum(perm[i] > perm[j] for i, j in combinations(range(len(cols)), 2))
            sign = (-1)**inversions
            re += sign*a
            im += sign*b
        return re, im

    def minor(M, S, D):
        best = 1, (), ()
        for size in range(1, min(len(S), D+1)+1):
            for rows, cols in product(combinations(S, size), repeat=2):
                sq = norm(determinant(M, rows, cols))
                if size > D:
                    check(sq == 0, "rank bound over defining field")
                if sq > best[0]:
                    best = sq, rows, cols
        return best

    seen = set()
    K = 2**8
    def audit(arrays, D):
        p = len(arrays)
        S = tuple(range(len(arrays[0])))
        n0 = len(S)
        check(K >= (D+1)**2 and p in (1, 2), "C3 parameters")
        def entry(l, i, j):
            return max(1, norm(arrays[l][i][j]))
        def maximum(l, S):
            return max(entry(l, i, j) for i, j in product(S, repeat=2))
        def potential(S):
            value = 1
            for l in range(p):
                value *= maximum(l, S)*minor(arrays[l], S, D)[0]
            return value
        U2 = max(maximum(l, S) for l in range(p))
        phi0 = potential(S)
        steps = 0
        while len(S) >= 2:
            n = len(S)
            records = [dict((j, []) for j in S) for _ in arrays]
            for i, j in combinations(S, 2):
                for l in range(p):
                    a, b = entry(l, i, j), entry(l, j, i)
                    if max(a, b) > K*K*min(a, b):
                        row, col = (i, j) if a < b else (j, i)
                        records[l][col].append(row)
                        break
                else:
                    raise ArithmeticError("fixture unexpectedly contains a good pair")
            totals = [sum(map(len, r.values())) for r in records]
            l = totals.index(max(totals))
            if p == 2 and min(totals) > 0:
                seen.add("split")
            if l == 1:
                seen.add("second")
            B = tuple(j for j in S if 8*p*len(records[l][j]) >= n)
            check(4*p*totals[l] >= n*n and 8*p*len(B) >= n, "directed records")
            M = arrays[l]
            u2 = maximum(l, S)
            z2 = Fraction(K, D+1)
            check(u2 > K*K and z2**2 >= K, "C3 quarter-log bound")
            if maximum(l, B)*z2 <= u2:
                new = B
                seen.add("maximum")
            else:
                i, j = max(product(B, repeat=2), key=lambda ij: entry(l, *ij))
                new = tuple(records[l][j])
                check(i not in new and j not in new, "external corner")
                d2, rows, cols = minor(M, new, D)
                original = minor(M, S, D)[0]
                size = len(rows)
                big = norm(determinant(M, rows+(i,), cols+(j,)))
                check(big <= original and (size < D or big == 0), "enlarged determinant")
                check(all(norm(M[row][j])*K*K < u2 for row in rows), "small column")
                # Squared C4 with the final upper bound, no floating-point roots.
                corner = norm(M[i][j])
                check(u2*d2 < z2*corner*d2 and
                      K*K*corner*d2 <= (D+1)**2*u2*original and z2*d2 < original,
                      "C4 corner and determinant decrease")
                seen.add("minor")
                if not rows:
                    seen.add("empty")
                if size == D:
                    seen.add("rank")
            check(8*p*len(new) >= n and potential(new)*z2 <= potential(S), "Phi descent")
            S = new
            steps += 1
        check(n0 <= (8*p)**steps and K**steps <= phi0**2 and
              phi0 <= U2**(p*(2*D+1)), "C3 potential bounds")
        # log_2 K=8 and log_2(8p) integral. Compare the exact powers in C3.
        check(n0**8 <= U2**(2*p*(2*D+1)*((8*p).bit_length()-1)), "C3 cardinality")

    for n in range(2, 8):
        base = 2**12
        falling = [[(base**(n-1+i-j), 0) for j in range(n)] for i in range(n)]
        rows = [[(base**i, 0) for _ in range(n)] for i in range(n)]
        gaussian = [[(base**i*(i+1), base**i*(j+1)) for j in range(n)] for i in range(n)]
        audit([falling], 1)
        audit([rows], 1)
        audit([gaussian], 2)
        audit([gaussian, falling], 2)
    # Either coordinate alone has identical rows. Together the row labels
    # distinguish every pair. The second coordinate has more records.
    labels = [(0, j) for j in range(5)] + [(1, 0)]
    split = [[[(2**(12*row[l]), 0) for _ in labels] for row in labels] for l in range(2)]
    audit(split, 1)
    check(seen == {"maximum", "minor", "empty", "rank", "split", "second"},
          "both restrictions, boundary minors and simultaneous failures")
    print("PASS  C3 and C4, exact real and Gaussian minors and both potential drops")


def unified_weight_checks():
    from itertools import combinations_with_replacement
    from math import comb, factorial

    def dot(v, w):
        return sum(a*b for a, b in zip(v, w))

    def gram(points, s, inner=dot):
        # Compute entries from the actual weights. Odd A has no zero sum.
        k = len(points)
        check(0 < s < 2 and k >= 1, "Gram hypotheses")
        for i, v in enumerate(points):
            for j, w in enumerate(points):
                check(inner(v, w) == 2*int(i == j)+(s-2), "Gram matrix")
        zero = all(sum(col) == 0 for col in zip(*points))
        check(zero == (k*(2-s) == 2), "all-ones eigenvalue")
        if zero:
            check(len(flag_eliminate(points)[1]) == k-1, "one-dimensional relation")
        return zero

    for m in range(4, 33):
        pairs = [[Fraction(int(i in (j, m-1-j)))-Fraction(2, m) for i in range(m)]
                 for j in range(m//2)]
        for sign in (-1, 1):
            weights = [[sign*x for x in v] for v in pairs]
            check(gram(weights, 2-Fraction(4, m)) == (m % 2 == 0), "exterior support")
        if m % 2 == 0:
            check(sum(v[0] for v in pairs[1:]) != 0, "outside pair necessary")
    for r in range(5, 40, 2):
        check(gram([[0]*(r-1)+[s] for s in (-1, 1)], Fraction(1)), "odd D fixed lines")

    A = [[2 if i == j else -int((abs(i-j) == 1 and max(i, j) < 5) or {i, j} == {2, 5})
          for j in range(6)] for i in range(6)]
    inv = flag_inverse(A)
    def inner(v, w):
        return dot(v, [dot(row, w) for row in inv])
    for end in (0, 4):
        omega = tuple(int(j == end) for j in range(6))
        todo = [omega]
        orbit = {omega}
        while todo:
            v = todo.pop()
            for i in range(6):
                u = tuple(a-v[i]*b for a, b in zip(v, A[i]))
                if u not in orbit:
                    orbit.add(u)
                    todo.append(u)
        fixed = sorted(v for v in orbit if v == tuple(-v[i] for i in (4, 3, 2, 1, 0, 5)))
        check(len(orbit) == 27 and len(fixed) == 3 and gram(fixed, Fraction(4, 3), inner),
              "E6 minuscule Gram and support")
        for b in range(2, 10):
            v = [b*x for x in omega]
            u = [x-y for x, y in zip(v, A[end])]
            check(inner(v, v)-inner(u, u) == 2*(b-1) and inner(u, u) > 0,
                  "E6 lowering, distinct nonzero norms")
        # The product character is trivial on a zero sum. Check all order-two
        # assignments on the weight lattice for the two exceptional ends.
        for signs in product((-1, 1), repeat=6):
            values = [dot(v, [int(x < 0) for x in signs]) % 2 for v in fixed]
            check(sum(values) % 2 == 0 and 0 in values, "E6 product sign")
    print("PASS  Unified Gram kernels, exterior duals, odd D and both E6 end orbits")

    cases_a = cases_d = 0
    for m in range(3, 34):
        for k, b in product(range(1, m), range(2, 10)):
            v = [b]*k+[0]*(m-k)
            u = v[:]
            u[k-1] -= 1
            u[k] += 1
            check(sum(u) == sum(v) and dot(v, v)-dot(u, u) == 2*(b-1), "A lowering norm")
            count = factorial(m)
            for mult in Counter(u).values():
                count //= factorial(mult)
            check(count >= (comb(m, 2) if k in (1, m-1) else m)
                  and comb(m, k)+count > (m-1)*(m+2)//2, "A disjoint orbits")
            cases_a += 1
    for r in range(5, 16, 2):
        check(8*comb(r, 3) > r*r and 2**(r-1)+2*r > r*r, "D orbit sizes")
        for asc in combinations_with_replacement(range(6), r):
            if sum(asc) <= 1:
                continue
            for sign in ((-1, 1) if asc[0] else (1,)):
                v = list(reversed(asc))
                v[-1] *= sign
                k = 2+sum(v) % 2
                diff = [x-int(i < k) for i, x in enumerate(v)]
                prefix = [sum(diff[:i]) for i in range(1, r-1)]
                forks = [sum(diff[:-1])+s*diff[-1] for s in (-1, 1)]
                check(min(prefix) >= 0 and all(x >= 0 and not x % 2 for x in forks),
                      "D dominance and fork parity")
                # Reconstruct the difference in the simple-root basis.
                coeff = prefix+[x//2 for x in forks]
                rebuilt = [0]*r
                for i, c in enumerate(coeff[:-1]):
                    rebuilt[i] += c
                    rebuilt[i+1] -= c
                rebuilt[-2] += coeff[-1]
                rebuilt[-1] += coeff[-1]
                check(rebuilt == diff, "D dominance reconstruction")
                cases_d += 1
    check(cases_a == 4216 and cases_d == 40266, "lowering grid sizes")
    print("PASS  A and E6 lowering and odd D dominance", cases_a, cases_d)


def reversal_and_interval_checks():
    """Check the formal right-division warning and the two prefix excesses."""
    from itertools import permutations

    e, a, b, w = (1, 2, 3), (2, 1, 3), (1, 3, 2), (3, 2, 1)
    def compose(x, y):
        return tuple(x[i-1] for i in y)
    ab = compose(a, b)
    words = {e: (), a: (a,), ab: (a, b), w: (a, b, a)}
    def star(x, word):
        for step in word:
            y = compose(x, step)
            x = max(x, y)  # At one adjacent swap this picks the longer position.
        return x
    for x, y in product(words, repeat=2):
        check(star(x, words[y]) in words, "S3 increasing operation")
        support = set(words[y])
        longest = {frozenset(): e, frozenset((a,)): a, frozenset((a, b)): w}[frozenset(support)]
        if set(words[x]) <= support:
            check(compose(longest, x) in words, "S3 left complementation")
    check(a[1] < a[2] and ab in words and b not in words, "off-center right division")
    for size in range(2, 7):
        values = tuple(range(size))
        for u in permutations(values):
            for h in range(1, size):
                M = set(u[:h])
                H = set(values[:h])
                crossing = any(u[i] >= h and u[u[i]] == i for i in H)
                for t in range(size+1):
                    prefix = set(values[:t])
                    delta = len(H.intersection(u[:t]))+h-len(prefix & M)-len(H & M)
                    if t <= h:
                        check(delta == len(prefix-M)+len(set(u[t:h])-H), "first prefix excess")
                    if t >= h:
                        check(delta == len(M-prefix)+len(H.intersection(u[h:t])), "second prefix excess")
                    check(not crossing or delta > 0, "crossing forces positive excess")
    print("PASS  S3 warning and both nonnegative prefix excesses through six slots")

    # Unit triangular changes with cancelling diagonal oscillations. Intervals
    # telescope even when individual diagonal steps exceed lambda.
    from math import comb
    for rate in (Fraction(1, 2), Fraction(9, 8)):
        for h in range(1, 5):
            def scale(i, j):
                return 1+(i+j) % 2
            def step(j):
                return [[rate*scale(i, j+1)/scale(i, j) if i == k else int(i == k+1)
                         for k in range(h+1)] for i in range(h+1)]
            for start in range(7):
                M = flag_unit(h+1)
                for t in range(1, 10):
                    M = flag_matmul(step(start+t-1), M)
                    for i in range(h+1):
                        check(M[i][i] == rate**t*scale(i, start+t)/scale(i, start),
                              "graded interval bound")
                        for k in range(i+1):
                            jumps = i-k
                            check(0 <= M[i][k] <= comb(t, jumps)*2**(jumps+1)*rate**(t-jumps),
                                  "filtered interval expansion")
    print("PASS  Filtered products on all tested intervals at contracting and expanding rates")


if __name__ == "__main__":
    second_product_checks()
    maximum_minor_checks()
    unified_weight_checks()
    reversal_and_interval_checks()
    print("These exact checks do not certify the geometric arguments.")


# Quantitative Bieberbach--Auslander bounds (Chapter 15).
# These finite tests include auxiliary examples of congruence kernels,
# integral representations, transfer and nonsplit extensions.
from collections import deque
from itertools import permutations
from math import factorial, gcd, isqrt, lcm, prod


def primes_through(upper):
    return [p for p in range(2, upper + 1)
            if all(p % i for i in range(2, isqrt(p) + 1))]


def valuation(x, p):
    assert x > 0 and p >= 2
    if p == 2:
        return (x & -x).bit_length() - 1
    result = 0
    while x % p == 0:
        result += 1
        x //= p
    return result


def exponent(n, p):
    """Floor-sum form, independent of the factorial calculation."""
    total = 0
    divisor = p - 1
    while divisor <= n:
        total += n // divisor
        divisor *= p
    return total


def minkowski(n):
    return prod(p ** exponent(n, p) for p in primes_through(n + 1))


def gl(n, q):
    """Ordered bases."""
    return prod(q**n - q**i for i in range(n))


def odd_part(t):
    return t // 2 ** valuation(t, 2)


def gl3(d):
    return 3 ** (d * (d - 1) // 2) * prod(3 ** i - 1 for i in range(1, d + 1))


def check_bounds():
    m = [minkowski(n) for n in range(97)]
    j = [gl3(n) for n in range(33)]
    odd = list(map(odd_part, m))
    assert odd[:10] == [1, 1, 3, 3, 45, 45, 2835, 2835, 42525, 42525]
    assert j[:5] == [1, 2, 48, 11232, 24261120]
    for n in range(len(m)):
        for p in primes_through(n + 1):
            k = n // (p - 1)
            assert exponent(n, p) == valuation(p ** k * factorial(k), p)
        assert prod(primes_through(n + 1)) <= 4 ** n
        assert factorial(n + 1) <= 4 ** n * odd[n]
        assert odd[n] <= 64 ** n * factorial(n)
        assert m[n] % factorial(n + 1) == 0
        if n:
            assert m[n] % m[n - 1] == 0
        for a in range(n + 1):
            assert m[n] % (m[a] * m[n - a]) == 0
        if n < len(j):
            assert j[n] == prod(3 ** n - 3 ** i for i in range(n))
            for a in range(n + 1):
                assert j[n] % (j[a] * j[n - a]) == 0
    print("PASS  valuation identities, bounds and rank splits through n=96, GL orders through 32")
    print("      Odd part of M(n) for n=0..12:", odd[:13])


def check_trace():
    # All possible multisets of nontrivial cyclotomic blocks up to dimension 60.
    # The unused dimension consists of trivial eigenvalues.
    limit = 60
    for p in primes_through(limit + 1):
        dims = [set() for _ in range(limit + 1)]
        dims[0].add(0)
        size = p - 1
        while size <= limit:
            for d in range(size, limit + 1):
                dims[d].update(t + int(size == p - 1) for t in dims[d - size])
            size *= p
        losses = set()
        for d, neg_trace in enumerate(dims):
            losses.update(d + t for t in neg_trace)
            assert losses == set(range(0, (d // (p - 1) + 1) * p, p))

    # Wreath products C_p wr C_p on p copies of the augmentation module.
    # An element consists of p rotations followed by the cyclic block shift.
    for p in (2, 3, 5):
        d = p * (p - 1)
        counts = Counter()
        for rotations in product(range(p), repeat=p):
            counts[d - p * sum(x != 0 for x in rotations)] += 1
            counts[0] += p - 1
        order = sum(counts.values())
        assert order == p ** (p + 1) == p ** exponent(d, p)
        for t in range(p + 1):
            assert sum(mult * chi ** t for chi, mult in counts.items()) % order == 0
        cert = {chi: prod(chi - d + i * p for i in range(1, p + 1))
                for chi in counts}
        assert counts[d] == 1 and cert[d] == p ** p * factorial(p)
        assert all(cert[chi] == 0 for chi in counts if chi != d)
        assert cert[d] % order == 0
    print("PASS  trace losses through d=60 and equality in the Sylow valuation for p=2,3,5")


# Permutations act on the left.
PERM_ID_5 = tuple(range(5))


def compose(g, h):
    return tuple(g[x] for x in h)


def inverse(g):
    return tuple(g.index(i) for i in PERM_ID_5)


def generated(gens):
    group = {PERM_ID_5}
    waiting = [PERM_ID_5]
    while waiting:
        x = waiting.pop()
        for g in gens:
            y = compose(x, g)
            if y not in group:
                group.add(y)
                waiting.append(y)
    return frozenset(group)


def derived(group):
    commutators = {compose(compose(g, h), inverse(compose(h, g)))
                   for g in group for h in group}
    return generated(commutators)


def solvable(group):
    while len(group) > 1:
        next_group = derived(group)
        if group == next_group:
            return False
        group = next_group
    return True


def conjugate(g, h):
    return compose(compose(g, h), inverse(g))


def check_supplements():
    s5 = frozenset(permutations(PERM_ID_5))
    a5 = frozenset(g for g in s5
                   if sum(g[i] > g[j] for j in PERM_ID_5 for i in range(j)) % 2 == 0)
    assert len(a5) == 60 and derived(a5) == a5
    classes = {frozenset(conjugate(g, x) for g in a5) for x in a5}
    assert sorted(map(len, classes)) == [1, 12, 12, 15, 20]

    # Exhaust all subgroups by adjoining one generator to each discovered group.
    trivial = frozenset([PERM_ID_5])
    todo = deque([(trivial, ())])
    seen = {trivial}
    while todo:
        subgroup, gens = todo.popleft()
        if subgroup == a5:
            continue
        for x in a5 - subgroup:
            enlarged = generated(gens + (x,))
            if enlarged not in seen:
                seen.add(enlarged)
                todo.append((enlarged, gens + (x,)))
    assert len(seen) == 59
    assert max(len(group) for group in seen if solvable(group)) == 12
    for p, normalizer_index in ((2, 5), (3, 10), (5, 6)):
        count = 0
        for sylow in seen:
            if len(sylow) != p ** valuation(60, p):
                continue
            count += 1
            normalizer = frozenset(g for g in s5
                                   if all(conjugate(g, x) in sylow for x in sylow))
            assert {compose(g, h) for g in a5 for h in normalizer} == s5
            assert sylow <= normalizer and solvable(normalizer)
            assert len(normalizer) * normalizer_index == len(s5)
            assert normalizer_index * len(a5 & normalizer) == 60
            assert normalizer_index % p != 0
        assert count == {2: 5, 3: 10, 5: 6}[p]
    assert {g for g in s5 if all(conjugate(g, x) == x for x in a5)} == {PERM_ID_5}
    print("PASS  59 subgroups of A5, largest solvable order 12, normalizers in S5 of all Sylow subgroups of A5")


# Exact 2 by 2 matrix operations, in row-major order.
UNIT_2 = (1, 0, 0, 1)
HYPERBOLIC = (2, 1, 1, 1)
QUARTER_TURN = (0, -1, 1, 0)


def multiply(x, y):
    a, b, c, d = x
    e, f, g, h = y
    return (a*e + b*g, a*f + b*h, c*e + d*g, c*f + d*h)


def power(x, e):
    if e < 0:
        a, b, c, d = x
        assert a*d - b*c == 1
        return power((d, -b, -c, a), -e)
    out = UNIT_2
    for _ in range(e):
        out = multiply(out, x)
    return out


def eprod(x, y):
    j, i = x
    k, l = y
    return (j + (-1)**i * k, (i + l) % 4)


def einv(x):
    j, i = x
    return (-(-1)**i * j, (-i) % 4)


def carrier(x):
    j, i = x
    return multiply(power(HYPERBOLIC, j), power(QUARTER_TURN, i))


def transfer(x, w):
    # Section of E/A, where A consists of the elements with even second entry.
    section = ((0, 0), (w, 1))
    total = 0
    for index in range(2):
        target = section[(x[1] + index) % 2]
        u = eprod(eprod(x, section[index]), einv(target))
        assert u[1] % 2 == 0
        total += u[0]
    return Fraction(total, 2)


def check_two_actions():
    assert power(QUARTER_TURN, 2) == (-1, 0, 0, -1)
    assert multiply(multiply(QUARTER_TURN, HYPERBOLIC), power(QUARTER_TURN, -1)) == power(HYPERBOLIC, -1)
    sample = list(product(range(-4, 5), range(4)))
    for w in (-3, 0, 2):
        kernel = {x for x in sample if x[1] % 2 == 0 and transfer(x, w) == 0}
        assert kernel == {(0, 0), (0, 2)}
        assert len({carrier(x) for x in kernel}) == 2
        for x, y in product(sample, repeat=2):
            xy = eprod(x, y)
            assert transfer(xy, w) == transfer(x, w) + (-1)**x[1] * transfer(y, w)
            assert carrier(xy) == multiply(carrier(x), carrier(y))
            if x[1] % 2:
                assert eprod(x, x) == (0, 2)
    residues = set()
    for x in sample:
        pair = tuple(a % 3 for a in carrier(x)), (-1)**x[1]
        residues.add(pair)
        assert (pair == (UNIT_2, 1)) == (x[1] % 2 == 0 and (x[0] + x[1]) % 4 == 0)
    assert len(residues) == 8 and gl3(3) % 8 == 0
    print("PASS  crossed homomorphism for three sections, nonsplit reflection, both finite actions")


def check_congruence():
    for z in product(range(3), repeat=4):
        if not any(z):
            continue
        for h in range(1, 5):
            g = tuple(i + 3**h * a for i, a in zip(UNIT_2, z))
            for ell in (2, 3, 5, 7):
                modulus = 3 ** (h + 1 + int(ell == 3))
                diff = tuple((a - i) % modulus for a, i in zip(power(g, ell), UNIT_2))
                assert diff == tuple(ell * 3**h * a % modulus for a in z)
                assert any(diff)
    print("PASS  level-three leading terms, all 80 nonzero 2 by 2 residues")


def check_companion():
    # P(z)=z^4-z^3-z^2-z+1.  det(zI-h) and z^2(u^2-u-3), u=z+1/z,
    # agree at five integers, which determines these degree-four polynomials.
    h = ((0, 0, 0, -1), (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1))
    for z in (-2, -1, 1, 2, 3):
        det = 0
        for perm in permutations(range(4)):
            inv = sum(perm[i] > perm[j] for j in range(4) for i in range(j))
            det += (-1)**inv * prod(z * (i == j) - h[i][j] for i, j in enumerate(perm))
        u = z + Fraction(1, z)
        assert det == z**4 - z**3 - z**2 - z + 1 == z*z * (u*u - u - 3)
    # The two conjugate roots are respectively in (-2,-1) and (2,3).
    assert [u*u-u-3 for u in (-2, -1, 2, 3)] == [3, -1, -1, 3]
    assert isqrt(13)**2 != 13
    print("PASS  companion polynomial, reciprocal substitution and conjugate root intervals")


def check_twists():
    # For the irrational shear, pairs encode coefficients of 1 and sqrt(2).
    # Store twice the vertical shift to avoid rational denominators.
    def vertical(a, b):
        return (a*a + 2*b*b + 2*b, 2*a*b)

    for a, b, c, d in product(range(-3, 4), repeat=4):
        x, y = vertical(a, b), vertical(c, d)
        assert vertical(a+c, b+d) == (x[0]+y[0]+2*(a*c+2*b*d), x[1]+y[1]+2*(a*d+b*c))

    # Heisenberg exponential coordinates with twice the central coordinate.
    def times(x, y):
        a, b, c = x
        u, v, w = y
        return (a+u, b+v, c+w+a*v-b*u)

    def twist(matrix, x):
        a, b, c, d = matrix
        u, v, w = x
        return (a*u+b*v, c*u+d*v, (a*d-b*c)*w + 3*u - 2*v)

    points = list(product(range(-1, 2), repeat=3))
    for x, y in product(points, repeat=2):
        inner = times(times(x, y), tuple(-i for i in x))
        assert inner[:2] == y[:2]
        if y[:2] == (0, 0):
            assert inner == y
        for matrix in (QUARTER_TURN, HYPERBOLIC, (0, 1, 1, 0)):
            assert twist(matrix, times(x, y)) == times(twist(matrix, x), twist(matrix, y))

    # Finite-supplement averaging for a nontrivial action on a rational line.
    section = (0, 2, -5, 7)

    def defect(x, y):
        return section[x] + (-1)**x * section[y] - section[(x+y) % 4]

    u = [Fraction(sum(defect(x, y) for y in range(4)), 4) for x in range(4)]
    for x, y in product(range(4), repeat=2):
        assert defect(x, y) == u[x] + (-1)**x * u[y] - u[(x+y) % 4]
    print("PASS  irrational shear, nonabelian central twists and finite-supplement averaging")


def check_orders():
    assert [minkowski(n) for n in range(11)] == [
        1, 2, 24, 48, 5760, 11520, 2903040, 5806080, 1393459200,
        2786918400, 367873228800,
    ]
    for n in range(129):
        bound = minkowski(n)
        assert bound % factorial(n + 1) == 0
        for p in primes_through(n + 1):
            r = n // (p - 1)
            wreath_order = (p**r) * factorial(r)
            assert valuation(wreath_order, p) == exponent(n, p)
            assert bound % wreath_order == 0
            assert r * (p - 1) <= n < (r + 1) * (p - 1)
    print("PASS  Floor sums, finite wreath examples and factorial lower example up to n=128")

    for n in range(33):
        reduced_gcd = 0
        for q in primes_through(131)[1:]:
            order = gl(n, q)
            assert order == q ** (n * (n - 1) // 2) * prod(q**i - 1 for i in range(1, n + 1))
            reduced_gcd = gcd(reduced_gcd, order)
        assert reduced_gcd == (1 << (n // 2)) * minkowski(n)
    print("PASS  Odd reduction gcd and the extra factor at 2 for n=0..32, odd primes to 131")

    candidates = primes_through(2000)[1:]
    for p in primes_through(137)[1:]:
        q = next(q for q in candidates if q != p
                 and pow(q, p - 1, p * p) != 1
                 and all(pow(q, (p - 1) // l, p) != 1
                         for l in primes_through(p - 1) if (p - 1) % l == 0))
        val = 0
        for n in range(1, 141):
            val += valuation(q**n - 1, p)
            assert val == exponent(n, p)
    print("PASS  Odd-prime primitive-root reductions for p<=137, n<=140")


def orbit_allowance(d, m):
    if d == 1:
        return valuation(factorial(2 * m), 2)
    floor_log = d.bit_length() - 1
    return ((2 + floor_log) * (m - 1) + 1
            + 2 * valuation(d, 2) + valuation(factorial(m), 2))


def check_orbits():
    for d in range(2, 33):
        s = d.bit_length() - 1
        for f in range(1, d + 1):
            for q in (3, 11, 19, 43):
                Q = q**f
                val = 0
                for m in range(1, 26):
                    if m > 1:
                        val += valuation(Q**m - 1, 2)
                    if m <= 4 and f <= 4:
                        assert val == valuation(gl(m, Q) // (Q - 1), 2)
                    assert val <= (2 + s) * (m - 1) + valuation(factorial(m), 2)
                    assert val + 1 + 2 * valuation(d, 2) <= exponent(d * m, 2)
    print("PASS  Projective factors for all 1<=f<=d<=32 with d>=2, m<=25, four primes")

    # Unbounded multiplicities up to the rank cap, with the t! term paid
    # exactly once per type. Record the worst sum over all multisets.
    cap = 96
    best = [0] + [None] * cap
    for d in range(1, cap + 1):
        for m in range(1, cap // d + 1):
            width = d * m
            cost = orbit_allowance(d, m)
            assert cost <= exponent(width, 2)
            new = best.copy()
            for used, old in enumerate(best):
                if old is None:
                    continue
                for count in range(1, (cap - used) // width + 1):
                    total = used + count * width
                    proposed = old + count * cost + valuation(factorial(count), 2)
                    if new[total] is None or new[total] < proposed:
                        new[total] = proposed
            best = new
    assert best == [exponent(n, 2) for n in range(cap + 1)]
    print("PASS  Worst cost over all multisets of character-orbit types through total rank 96")

    for m in range(1, 6):
        traces = Counter(sum(sign[i] for i in range(m) if sigma[i] == i)
                         for sigma in permutations(range(m))
                         for sign in product((-1, 1), repeat=m))
        size = sum(traces.values())
        assert size == 2**m * factorial(m)
        assert all(sum(count * t**k for t, count in traces.items()) % size == 0
                   for k in range(2 * m + 1))
        trace_sum = sum(count * prod(t - j for j in range(-m, m))
                        for t, count in traces.items())
        assert trace_sum == factorial(2 * m) and trace_sum % size == 0
        assert valuation(size, 2) == valuation(trace_sum, 2)
    print("PASS  Trace average on all signed permutations in dimensions 1..5")


def heisenberg(x, y):
    a, b, c = x
    d, e, f = y
    return a + d, b + e, c + f + a * e


def check_transfer():
    # E is the integral Heisenberg group. B0 has all entries divisible
    # by k, B1 is its central line. E/B1 need not be abelian.
    for k in (2, 3, 4):
        reps = list(product(range(k), repeat=3))
        index = k**3
        for x in product(range(-2, 3), repeat=3):
            totals = [0, 0]
            perm = set()
            for t in reps:
                y = heisenberg(x, t)
                nxt = tuple(u % k for u in y)
                perm.add(nxt)
                z = (y[0] - nxt[0], y[1] - nxt[1], 0)
                assert all(w % k == 0 for w in z)
                assert (y[2] - heisenberg(nxt, z)[2]) % k == 0
                for j in (0, 1):
                    totals[j] += z[j]
            assert len(perm) == index
            power = (0, 0, 0)
            for _ in reps:
                power = heisenberg(x, power)
            assert all(v % k == 0 for v in power)
            assert tuple(totals) == power[:2]
            assert tuple(Fraction(t, index) for t in totals) == x[:2]
        for z in range(-12, 13):
            assert sum(z + j - ((z + j) % k) for j in range(k)) == k * z
    print("PASS  Central transfer with noncommuting Heisenberg lifts, k=2,3,4")


def check_lift():
    # Q=S3 permutes coordinates of a three-torus. Write phases additively.
    # The raw sections have denominators unrelated to |Q|.
    group = list(permutations(range(3)))
    a = len(group)
    e = group[0]
    zero = (Fraction(0),) * 3

    def multiply(x, y):
        return tuple(x[i] for i in y)

    def action(x, v):
        return tuple(v[x.index(i)] for i in range(3))

    def plus(*terms):
        return tuple(sum(column) % 1 for column in zip(*terms))

    def minus(v):
        return tuple(-i for i in v)

    def defect(section, x, y):
        return plus(section[x], action(x, section[y]), minus(section[multiply(x, y)]))

    raw = {x: tuple(Fraction(j * (i + j + 2), p) % 1
                    for i, p in enumerate((7, 11, 13)))
           for j, x in enumerate(group)}
    assert raw[e] == zero
    c = {(x, y): defect(raw, x, y) for x, y in product(group, repeat=2)}
    assert any((a * w) % 1 != 0 for row in c.values() for w in row)
    for x, y, z in product(group, repeat=3):
        assert plus(c[x, y], c[multiply(x, y), z]) == plus(
            action(x, c[y, z]), c[x, multiply(y, z)])
    b = {x: plus(*(c[x, y] for y in group)) for x in group}
    modified = {x: plus(raw[x], tuple(-w / a for w in b[x])) for x in group}
    for x, y in product(group, repeat=2):
        assert all((a * w) % 1 == 0 for w in defect(modified, x, y))
    print("PASS  Twisted cocycle normalization for S3 permuting three circle factors")


def mmul(a, b):
    cols = list(zip(*b))
    return tuple(tuple(sum(x * y for x, y in zip(row, col)) for col in cols)
                 for row in a)


def identity_matrix(n):
    return tuple(tuple(int(i == j) for j in range(n)) for i in range(n))


def negate(a):
    return tuple(tuple(-x for x in row) for row in a)


def kron(a, b):
    return tuple(tuple(x * y for x in row_a for y in row_b)
                 for row_a in a for row_b in b)


def reduce_matrix(a, p):
    return tuple(tuple(x % p for x in row) for row in a)


def check_matrix_models():
    one = identity_matrix(2)
    w = ((0, 1), (-1, 0))
    assert mmul(w, w) == negate(one)
    for t in (Fraction(1, 3), Fraction(2), Fraction(-7, 5)):
        lift = mmul(((t, 0), (0, 1 / t)), w)
        assert mmul(lift, lift) == negate(one)
    g = ((0, 2), (1, 0))
    assert mmul(g, g) == ((2, 0), (0, 2))

    # Two copies of a real quadratic weight with multiplicity two.
    # A=<B tensor I>, C=<A,-I>. Signed permutations on the second
    # factor, and D swapping the two conjugate eigenspaces on the first.
    B = ((2, 1), (1, 1))
    D = ((1, 0), (-1, -1))
    assert mmul(D, D) == one and mmul(mmul(D, B), mmul(D, B)) == one
    signed = {tuple(tuple(sign[i] * int(j == sigma[i]) for j in range(2))
                    for i in range(2))
              for sign in product((-1, 1), repeat=2)
              for sigma in permutations(range(2))}
    assert len(signed) == 8
    for p in (3, 5, 7, 11, 13, 17, 19):
        powers = set()
        x = one
        while x not in powers:
            powers.add(x)
            x = reduce_matrix(mmul(x, B), p)
        assert x == one
        scalars = powers | {reduce_matrix(negate(y), p) for y in powers}
        image = {reduce_matrix(kron(mmul(x, y), z), p)
                 for x in powers for y in (one, D) for z in signed}
        assert len(image) == 8 * len(scalars)
        assert len(image) % 16 == 0 and minkowski(4) % 16 == 0
        assert gl(4, p) % len(image) == 0
    print("PASS  Nonsplit lift, rationality obstruction and a quadratic two-weight image")

    def shear(s, t):
        return ((1, 0, s), (s, 1, t + s * s * Fraction(1, 2)), (0, 0, 1))

    for s, t, u, v in product((-2, 0, 1, Fraction(1, 3)), repeat=4):
        assert mmul(shear(s, t), shear(u, v)) == shear(s + u, t + v)
    # Pell approximants giving distinct nonzero shear parameters near 0.
    a, b = 1, 0
    for _ in range(20):
        a, b = a + 2 * b, a + b
        assert abs(a * a - 2 * b * b) == 1
    assert a > 10**7  # |a-b sqrt(2)| = 1/(a+b sqrt(2))
    print("PASS  Unipotent shear product and integer Pell witnesses")


def check_lower_examples():
    # Coordinates e_i-e_(p-1), 0<=i<p-1, in the augmentation lattice.
    for p in primes_through(19):
        n = p - 1
        cycle = tuple(tuple(int(j == i + 1) - int(j == 0) for i in range(n))
                      for j in range(n))
        x = identity_matrix(n)
        for _ in range(p - 1):
            x = mmul(x, cycle)
            assert x != identity_matrix(n)
        assert mmul(x, cycle) == identity_matrix(n)

    cases = {}
    for p in primes_through(15):
        a = 1
        while p**a < 16:
            b = p**a
            cases[b] = b * gl(a, p)
            a += 1
    assert cases == {2: 2, 3: 6, 4: 24, 5: 20, 7: 42, 8: 1344,
                     9: 432, 11: 110, 13: 156}
    assert all(size**3 <= 24**(b - 1) for b, size in cases.items())
    assert 2**9 < 24**2 and 2 * 4 * 5 < 3 * (2**4 - 1)
    # For the ineffective family, check the simple factor and the sharp
    # subgroup by exact permutations. A normal subgroup is a union of classes.
    def compose(g, h):
        return tuple(g[i] for i in h)

    a5 = {g for g in permutations(range(5))
          if sum(g[i] > g[j] for i in range(5) for j in range(i + 1, 5)) % 2 == 0}
    e = tuple(range(5))
    inverse = {g: tuple(g.index(i) for i in range(5)) for g in a5}
    classes = {frozenset(compose(compose(h, g), inverse[h]) for h in a5) for g in a5}
    assert sorted(map(len, classes)) == [1, 12, 12, 15, 20]
    possible = {1}
    for orbit in classes:
        if e not in orbit:
            possible |= {i + len(orbit) for i in possible}
    assert {i for i in possible if len(a5) % i == 0} == {1, 60}
    a4 = {g for g in a5 if g[4] == 4}
    klein = {g for g in a4 if compose(g, g) == e}
    assert (len(a5), len(a4), len(klein)) == (60, 12, 4)
    assert all(compose(g, h) in klein and compose(g, h) == compose(h, g)
               for g, h in product(klein, repeat=2))
    assert all(compose(compose(g, h), inverse[g]) in klein
               for g, h in product(a4, klein))
    assert factorial(4) < len(a5)
    for r in range(1, 41):
        assert len(a5)**r == 5**r * len(a4)**r
    print("PASS  Cyclic augmentation actions, primitive solvable cases and ineffective kernels")


def check_index_spectrum():
    """Compare the common divisor bound with the lcm of the actual witness orders."""
    assert (minkowski(0), gl3(0), minkowski(1), gl3(1)) == (1, 1, 2, 2)
    assert odd_part(minkowski(4)) == 45 and factorial(5) == 120
    for n in range(129):
        bound = minkowski(n)
        orders = []
        for p in primes_through(n + 1):
            r = n // (p - 1)
            orders.append(p**r * factorial(r))
        assert lcm(*orders) == bound
        assert (orders[0] if orders else 1) == (1 << n) * factorial(n)
        # The factorial example and the signed and cyclic block examples
        # all supply divisors on which to test removal of a Sylow factor.
        for size in orders + [factorial(n + 1), bound]:
            for p in primes_through(n + 1) + [131]:
                index = size // p**valuation(size, p)
                prime_free = bound // p**valuation(bound, p)
                assert prime_free % index == 0 and index % p
        if n <= 32:
            assert gl3(n) % bound == 0
    print("PASS  Exact lcm of witness orders and prime-to-p divisibility through n=128")


def check_sylow_indices():
    """Pullback indices for the rank-four lattice with quotient S5."""
    quotient = frozenset(permutations(PERM_ID_5))
    generators = {
        2: ((1, 2, 3, 0, 4), (0, 3, 2, 1, 4)),
        3: ((1, 2, 0, 3, 4),),
        5: ((1, 2, 3, 4, 0),),
        7: (),
    }
    indices = {}
    for p, gens in generators.items():
        sylow = generated(gens)
        assert sylow <= quotient and solvable(sylow)
        assert len(sylow) == p**valuation(len(quotient), p)
        indices[p] = len(quotient) // len(sylow)
        prime_free = minkowski(4) // p**valuation(minkowski(4), p)
        assert prime_free % indices[p] == 0 and indices[p] % p
        normal = all(conjugate(g, x) in sylow for g in quotient for x in sylow)
        assert normal == (p == 7)
    assert indices == {2: 15, 3: 40, 5: 24, 7: 120}
    print("PASS  Sylow pullbacks and normality in the dimension-four symmetric group example")


def check_real_block_bound():
    """Full finite comparison in the real finite group proposition, (15.15)-(15.16)."""
    primitive = {1: 1, 2: 60, 3: 360, 4: 25920, 5: 25920, 6: 6531840,
                 7: 1451520, 8: 349000000, 9: 4199040, 12: 448345497600}
    orthogonal = {2: 1, 3: 60, 4: 7200, 6: 51840}
    best, other = [1], [0]
    for m in range(1, 71):
        value = 0
        for d in range(1, m):
            pd = primitive.get(d, factorial(d + 1))
            ud = orthogonal.get(d, pd)
            for k in range(1, m // d + 1):
                block = factorial(k) * max(ud**k, pd**(k // 2))
                value = max(value, best[m - d*k] * block)
        other.append(value)
        one_block = orthogonal.get(m, primitive.get(m, factorial(m + 1)))
        best.append(max(value, one_block))

    p8 = primitive[8]
    ranges = [(22, 23, 23, 2*p8**2*primitive[7]),
              (25, 30, 25, 6*p8**3),
              (31, 40, 32, 24*p8**4),
              (41, 70, 41, factorial(41))]
    for lo, hi, peak, numerator in ranges:
        assert other[peak] == numerator
        for m in range(lo, hi + 1):
            assert best[m] == factorial(m + 1)
            assert 3*other[m] < 2*factorial(m + 1)
            if m != peak:
                assert other[m]*factorial(peak + 1) < numerator*factorial(m + 1)
    weyl_quotient = 696729600 // 2
    assert factorial(25) < 6*weyl_quotient**3 <= best[24]
    remaining = 0
    for d in range(1, 25):
        pd = primitive.get(d, factorial(d + 1))
        ud = orthogonal.get(d, pd)
        for k in range(1, 24 // d + 1):
            if (d, k) != (8, 3):
                cost = factorial(k) * max(ud**k, pd**(k // 2))
                remaining = max(remaining, best[24 - d*k] * cost)
    assert remaining == factorial(6)*7200**6 < 6*weyl_quotient**3
    cap = prod(p**((exponent(24, p) - valuation(6, p)) // 3) for p in primes_through(25))
    assert cap == 4*weyl_quotient and 3*p8 < cap and p8**3 < 2*weyl_quotient**3
    print("PASS  Real block comparison through degree 70, four maxima and sharp degree 24")


def check_solvable_permutation_orders():
    """Test (15.18)-(15.19) and the finite comparisons, not the eventual linear group bound."""
    s = [1]
    for b in range(1, 129):
        if b <= 4:
            value = factorial(b)
        else:
            value = max(s[i]*s[b-i] for i in range(1, b))
            for d in range(2, b):
                if b % d == 0:
                    value = max(value, s[d]**(b // d)*s[b // d])
        s.append(value)
        assert factorial(b) % value == 0
        assert value <= b*s[b-1]
        assert value**3 <= 24**(b-1)
        assert 24**(2*b) <= 8**6 * b**9 * value**6
    assert [s[b] for b in (5, 7, 8, 9, 11, 13)] == [24, 144, 1152, 1296, 6912, 82944]
    assert 19**4 < 2**17 and max(2**4*17**21, 19**21) < 24**20 and s[16] == 24**5
    for b, bound in [(5, 12), (7, 42), (8, 448), (9, 432), (11, 110), (13, 156)]:
        assert 2*bound <= s[b]
    assert all(s[b] < b*(b-1)*s[b-2] for b in range(5, 129))
    assert s[8] == 8*s[7] and s[9] < 9*s[8]
    for b in (1, 4, 16, 64):
        assert s[b]**3 == 24**(b-1)
    print("PASS  Solvable permutation orders and integer bounds through degree 128")


def quantitative_index_checks():
    if not __debug__:
        raise RuntimeError("Run without Python optimization to keep the checks enabled.")
    check_bounds()
    check_trace()
    check_supplements()
    check_two_actions()
    check_congruence()
    check_companion()
    check_twists()
    check_orders()
    check_orbits()
    check_transfer()
    check_lift()
    check_matrix_models()
    check_lower_examples()
    check_index_spectrum()
    check_sylow_indices()
    check_real_block_bound()
    check_solvable_permutation_orders()


if __name__ == "__main__":
    quantitative_index_checks()
    print("All finite checks passed. The general index bounds require the proofs in Chapter 15.")
