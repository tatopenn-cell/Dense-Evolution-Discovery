import cmath
import math

EPS = 1e-15
MAXIT = 3000
WINDOW = 5
TAU = 100.0
KAPPA_DD = 1e6

def ts(a,b):
    s=a+b; bb=s-a; return s,(a-(s-bb))+(b-bb)
def qts(a,b):
    s=a+b; return s,b-(s-a)
def sp(a):
    c=134217729.0*a; h=c-(c-a); return h,a-h
def tp(a,b):
    p=a*b; ah,al=sp(a); bh,bl=sp(b)
    return p,((ah*bh-p)+ah*bl+al*bh)+al*bl
def add(x,y):
    s,e=ts(x[0],y[0]); t,f=ts(x[1],y[1]); e+=t; s,e=qts(s,e); e+=f; return qts(s,e)
def neg(x): return (-x[0],-x[1])
def mul(x,y):
    p,e=tp(x[0],y[0]); e+=x[0]*y[1]+x[1]*y[0]; return qts(p,e)
def div(x,y):
    q1=x[0]/y[0]; r=add(x,neg(mul((q1,0.0),y)))
    q2=r[0]/y[0]; r=add(r,neg(mul((q2,0.0),y)))
    q3=r[0]/y[0]; s=qts(q1,q2); return add(s,(q3,0.0))
def cmul(x,y):
    return (add(mul(x[0],y[0]),neg(mul(x[1],y[1]))),add(mul(x[0],y[1]),mul(x[1],y[0])))
def cadd(x,y): return (add(x[0],y[0]),add(x[1],y[1]))
def cabs(x): return math.hypot(x[0][0],x[1][0])
def wdd(z):
    dr=ts(z.real,-1.0); di=(z.imag,0.0)
    nr=add(mul((z.real,0.0),dr),mul(di,di)); ni=add(mul(di,dr),neg(mul((z.real,0.0),di)))
    den=add(mul(dr,dr),mul(di,di)); return (div(nr,den),div(ni,den))
def ser_dd(p,q,c,z,M=5,MAXIT=3000,EPS=1e-15):
    a=p; b=ts(c,-q)
    w=wdd(z); one=((1.0,0.0),(0.0,0.0)); t=one; s=one; sa=1.0
    kmin=math.ceil(max(abs(a),abs(b[0]),abs(c)))+1; streak=0; prevabs=None
    for n in range(MAXIT):
        an=ts(a,float(n)); bn=add(b,(float(n),0.0)); cn=ts(c,float(n))
        den=mul(cn,(float(n+1),0.0))
        if den[0]==0: break
        f=div(mul(an,bn),den)
        t=cmul(cmul(t,((f),(0.0,0.0))),w); s=cadd(s,t); sa+=cabs(t)
        if n>=kmin and cabs(t)<=EPS*cabs(s) and cabs(t)<=EPS*sa and (prevabs is None or cabs(t)<prevabs):
            streak+=1
            if streak>=M: break
        else: streak=0
        prevabs=cabs(t)
    sv=complex(s[0][0],s[1][0]); k=sa/abs(sv) if abs(sv)>0 else float('inf')
    return sv,k,n+1
def cand_dd(p,q,c,z,**kw):
    s,k,st=ser_dd(p,q,c,z,**kw)
    return cmath.exp(-p*cmath.log(1-z))*s,k,st

def ser(p, q, c, w, mode):
    a, b = p, c - q
    t = s = 1 + 0j
    sa = 1.0
    kmin = math.ceil(max(abs(a), abs(b), abs(c))) + 1
    streak = 0
    prev = None
    for n in range(MAXIT):
        t = t * (a + n) * (b + n) / ((c + n) * (n + 1)) * w
        s += t
        sa += abs(t)
        if mode == "xsf" and abs(t) <= EPS * abs(s):
            break
        if mode == "ariadne":
            if n >= kmin and abs(t) <= EPS * abs(s) and abs(t) <= EPS * sa and (prev is None or abs(t) < prev):
                streak += 1
                if streak >= WINDOW:
                    break
            else:
                streak = 0
            prev = abs(t)
    return s, (sa / abs(s) if abs(s) > 0 else float("inf")), n + 1

def order(p, q, c, z, mode):
    s, k, n = ser(p, q, c, z / (z - 1), mode)
    return cmath.exp(-p * cmath.log(1 - z)) * s, k, n

def current(a, b, c, z):
    if 0 < b < a < c:
        a, b = b, a
    return order(a, b, c, z, "xsf")[0]

def full_sum_kappa(a, b, c, z):
    r1, k1, n1 = order(a, b, c, z, "full")
    r2, k2, n2 = order(b, a, c, z, "full")
    return (r1 if k1 <= k2 else r2), n1 + n2

def full_sum_best(a, b, c, z, ref):
    r1 = order(a, b, c, z, "full")[0]
    r2 = order(b, a, c, z, "full")[0]
    return min(r1, r2, key=lambda r: abs(r - ref))

def ariadne(a, b, c, z):
    r1, k1, n1 = order(a, b, c, z, "ariadne")
    if k1 <= TAU and math.isfinite(k1):
        return r1, n1, False
    r2, k2, n2 = order(b, a, c, z, "ariadne")
    r, k = (r1, k1) if k1 <= k2 else (r2, k2)
    if k > KAPPA_DD or not math.isfinite(k):
        d1 = cand_dd(a, b, c, z)
        d2 = cand_dd(b, a, c, z)
        d = d1 if d1[1] <= d2[1] else d2
        return d[0], n1 + n2 + d1[2] + d2[2], True
    return r, n1 + n2, False
