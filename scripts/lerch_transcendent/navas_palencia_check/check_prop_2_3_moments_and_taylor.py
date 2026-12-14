from mpmath import *
mp.dps=30
def P(k,l):
    al=-k-l; x=-l
    return factorial(k)*sum((-1)**j*binomial(k+al,k-j)*x**j/factorial(j) for j in range(k+1))
s=mpf('2.5')+1j; a=mpf(300); mu=s/a; z=mpf('0.6')
print('moments (1/Gamma)int t^(s-1)e^(-at)(t-mu)^k vs P_k/a^(k+s)')
for k in range(0,5):
    M=quad(lambda t: t**(s-1)*exp(-a*t)*(t-mu)**k,[0,mu,10*mu,inf])/gamma(s)
    print(k,nstr(M*a**(k+s),8),nstr(P(k,s),8))
f=lambda t:1/(1-z*exp(-t))
e=exp(mu)
def Ak(k,x): return sum(eulerian_num(k,j)*x**j for j in range(k)) if False else (polylog(-k,x)*(1-x)**(k+1)/x if k>0 else mpf(1))
print('Taylor coeff: derivative/k! vs paper (32)')
for k in range(0,5):
    d=diff(f,mu,k)/factorial(k)
    pap=(-1)**k*e*z**k/(factorial(k)*(e-z)**(k+1))*Ak(k,e/z)
    print(k,nstr(d,10),nstr(pap,10))
