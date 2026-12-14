from mpmath import *
mp.dps=40
def P(k,l):
    al=-k-l; x=-l
    return (-1)**k*factorial(k)*sum((-1)**j*binomial(k+al,k-j)*x**j/factorial(j) for j in range(k+1))
def A(k,x): return polylog(-k,x)*(1-x)**(k+1)/x if k>0 else mpf(1)
def U(z,s,a,K):
    mu=s/a; e=exp(mu); r=z/(e-z)
    t=1/a**s+sum((-1)**k*P(k,s)/(factorial(k)*a**(k+s))*r**k*A(k,e/z) for k in range(2,K))
    return e/(e-z)*t
for z,s,a in [(mpf('0.6'),mpf('2.5')+1j,mpf(300)),(mpc('0.5','0.7'),mpf('1.5')-2j,mpf(400)),(mpf(-2),mpf(5),mpf(250))]:
    ref=lerchphi(z,s,a)
    print(z,s,a,[nstr(abs(U(z,s,a,K)-ref)/abs(ref),2) for K in (4,8,12,16,24)])
