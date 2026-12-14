from mpmath import *
mp.dps=40
def EM(z,s,a,N,M):
    L=log(z)
    S=sum(z**k/(k+a)**s for k in range(N))
    I=(-L)**(s-1)/z**a*gammainc(1-s,-(a+N)*L)
    w=a+N
    T=z**N/w**s*(mpf(1)/2+sum(bernoulli(2*k)/factorial(2*k)*hyperu(-2*k+1,-2*k+2-s,-w*L)/w**(2*k-1) for k in range(1,M+1)))
    return S+I+T
for z,s,a in [(mpf('0.6'),mpf('2.5')+1j,mpf('1.5')),(mpc('0.5','0.7'),mpf('1.5')-2j,mpf('2.2')),(mpf('1.3'),mpf('4'),mpf(1))]:
    ref=lerchphi(z,s,a)
    for N,M in [(5,3),(10,6),(20,10)]:
        print(z,s,a,N,M,nstr(abs(EM(z,s,a,N,M)-ref)/abs(ref),3))
