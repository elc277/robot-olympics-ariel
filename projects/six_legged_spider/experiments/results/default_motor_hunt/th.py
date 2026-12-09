import numpy as np
def rate(f,slew,shape="square"):
    dt=.002;n=int(60/f/dt) if f<1 else int(40/dt);q=0;t=0;c=0;Q=[];per=int(1/f/dt)
    for i in range(n):
        t=i*dt
        w=np.pi/2*(np.sign(np.cos(2*np.pi*f*t)) if shape=="square" else np.cos(2*np.pi*f*t))
        if slew: c=np.clip(w,c-slew*.02,c+slew*.02) if i%10==0 else c
        else: c=w
        q+=dt*(c-q);Q.append(q)
    Q=np.array(Q[-per:]);sw=Q.max()-Q.min();return sw,2*f*sw
print("f  | square noslew swing,rate | square slew5.82 swing,rate | sine noslew swing,rate | sine slew | v=0.41*rate noslew/slew (m/s) ")
for f in (.3,.5,.65,.8,1,1.25,1.5,2,3,4):
    a=rate(f,None);b=rate(f,5.82);c=rate(f,None,"sine");d=rate(f,5.82,"sine")
    print(f"{f:4} | {a[0]:.3f} {a[1]:.3f} | {b[0]:.3f} {b[1]:.3f} | {c[0]:.3f} {c[1]:.3f} | {d[0]:.3f} {d[1]:.3f} | {.41*a[1]:.3f} {.41*b[1]:.3f}")
