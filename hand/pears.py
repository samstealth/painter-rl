# two pears on a blue cloth
ground('#8a5a3c')
fill([(0,0),(100,0),(100,62),(0,62)], '#33443f', '#8a7650', width=9, angle=68, gradient=20, vary=.2)
fill([(0,60),(100,56),(100,100),(0,100)], '#4a74a4', '#1d3a63', width=6, angle=-8, gradient=90, vary=.18)
for i in range(22):
    y = 63+i*1.7; x = rand(-5,85); stroke([(x,y),(x+10,y-2),(x+22,y-1)], mix('#a9c6de','#2a4a78',rand(0,1)), rand(1,2.6), load=.75, taper=.6)
def pear(cx, base, h, lit, dark, lean):
    ellipse(cx+h*.24, base-h*.03, h*.42, h*.07, '#16294a', '#0f1d38', width=2)
    prof = [(0,-1),(.10,-.96),(.15,-.84),(.19,-.68),(.31,-.48),(.36,-.28),(.30,-.08),(.12,0)]
    out = [(cx+x*h+lean*max(0,-y-.5)*2, base+y*h) for x,y in prof] + [(cx-x*h+lean*max(0,-y-.5)*2, base+y*h) for x,y in reversed(prof)]
    fill(out, lit, dark, width=h*.09, angle=80, gradient=12, smooth=True, vary=.06)
    ellipse(cx-h*.01, base-h*.28, h*.33, h*.27, lit, dark, width=h*.075, light=205)
    for i in range(16):
        t = rand(-.85,-.25); x = cx-h*.14+rand(-.05,.05)*h+lean*max(0,-t-.5)*2
        stroke([(x+h*.03,base+(t-.08)*h),(x,base+t*h),(x-h*.02,base+(t+.09)*h)], mix(lit,'#fff3c0',rand(0,.6)), h*.05, load=.9, taper=-.5, thick=1.3)
    for i in range(12):
        x = cx+h*rand(.16,.27); stroke([(x-h*.03,base-h*.5),(x,base-h*.3),(x-h*.06,base-h*.08)], mix(dark,lit,rand(0,.25)), h*.05, load=.8, taper=-.6)
    dab(cx-h*.15, base-h*.42, '#fffbe6', h*.055, 100, h*.10, thick=2)
    stroke([(cx+lean, base-h*.97),(cx+lean+1,base-h*1.07),(cx+lean+4,base-h*1.15)], '#33200f', 1.5, taper=.3)
pear(67, 82, 46, '#f2c04e', '#8a3f22', -4)
pear(35, 89, 56, '#e4d85e', '#4f6a2c', 4)
for i in range(16): dab(24+rand(-4,6), 76+rand(-7,5), mix('#d9703a','#c94a30',rand(0,1)), rand(.8,2), 80, 3, load=.5)
