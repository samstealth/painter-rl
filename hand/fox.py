# a red fox in fresh snow. BROKEN (set by the anatomy check) removes or misplaces one part.
B = BROKEN
ground('#b9c8d8')
fill([(0,0),(100,0),(100,52),(0,52)], '#7f9cbc', '#dfe3e6', width=8, angle=4, vary=.1)
fill([(0,50),(100,47),(100,100),(0,100)], '#f3f6f9', '#b7c8da', width=6, angle=-4, vary=.08)
for i in range(9):
    x = i*12+rand(-3,3); fill([(x-5,52),(x,30+rand(0,8)),(x+5,52)], '#4c6266', '#33474c', width=2, angle=80)
ellipse(46, 86, 30, 4, '#93a9c2', '#8299b4', width=2)
hx, hy = (84, 24) if B == 'loose_head' else (70, 44)
if B != 'no_tail':
    fill([(28,62),(20,58),(10,64),(4,76),(8,84),(18,80),(27,70)], '#d9722c', '#9a431c', width=2.4, angle=-40, smooth=True)
    fill([(9,70),(4,76),(6,85),(13,82)], '#fbf4e8', '#d8cfc4', width=1.8, angle=-50, smooth=True)
if B != 'no_legs':
    for x, c in ((33,'#8a3d1a'), (57,'#8a3d1a'), (28,'#c4602a'), (62,'#c4602a')):
        stroke([(x,66),(x-1,76),(x,86)], c, 4.4); stroke([(x,79),(x,86),(x+2,87)], '#2a1c18', 3.2)
fill([(24,58),(32,51),(48,52),(62,48),(69,54),(67,68),(56,73),(38,72),(26,70)], '#df7830', '#9c451c', width=3, angle=8, smooth=True)
if B != 'loose_head': fill([(58,52),(68,42),(76,48),(70,64),(62,68)], '#dd7630', '#b3541f', width=2.6, angle=60, smooth=True)
fill([(66,56),(73,53),(70,66),(64,68)], '#fbf3e6', '#dccbb8', width=1.8, angle=70, smooth=True)
if B != 'no_ears':
    ex, ey = (-14, -20) if B == 'loose_ears' else (0, 0)
    for x, t in ((-6,-8), (3,2)):
        fill([(hx+x-3.5+ex,hy-5+ey),(hx+t+ex,hy-19+ey),(hx+x+4+ex,hy-6+ey)], '#d56a28', '#8c3c18', width=1.4, angle=75)
        fill([(hx+x-1.5+ex,hy-6+ey),(hx+t+ex,hy-14+ey),(hx+x+2+ex,hy-6+ey)], '#33211c', width=1, angle=75)
ellipse(hx, hy, 10, 8.5, '#e8853a', '#b4521f', width=2)
fill([(hx+4,hy-4),(hx+20,hy+4),(hx+19,hy+7),(hx+4,hy+8)], '#e07c34', '#fbf3e6', width=1.6, angle=20, smooth=True)
fill([(hx-3,hy+4),(hx+16,hy+6),(hx+6,hy+9)], '#fdf6ea', width=1.4, angle=10, smooth=True)
dab(hx+19.5, hy+4.5, '#17110f', 3.2); dab(hx+5, hy-2, '#17110f', 2.4); dab(hx+5.5, hy-2.6, '#ffffff', .7)
for i in range(70):
    t = rand(0,1); x = 28+36*t; y = 55+rand(0,12); stroke([(x,y),(x-3,y+1),(x-5,y+2)], mix('#f09a4c','#8e3f1a',rand(0,1)), .7, taper=.8, load=.8)
