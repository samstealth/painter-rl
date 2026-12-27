# evening sea
ground('#c9835a')
fill([(0,0),(100,0),(100,52),(0,52)], '#3f5f8f', '#f0b27a', width=7, angle=4, gradient=90, length=30)
for i in range(26):
    y = 8 + i*1.5; x = rand(-5, 80)
    stroke([(x, y), (x+rand(10,18), y-rand(0,2)), (x+rand(22,34), y+rand(-1,1))], mix('#f7d9b0', '#c56a6a', rand(0,1)), rand(1.5,4), load=0.6, taper=-0.6)
glow(62, 45, 34, '#ffd98a', 0.75)
dab(62, 45, '#fff3c4', 6, 0, 1.5)
fill([(0,51),(100,51),(100,100),(0,100)], '#d9966a', '#1f3f5c', width=5, angle=0, gradient=90, length=26)
for i in range(150):
    t = i/150; y = 52 + 46*t**1.4; x = rand(-4, 100); L = 3 + 14*t
    c = mix('#e9a878', '#17324e', min(1, t*1.1 + rand(-.25,.25)))
    stroke([(x,y),(x+L*.5,y-0.5-1.2*t),(x+L,y)], c, 0.6+2.4*t, taper=-0.7)
for i in range(85):
    t = i/85; y = 52 + 44*t**1.3; s = 2+10*t
    dab(62+rand(-s,s), y, mix('#fff0b8','#f2a25c',rand(0,.8)), 0.6+1.5*t, 0, 2+5*t, load=.9, thick=1.8)
fill([(0,54),(0,47),(8,45),(17,47),(26,50),(34,53)], '#2f3a55', '#51445c', width=2, angle=8)
stroke([(33,66),(38,68.5),(45,68)], '#2a1d1c', 2.6, taper=-.4)
stroke([(39,67),(39.5,47)], '#2a1d1c', .7)
fill([(40.3,48),(40.3,64),(49,64)], '#f6e3c2', '#d98f62', width=1.8, angle=62)
fill([(38.6,50),(38.6,64),(33,64)], '#d8a780', '#a8604e', width=1.6, angle=115)
for i in range(7): dab(40+rand(-3,4), 71+i*1.8, '#e9c49a', 1, 0, rand(3,7), load=.7)
