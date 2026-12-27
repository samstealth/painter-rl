# village under a turning sky
ground('#1c2f55')
fill([(0,0),(100,0),(100,70),(0,70)], '#1d3a75', '#5b86a8', width=5, angle=8, gradient=90, vary=.15)
def swirl(cx, cy, r, turns, c1, c2, n):
    for i in range(n):
        a0 = rand(0, 2*pi); rr = r*sqrt(rand(.03,1)); pts = []
        for k in range(7):
            a = a0+k*.17*turns; q = rr*(1-.025*k); pts.append((cx+cos(a)*q*1.15, cy+sin(a)*q*.8))
        stroke(pts, mix(c1, c2, min(1, rr/r+rand(-.25,.25))), rand(1,2), taper=-.6, thick=1.5)
for i in range(170):
    x = rand(-5,95); y = rand(3,60); f = 6*sin(x*.07+1)
    stroke([(x,y+f*.3),(x+5,y+f*.2+1.4*sin(x*.3)),(x+11,y+f*.05)], mix('#16306a','#9fc3cf',rand(0,1)*(.35+y/100)), rand(.9,2), taper=-.6, thick=1.4)
swirl(46, 27, 21, 1.4, '#dfe9c8', '#2d5c9c', 210)
swirl(17, 16, 9, 1.2, '#fff2a8', '#4d7fae', 75)
swirl(83, 15, 12, 1.2, '#ffe27a', '#3d6da5', 110)
dab(83, 15, '#fff6cf', 6, 40, 2, thick=2); dab(17,16,'#fffbe0',3.4,0,1,thick=2)
for (x,y) in [(33,7),(62,8),(70,33),(8,38),(29,46),(92,40)]:
    swirl(x, y, 4.5, 1.3, '#fff3b0', '#3f6fa6', 26); dab(x,y,'#fffbe6',1.9,0,.8,thick=2)
fill([(0,68),(18,61),(36,64),(55,58),(78,62),(100,55),(100,76),(0,78)], '#2c4a72', '#1d3350', width=3, angle=-6)
fill([(0,75),(100,72),(100,100),(0,100)], '#24452f', '#142a26', width=4, angle=-4)
for i in range(90): x=rand(0,100); y=rand(76,99); stroke([(x,y),(x+4,y-1.5),(x+8,y-1)], mix('#4f7a3c','#16302b',rand(0,1)), 1.3, taper=-.6)
for (x,y,w,h) in [(38,80,8,6),(49,78,7,7),(59,81,9,6),(71,79,7,6),(82,82,9,6),(28,84,8,6)]:
    fill([(x,y),(x+w,y),(x+w,y+h),(x,y+h)], '#6a7f95', '#3c4f69', width=1.7, angle=90)
    fill([(x-1,y+.3),(x+w*.5,y-4),(x+w+1,y+.3)], '#8a4a3a', '#4a2c34', width=1.4, angle=-20)
    dab(x+w*.35, y+h*.5, '#ffd257', 1.5, 90, 1.6, thick=2); dab(x+w*.72, y+h*.5, '#ffb93e', 1.3, 90, 1.4, thick=2)
fill([(53.5,79),(55.5,56),(57.5,79)], '#51627c', '#2b3a52', width=1.2, angle=88)
for i in range(120):
    t = rand(0,1); y = 98-88*t; w = 8.5*(1-t)**.8*(.75+.25*sin(t*22))+.5; x = 13+rand(-w,w); s = 1 if x>13 else -1
    stroke([(x,y+5),(x+s*1.4,y),(x-s*.8,y-6)], mix('#0f1f1c','#3c5a34',rand(0,1)**2), rand(1.1,2.4), taper=.7, thick=1.5)
