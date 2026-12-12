"""Rebuild vector figures with embedded fonts from the revision outputs."""
import math, csv, json
from pathlib import Path
import reportlab
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reanalyze import OUT,ROOT,root,types,rates
F=ROOT/'figures'
F.mkdir(exist_ok=True)
for internal,file in [('VeraR','Vera.ttf'),('VeraB','VeraBd.ttf')]:
    pdfmetrics.registerFont(TTFont(internal,str(Path(reportlab.__file__).parent/'fonts'/file)))
ink='#152C3E';muted='#435A68';pcolor='#12568A';vcolor='#AC430D';grid='#CCD5DB'
W=482
def label(c,x,y,t,fs=9,col=ink,align='l',bold=False):
    font='VeraB' if bold else 'VeraR'
    c.setFont(font,fs)
    c.setFillColor(HexColor(col))
    tw=pdfmetrics.stringWidth(t,font,fs)
    left=x-{'l':0,'c':tw/2,'r':tw}[align]
    assert left>=-.01 and left+tw<W+.01,(t,left,tw)
    c.drawString(left,y,t)
def line(c,x1,y1,x2,y2,col=grid,width=.6,dash=()):
    c.setLineWidth(width);c.setDash(list(dash));c.setStrokeColor(HexColor(col));c.line(x1,y1,x2,y2);c.setDash([])
def dot(c,x,y,r,col,face='white',lw=1):
    c.setStrokeColor(HexColor(col));c.setFillColor(HexColor(face) if face!='white' else HexColor('#ffffff'));c.setLineWidth(lw)
    c.circle(x,y,r,fill=1,stroke=1)
def figure1(c):
    label(c,1,133,'(a)  Two reports at the same instant',9.7,ink,'l',True)
    label(c,243,133,'(b)  One record between deliveries',9.7,ink,'l',True)
    line(c,228,3,228,143,grid,.7)
    for x,age,r,color,fill,dist in [(44,'0.5 s old',10,pcolor,'#E1EFF9','10 m'),(153,'2 s old',40,vcolor,'#FCE9DE','40 m')]:
        dot(c,x,79,r,color,fill,1.3)
        line(c,x,79,x+r,79,color,1)
        dot(c,x,79,2,color,color,.5)
        label(c,x,23,age,9.6,color,'c',True)
        label(c,x,8,'Radius '+dist,9,ink,'c')
    left=270; base=30; top=101; right=475; interval=98
    label(c,243,114,'Age of report (seconds)',8.6,muted)
    for txt,y in [('2.1',top),('0.1',base)]:
        label(c,left-6,y-3,txt,8.6,ink,'r')
        line(c,left,y,right,y,grid,.75,(3,2))
    line(c,left,base-4,left,top+4,muted,.8)
    for i in (0,1,2):
        x=left+interval*i
        label(c,x,15,str(2*i),8.6,ink,'c')
        if i<2:
            line(c,x,base,x+interval,top,pcolor,1.9)
            line(c,x+interval,top,x+interval,base,vcolor,1.55)
            dot(c,x+interval,top,2.3,pcolor)
        dot(c,x,base,2.45,vcolor,vcolor)
    label(c,369,2,'Time since first delivery (seconds)',8.5,muted,'c')
    label(c,285,88,'Age grows',8.6,pcolor)
    label(c,405,39,'New report',8.6,vcolor)
def mark(c,x,y,used,color):
    if used:dot(c,x,y,3.05,color,color,.9)
    else:
        c.setStrokeColor(HexColor(color));c.setLineWidth(1.45);c.setFillColor(HexColor('#ffffff'));c.rect(x-2.9,y-2.9,5.8,5.8,fill=1,stroke=1)
def figure2(c):
    data=json.loads((OUT/'summary.json').read_text())
    values=list(csv.DictReader((OUT/'curves.csv').open()))
    color={'position':pcolor,'intent':vcolor}
    X=lambda u:43+379*math.log2(u/6.25)/7
    Y=lambda n:39+n*184/1050
    label(c,2,245,'Fleet size in 16 km²',10.2,ink,'l',True)
    line(c,195,248,214,248,pcolor,2)
    label(c,219,245,'Position only',8.8,pcolor,'l',True)
    line(c,308,248,327,248,vcolor,2)
    label(c,332,245,'Position plus velocity',8.8,vcolor,'l',True)
    for n in range(0,1001,200):
        y=Y(n)
        line(c,43,y,422,y,grid,.65)
        label(c,36,y-3,f'{n:,}',8.8,muted,'r')
    for u in rates:
        x=X(u)
        line(c,x,39,x,35,muted,.65)
        label(c,x,23,f'{u:g}',8.7,muted,'c')
    label(c,232,6,'Completed updates per second across the fleet',9.6,ink,'c',True)
    for typ in types:
        for isfit in [False,True]:
            base,scale=(data['alpha'],data[typ]['k']) if isfit else (95.,1.)
            path=c.beginPath()
            for i in range(141):
                mu=6.25*2**(i/20)
                n=root(mu,typ,base,scale)
                (path.lineTo if i else path.moveTo)(X(mu),Y(n))
            c.setStrokeColor(HexColor(color[typ]));c.setLineWidth(1.65 if isfit else 1.2)
            c.setDash([] if isfit else [2.5,2.1]);c.drawPath(path);c.setDash([])
    for row in values:
        u=float(row['mu']);x=X(u);n=float(row['crossing']);col=color[row['report']]
        low=Y(float(row['lo']));high=Y(float(row['hi']))
        line(c,x,low,x,high,col,.9)
        for pos in (low,high):line(c,x-2,pos,x+2,pos,col,.9)
        if u==6.25: dot(c,x,Y(n),1.6,col,col,.3)
        elif u==12.5:
            c.setFillColor(HexColor('#ffffff'));c.setStrokeColor(HexColor(col));c.setLineWidth(1);c.rect(x-1.75,Y(n)-1.75,3.5,3.5,fill=1,stroke=1)
        else: mark(c,x,Y(n),row['role']=='tune',col)
        if u==800:
            label(c,x+6,Y(n)-3,f'{n:,.0f}',9.2,col,'l',True)
    c.setFillColor(HexColor("#ffffff"));c.rect(45.5,149,201,66,fill=1,stroke=0)
    label(c,54,201,'Doubling from 100 to 200 drones',9,ink,'l',True)
    label(c,54,187,'Updates/s at the spacing limit',8.6,muted)
    label(c,54,172,'Position only',8.8,pcolor)
    label(c,165,172,'8.47 to 33.95',8.8,pcolor,'l',True)
    label(c,54,158,'With velocity',8.8,vcolor)
    label(c,165,158,'7.80 to 24.71',8.8,vcolor,'l',True)
    line(c,46,212,46,152,grid,1.25)
    for x,used,txt in [(12,True,'Used to tune'),(115,False,'Saved for testing')]:
        mark(c,x,232,used,muted); label(c,x+8,229,txt,8.4,muted)
    line(c,242,232,260,232,muted,1.6);label(c,265,229,'Fitted model',8.4,muted)
    line(c,353,232,371,232,muted,1.2,(2.5,2.1));label(c,376,229,'Spacing limit',8.4,muted)
figures=[('age',146,figure1),('fleet',259,figure2)]
if __name__=='__main__':
    for name,h,draw in figures:
        c=canvas.Canvas(str(F/(name+'.pdf')),pagesize=(W,h),invariant=1,initialFontName='VeraR')
        c.setTitle('Report age and uncertainty' if name=='age' else 'Update throughput and fleet size')
        c.setAuthor('Swastik Sengupta')
        draw(c);c.showPage();c.save()
