#!/usr/bin/env python3
"""Original vector redrawing of Figure 1 (OCC audit).
Inputs: manuscript Figure 1 caption & stored 24V outcomes; no experimental reruns.
Output: SVG; export with Inkscape for PDF and PNG.
No components from published figures are copied.
"""
from pathlib import Path
import svgwrite

OUT=Path(__file__).resolve().parent
svg=OUT/'fig_occ_schema.svg'
dwg=svgwrite.Drawing(str(svg), size=('154mm','155mm'), viewBox='0 0 154 155')
P={
'ink':'#1A2C3A','muted':'#526575','rule':'#CFD8DE','soft':'#F5F8FA',
'blue':'#2165A0','blue_light':'#EDF5FA','blue_line':'#A9CDE4',
'orange':'#B6542B','orange_light':'#FBF2EB','orange_line':'#EBC5B3',
'green':'#087E72','green_light':'#ECF7F5','green_line':'#ACDAD4',
'gray':'#83919D','gray_light':'#EDF1F3', 'white':'#FFFFFF'
}
F='DejaVu Sans, Arial, sans-serif'
# Explicit white canvas: suitable for both on-screen and print background
dwg.add(dwg.rect(insert=(0,0),size=(154,155),fill='#FFFFFF'))

def shape_rect(x,y,w,h,fill,stroke=None,r=1.4,sw=.28):
  dwg.add(dwg.rect(insert=(x,y),size=(w,h),rx=r,ry=r,fill=P.get(fill,fill),stroke=P.get(stroke,stroke) if stroke else 'none',stroke_width=sw))

def rule(x1,y1,x2,y2,color='rule',sw=.30,dash=None):
  op={'stroke':P.get(color,color),'stroke_width':sw,'stroke_linecap':'round'}
  if dash:op['stroke_dasharray']=dash
  dwg.add(dwg.line((x1,y1),(x2,y2),**op))

def txt(x,y,t,size=3.0,color='ink',weight='normal',anchor='start',spacing=None):
  attrs={'font_family':F,'font_size':size,'font_weight':weight,'text_anchor':anchor,'fill':P.get(color,color),'dominant_baseline':'central'}
  if spacing:attrs['letter_spacing']=spacing
  dwg.add(dwg.text(t, insert=(x,y), **attrs))

def arrow(x1,y1,x2,y2,color='muted',lw=.38,head=1.35):
  c=P.get(color,color); rule(x1,y1,x2-head*.75,y2,c,lw)
  dwg.add(dwg.path(d=f'M {x2-head*1.1},{y2-head*.55} L {x2},{y2} L {x2-head*1.1},{y2+head*.55} Z', fill=c))

def pill(x,y,w,h,fill,stroke=None,r=1.4): shape_rect(x,y,w,h,fill,stroke,r)

def label(x,y,t,fill,fg='white',size=3.0,r=2.4):
  dwg.add(dwg.circle(center=(x,y),r=r,fill=P.get(fill,fill)))
  txt(x,y+.05,t,size,fg,'bold','middle')

def step_box(x,y,w,title,sub,color,fill='white'):
  shape_rect(x,y,w,14.9,fill,stroke=P['rule'],r=1.4,sw=.32)
  txt(x+w/2,y+5.0,title,2.93,'ink','bold','middle')
  txt(x+w/2,y+10.1,sub,2.52,'muted','normal','middle')

def section_title(y,panel,title,subtitle):
  label(6.0,y,panel,'ink','white',size=2.9,r=2.6)
  txt(11,y,title,3.35,'ink','bold')
  txt(150,y,subtitle,2.55,'muted',anchor='end')
  rule(4.5,y+5.15,149.5,y+5.15,'rule',.32)

# --- (a) illustrative example (no real data) ---
section_title(7.1,'a','Logged order versus expert direction','ILLUSTRATIVE EPISODES — NOT DATA')
shape_rect(4.5,14.25,145,33.3,'soft',r=2.2)
# table headings
txt(8,19.0,'REFERENCE EDGE',2.55,'muted','bold',spacing='.1')
txt(51.0,19.0,'LOGGED ORDER ACROSS FOUR EPISODES',2.55,'muted','bold')
txt(116.2,19.0,'INTERPRETATION',2.55,'muted','bold')
rule(7.5,22,146.5,22,'rule',.25)
# event stamps with sequential arrow, with bounded capsules
def event_capsule(x,y,events,consistent):
  c='blue' if consistent else 'orange'
  shape_rect(x,y,13.75,7.4,P[c+'_light'],P[c+'_line'],r=1.6,sw=.28)
  a,b=events
  txt(x+3.6,y+3.8,a,2.9,'ink','bold','middle')
  arrow(x+5.1,y+3.8,x+8.5,y+3.8,'muted',lw=.30,head=.85)
  txt(x+10.65,y+3.8,b,2.9,'ink','bold','middle')

def example_row(y,source,target,seq,consistent_label,interpret,color):
  # Expert edge shown as a causal arrow (distinct from time order capsules)
  txt(9,y+3.8,source,3.55,'ink','bold')
  arrow(15.3,y+3.8,23.0,y+3.8,'ink',lw=.53,head=1.35)
  txt(25,y+3.8,target,3.55,'ink','bold')
  for i,ab in enumerate(seq):event_capsule(46.4+i*16.0,y,ab,ab==(source,target))
  txt(116,y+2.5,consistent_label,3.06,color,'bold')
  txt(116,y+6.0,interpret,2.36,'muted')
example_row(23.4,'A','B',[('A','B'),('A','B'),('A','B'),('B','A')],'3/4 parent-first','order agrees','blue')
rule(8,32.5,146,32.5,'rule',.22)
example_row(33.3,'C','D',[('D','C'),('D','C'),('C','D'),('D','C')],'3/4 child-first','order conflicts','orange')

# --- (b) Three OCC checks ---
section_title(54.5,'b','OCC audit: three distinct checks','24V HUAWEI — STORED AUDIT OUTPUT')

# lane geometry
lanes=[
 {'y':62.1,'c':'blue','letter':'O','name':'Order','name2':'reliability'},
 {'y':89.3,'c':'orange','letter':'C','name':'Search','name2':'convergence'},
 {'y':116.5,'c':'green','letter':'C','name':'Reference','name2':'ceiling'}]

for lane in lanes:
  y=lane['y'];c=lane['c']
  shape_rect(4.5,y,145,24.3,'white',P['rule'],r=2,sw=.36)
  shape_rect(4.5,y,30.3,24.3,P[c+'_light'],r=2,sw=0)
  # white over rightmost rounded corner for flat midline transition
  shape_rect(31.8,y,3.0,24.3,P[c+'_light'],r=0,sw=0)
  label(9.2,y+6,lane['letter'],c,'white',3.0,2.5)
  txt(14,y+6,lane['name'],3.12,'ink','bold')
  txt(8.4,y+11.0,lane['name2'],3.0,'ink','bold')
  txt(8.4,y+19.0,{'blue':'OCC check O','orange':'OCC check C','green':'OCC check C'}[c],2.48,'muted')
  rule(35.4,y+3.4,35.4,y+20.7,'rule',.28)
  rule(110.4,y+3.4,110.4,y+20.7,'rule',.28)

# First lane O
oy=62.1
# inputs short labels
small=2.59
txt(38.0,oy+5.2,'Alarm log',3.03,'ink','bold')
txt(38.0,oy+10.9,'Topology (opt.)',small,'muted')
txt(38.0,oy+16.0,'Reference R',small,'muted')
arrow(60.4,oy+11.7,63.8,oy+11.7,'blue')
step_box(65.2,oy+4.4,20.1,'Episodes','first times','blue')
arrow(86,oy+11.7,90.3,oy+11.7,'blue')
step_box(91.4,oy+4.4,17.8,'Order','tests','blue')
# right report
# parent, unreliable, reversed counts visual segmented proportion bar
vals=[22,27,24]; cs=['blue','gray','orange']; x0=113.5;width=32.2;tot=sum(vals)
xx=x0
for val,c in zip(vals,cs):
 ww=width*val/tot
 dwg.add(dwg.rect(insert=(xx,oy+9.2),size=(ww,3.7),fill=P[c]))
 xx+=ww
txt(113.0,oy+5.6,'73 testable edges',3.01,'ink','bold')
txt(112.7,oy+16.6,'22',2.96,'blue','bold');txt(120.0,oy+16.6,'27',2.96,'gray','bold');txt(127.5,oy+16.6,'24',2.96,'orange','bold')
txt(112.7,oy+20.6,'parent / uncertain / reversed',2.22,'muted')

# C lane
cy=89.3
txt(38,cy+5.5,'Search log',3.04,'ink','bold')
txt(38,cy+11,'Cap / stop rule',2.55,'muted')
txt(38,cy+16,'Reference R',2.55,'muted')
arrow(60.4,cy+11.7,63.8,cy+11.7,'orange')
step_box(65.2,cy+4.4,20.1,'Inspect','search stop','orange')
arrow(86,cy+11.7,90.3,cy+11.7,'orange')
step_box(91.4,cy+4.4,17.8,'Compute','F1 ceiling','orange')
txt(113,cy+5.9,'m = 20: F1 ≤ 0.255',2.94,'orange','bold')
txt(113,cy+11.2,'theoretical upper bound',2.39,'muted')
rule(113,cy+14.15,146.2,cy+14.15,'rule',.24)
txt(113,cy+18.2,'80 iters: F1 = 0.352',2.97,'ink','bold')
txt(113,cy+22.0,'converged THP estimate',2.36,'muted')

# C lane reference ceiling
ry=116.5
txt(38,ry+5.4,'Graph output',2.97,'ink','bold')
txt(38,ry+11,'Reference R',2.55,'muted')
txt(38,ry+16,'Assumed overlap ρ',2.55,'muted')
arrow(60.4,ry+11.7,63.8,ry+11.7,'green')
step_box(65.2,ry+4.4,20.1,'Score','F1 vs R','green')
arrow(86,ry+11.7,90.3,ry+11.7,'green')
step_box(91.4,ry+4.4,17.8,'Bound','F1 vs truth','green')
txt(113,ry+5.6,'F1 vs R = 0.352',3.05,'ink','bold')
txt(113,ry+11.1,'ρ = 0.9:',2.78,'muted')
txt(113,ry+16.1,'F1(G) ∈ [0.23, 0.48]',2.92,'green','bold')
txt(113,ry+20.8,'sensitivity range; not a CI',2.25,'muted')

# slim note
rule(4.5,146.0,149.5,146.0,'rule',.28)
txt(5.0,150.2,'Scope:',2.6,'ink','bold')
txt(17.5,150.2,'The audit diagnoses logged-order and evaluation limits; it does not verify causal direction.',2.49,'muted')

dwg.save()
print(svg)
