"""Main-text Fig. 1: schematic of the evaluated pipeline and the study design (single column).
Content only from main.tex Sec. 2-3 / supplement S8 (no new values). Block style follows the S8 drawing
(tools/make_arch_drawio.py: pastel fills, saturated outlines, rounded corners, Times New Roman).
Usage: python3 make_pipeline_drawio.py out.drawio"""
import sys, html

out = sys.argv[1]
FS = 18                      # canvas 450 px -> 216.24 pt column: 1 px = 0.478 pt -> 18 px = 8.6 pt
SS = 17                      # sub/superscripts: 17 px = 8.1 pt (every glyph >= 8 pt)
FONT = 'Times New Roman'
ON, OFF = '#006bac', '#fa3c3e'
PAL = {'blue': ('#D6E6FA', '#3B82C4'), 'green': ('#D5F0D8', '#4FAF5E'), 'orange': ('#FFE3BF', '#E69F00'),
       'grey': ('#EEEEEE', '#777777'), 'red': ('#FDDCDC', '#fa3c3e'), 'violet': ('#E7E1F5', '#7B68B5'),
       'white': ('#FFFFFF', '#222222')}
cells, nid = [], [1]


def nxt():
    nid[0] += 1
    return f'c{nid[0]}'


def node(label, x, y, w, h, col='white', extra='', fs=FS):
    i = nxt()
    f, s = PAL[col]
    st = (f'html=1;whiteSpace=wrap;fontFamily={FONT};fontSize={fs};fontColor=#000000;fillColor={f};strokeColor={s};'
          f'strokeWidth=1.3;rounded=1;arcSize=10;spacing=2;' + extra)
    cells.append(f'<mxCell id="{i}" value="{html.escape(label)}" style="{st}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i


def frame(title, x, y, w, h):
    i = nxt()
    st = ('html=1;whiteSpace=wrap;rounded=1;arcSize=4;fillColor=none;strokeColor=#222222;strokeWidth=1.3;dashed=1;'
          f'fontFamily={FONT};fontSize={FS};verticalAlign=top;align=left;spacingLeft=8;spacingTop=-2;fontStyle=1;')
    cells.append(f'<mxCell id="{i}" value="{html.escape(title)}" style="{st}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i


def edge(a, b, pts=(), col='#333333', exit=None, entry=None, dashed=False, rounded=1):
    i = nxt()
    st = (f'html=1;rounded={rounded};edgeStyle=orthogonalEdgeStyle;strokeColor={col};strokeWidth=1.3;endArrow=classic;'
          f'endFill=1;endSize=6;' + ('dashed=1;' if dashed else ''))
    if exit:
        st += f'exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0;'
    if entry:
        st += f'entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;'
    p = ''.join(f'<mxPoint x="{u}" y="{v}"/>' for u, v in pts)
    cells.append(f'<mxCell id="{i}" style="{st}" edge="1" parent="1" source="{a}" target="{b}">'
                 f'<mxGeometry relative="1" as="geometry"><Array as="points">{p}</Array></mxGeometry></mxCell>')
    return i


B = lambda s: f'<b>{s}</b>'
I = lambda s: f'<i>{s}</i>'
sub = lambda s: f'<span style="font-size:{SS}px;vertical-align:-0.25em">{s}</span>'
sup = lambda s: f'<span style="font-size:{SS}px;vertical-align:0.4em">{s}</span>'
C = lambda c, s: f'<font color="{c}"><b>{s}</b></font>'
pi, oi, ti, ui = B('p') + sub(I('i')), B('o') + sub(I('i')), B('t') + sub(I('i')), B('u') + sub(I('i'))
ci, zi, sg = I('c') + sub(I('i')), I('z') + sub(I('i')), I('σ')
L, R, W = 0, 235, 215         # two columns, 20 px gutter
GA, BL, GR, OR, VI = '#444444', '#3B82C4', '#4FAF5E', '#C98A00', '#7B68B5'
G = 12

def text(label, x, y, w, h, extra=''):
    i = nxt()
    st = f'text;html=1;whiteSpace=wrap;fontFamily={FONT};fontSize={FS};align=left;verticalAlign=top;spacing=0;' + extra
    cells.append(f'<mxCell id="{i}" value="{html.escape(label)}" style="{st}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i

y0 = 0
noise = node('Depth noise ' + I('N') + '(0, ' + sg + sup('2') + ') on each sampled ' + zi + ':<br>' + sg +
             ' = 0 (clean), 16, 18.8, 22.3, 35.9, 69.0 mm', 0, y0, 450, 50, 'violet', extra='spacingTop=3;spacingBottom=3;')
y1 = y0 + 50 + G
inp = node('RGB crop + mask →<br>PSPNet/ResNet-18, 32-D', L, y1, W, 46, 'blue')
bpj = node('500 sampled pixels:<br>' + pi + ' = ' + zi + B('K') + sup('−1') + '[' + I('u') + sub(I('i')) + ', ' + I('v') +
           sub(I('i')) + ', 1]' + sup('T'), R, y1, W, 46, 'blue')
y2 = y1 + 46 + G + 4
fr = frame('Token fusion', L, y2, W, 104)
lin = node('Linear path, weight 0.8', L + 10, y2 + 24, W - 20, 28, 'green')
att = node('Gated cross-attention<br>path, weight 0.2', L + 10, y2 + 58, W - 20, 40, 'green')
pce = node('PCPE branch ' + I('γ') + '(' + ui + '), ' + I('K') + ' = 4<br>' + C(ON, 'ON') + ': ×0.15, added to<br>attention tokens only<br>' +
           C(OFF, 'OFF') + ': branch omitted', R, y2 + 8, W, 90, 'red')
y3 = y2 + 104 + G
hyp = node('500 per-point hypotheses:<br>rotation, ' + ti + ' = ' + pi + ' + ' + oi + ', ' + ci, L, y3, W, 46, 'orange')
sel = node('Selection (no refiner):<br>' + I('k') + ' = argmax' + sub(I('i')) + ' ' + ci, R, y3, W, 46, 'orange')
y4 = y3 + 46 + G
suc = node('Success: ADD(-S) of pose ' + I('k') + '<br>&lt; 0.1' + I('D') + sub(I('o')) + ' → ' + I('S') + '(' + sg + ') per model',
           R, y4, W, 46, 'white')
y5 = y4 + 46 + G
con = node(I('A') + '(' + sg + ') = ' + I('S') + sub('ON') + '(' + sg + ') − ' + I('S') + sub('OFF') + '(' + sg + ')<br>' +
           I('E') + '(' + sg + ') = ' + I('A') + '(0) − ' + I('A') + '(' + sg + ')', R, y5, W, 46, 'white')
y6 = y5 + 46 + G
ctl = node('Analysis-only controls:<br>retained clean index ' + I('k') + ',<br>random point, oracle point', R, y6, W, 80, 'white',
           extra='dashed=1;')
HC = y6 + 80 - y4
coh = node('<b>Cohorts</b> (all retained)<br><b>A</b>: 5 ON, 5 OFF<br><b>B</b>: A seeds; fresh ON/OFF,<br>&nbsp; &nbsp; &nbsp;robust ' + I('r') +
           ', ' + I('K') + ' = 2 (5 each)<br><b>C</b>: coordinate-only;<br>&nbsp; &nbsp; &nbsp;B ON/OFF continued<br>'
           '<b>D</b>: 5 ON, 5 OFF, new seeds<br><b>E</b>: 2 × 5 confidence heads<br>&nbsp; &nbsp; &nbsp;on D ON models',
           L, y4, W, HC, 'white', extra='dashed=1;align=left;spacingLeft=4;')

edge(noise, bpj, col=VI, exit=(0.9556, 1), entry=(0.9070, 0))
edge(inp, fr, col=BL, exit=(0.5, 1), entry=(0.5, 0))
edge(bpj, fr, pts=[(250, y2 - 8), (150, y2 - 8)], col=GA, exit=(0.0698, 1), entry=(0.6977, 0), rounded=0)
edge(bpj, pce, col=OFF, exit=(0.6, 1), entry=(0.6, 0))
edge(pce, att, col=OFF, exit=(0, 0.7778), entry=(1, 0.5))
edge(fr, hyp, col=GR)
edge(hyp, sel, col=OR)
edge(sel, suc, col=OR)
edge(suc, con, col=GA)

xml = ('<mxfile host="drawio"><diagram name="pipe" id="pipe"><mxGraphModel dx="600" dy="500" grid="0" gridSize="10" '
       'guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="0" pageScale="1" pageWidth="460" '
       'pageHeight="480" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>' + ''.join(cells) +
       '</root></mxGraphModel></diagram></mxfile>')
open(out, 'w', encoding='utf-8').write(xml)
print('wrote', out, len(cells), 'cells')
