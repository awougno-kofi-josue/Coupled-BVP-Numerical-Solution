import json
R=json.load(open('results.json'))
def sci(x):
    m,e=f"{x:.2e}".split('e'); return rf"${m}\times10^{{{int(e)}}}$"
# Newton table
rows=[]
for it,s,r in R['newton_hist']:
    rows.append(f"{it} & {s[0]:.9f} & {s[1]:.9f} & {sci(r) if r>0 else '0'} \\\\")
ex=R['slopes_exact']
rows.append(r"\midrule"); rows.append(f"exact & {ex[0]:.9f} & {ex[1]:.9f} & -- \\\\")
open('tab_newton.tex','w').write("\\begin{tabular}{cccc}\\toprule\niteration & $s_1=u'(0)$ & $s_2=v'(0)$ & $\\|R\\|_\\infty$ \\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\n")
# values table
V=R['values']; names=[('Exact','exact'),('Shooting + RK4','shoot'),('Finite differences','fd'),('solve\\_bvp','bvp')]
rows=[]
for nm,k in names:
    cells=" & ".join(f"{V[x][k][0]:.7f} & {V[x][k][1]:.7f}" for x in ['0.25','0.5','0.75'])
    rows.append(f"{nm} & {cells} \\\\")
    if k=='exact': rows.append(r"\midrule")
open('tab_values.tex','w').write("\\begin{tabular}{lcccccc}\\toprule\n & $u(0.25)$ & $v(0.25)$ & $u(0.5)$ & $v(0.5)$ & $u(0.75)$ & $v(0.75)$ \\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\n")
# convergence table
Ns=R['Ns']; rows=[]
for i,N in enumerate(Ns):
    os_=f"{R['order_shoot'][i-1]:.2f}" if i>0 else "--"; of=f"{R['order_fd'][i-1]:.2f}" if i>0 else "--"
    mark = r"\textbf{%d}" % N if N in (20,40,80) else str(N)
    rows.append(f"{mark} & {1/N:.5f} & {sci(R['E']['shoot'][i])} & {os_} & {sci(R['E']['fd'][i])} & {of} \\\\")
open('tab_conv.tex','w').write("\\begin{tabular}{rrcccc}\\toprule\n$N$ & $h$ & shooting & order & finite diff. & order \\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\n")
# slope / richardson table
mid=R['mid_u']; rows=[]
for i,N in enumerate(Ns):
    d = abs(mid[i]-mid[i+1]) if i<len(Ns)-1 else None
    ro = R['order_richardson'][i-1] if 1<=i<=len(R['order_richardson']) else None
    rows.append(f"{N} & {mid[i]:.10f} & {sci(d) if d else '--'} & {f'{ro:.2f}' if ro else '--'} & {sci(R['slope_err'][i])} & {R['order_slope'][i-1]:.2f}".replace("& nan","& --")+" \\\\" if i>0 else
                f"{N} & {mid[i]:.10f} & {sci(d)} & -- & {sci(R['slope_err'][i])} & -- \\\\")
open('tab_rich.tex','w').write("\\begin{tabular}{rccccc}\\toprule\n$N$ & $u_N(\\tfrac12)$ & $|u_N-u_{2N}|$ & order (no exact sol.) & $|s-s_{\\rm ex}|_\\infty$ & order \\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\n")
# parameter table
rows=[]
for p in R['param']:
    rows.append(f"{p['k']:g} & {p['s1']:.4f} & {p['s2']:.4f} & {p['u_mid']:.4f} & {p['v_mid']:.4f} & {(min(p['vmin'],0) if p['vmin']<-1e-6 else 0):.4f} & {p['growth']:.2f} \\\\")
open('tab_param.tex','w').write("\\begin{tabular}{ccccccc}\\toprule\n$k$ & $u'(0)$ & $v'(0)$ & $u(\\tfrac12)$ & $v(\\tfrac12)$ & $\\min v$ & growth $|\\cosh\\lambda|$ \\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\n")
# large-k table (3 columns, compact)
c=R['cond_k']; rows=[]
for k,g,e,f in zip(c['k'],c['growth'],c['err_shoot'],c['err_fd']):
    if k in (1,400,800,1200,2000,3000): rows.append(f"{k} & {sci(e)} & {sci(f)} \\\\")
open('tab_largek.tex','w').write("\\begin{tabular}{rcc}\\toprule\n$k$ & shooting error & FD error \\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\n")
for f in ['tab_newton','tab_values','tab_conv','tab_rich','tab_param','tab_largek']: print(open(f+'.tex').read())
print(R['order_richardson'], R['order_slope'], R['bvp_nodes'], R['bvp_err'])
